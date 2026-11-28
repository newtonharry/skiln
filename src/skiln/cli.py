"""``skiln`` command line: a thin wrapper over ``skiln.check``/``export``/``load``.

Commands (exit status 0 = OK, 1 = not portable / verification failed, 2 = bad input)::

    skiln check   MODEL --sample SAMPLE [--target T] [--precision P] [--verify V]
                  [--atol A] [--rtol R] [--json]
    skiln export  MODEL --sample SAMPLE -o OUT_DIR [same options]
    skiln verify  BUNDLE [--model MODEL --sample SAMPLE] [--runner EXE] [--atol A]
                  [--rtol R] [--json]
    skiln inspect BUNDLE [--json]

``MODEL`` is a pickled fitted pipeline (``.joblib``, ``.pkl``, ``.pickle``); ``SAMPLE`` is
``.parquet`` / ``.csv`` (read as a pandas DataFrame, or Polars with ``--frame polars``),
``.npy``, ``.npz`` (a single array) or ``.pkl`` (any pickled sample object).

External runner contract (``skiln verify --runner EXE --sample SAMPLE``): skiln runs ::

    EXE --bundle BUNDLE --input INPUT.npz --output OUTPUT.npz

``INPUT.npz`` holds one array per input-schema column, key ``c<i>`` for
``manifest.input_schema.columns[i]`` (after a split-auto prefix): floats/ints/bools in
their schema dtype, strings as Unicode arrays with ``boundary.json``'s ``string_null``
for null, datetimes as int64 epochs with ``INT64_MIN`` for null. The runner computes any
``boundary.json`` outputs itself, runs ``model.onnx`` and writes every graph output to
``OUTPUT.npz`` under its graph name (``prediction``; ``label`` + ``probabilities``;
``transformed``). skiln compares them with ``skiln.load(BUNDLE)`` on the same rows:
labels exactly, numbers within ``--atol``/``--rtol``.

Imports are lazy: ``skiln inspect`` loads only the serving runtime.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from skiln._version import __version__

TARGETS = ("onnx-strict", "onnx-boundary", "split-auto")


class CliError(Exception):
    """Bad user input (missing file, unsupported format): exit status 2."""


# ============================================================================ parser


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skiln",
        description="Compile fitted scikit-learn + polars pipelines to verified ONNX bundles.",
    )
    parser.add_argument("--version", action="version", version=f"skiln {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def compile_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("model", help="pickled fitted pipeline (.joblib, .pkl, .pickle)")
        p.add_argument(
            "--sample", required=True, help="sample input (.parquet, .csv, .npy, .npz, .pkl)"
        )
        p.add_argument("--target", default="onnx-strict", choices=TARGETS)
        p.add_argument("--precision", default="float64", choices=["float64", "float32"])
        p.add_argument("--verify", default="adversarial", choices=["adversarial", "sample", "none"])
        tolerance(p)
        p.add_argument(
            "--frame",
            default="pandas",
            choices=["pandas", "polars"],
            help="DataFrame library for .parquet/.csv samples (default: pandas)",
        )
        p.add_argument("--json", action="store_true", help="print JSON instead of text")

    def tolerance(p: argparse.ArgumentParser) -> None:
        p.add_argument("--atol", type=float, default=1e-5)
        p.add_argument("--rtol", type=float, default=1e-5)

    p = sub.add_parser("check", help="report whether a pipeline is portable (no bundle written)")
    compile_options(p)
    p = sub.add_parser("export", help="compile a pipeline to a verified bundle")
    compile_options(p)
    p.add_argument("-o", "--out", "--to", dest="out", required=True, help="bundle directory")

    p = sub.add_parser("verify", help="verify a bundle (integrity, ONNX, parity, runners)")
    p.add_argument("bundle", help="bundle directory")
    p.add_argument("--model", help="the source pickled pipeline (live parity with --sample)")
    p.add_argument("--sample", help="sample input (.parquet, .csv, .npy, .npz, .pkl)")
    p.add_argument("--runner", help="external runner executable (see `skiln --help` docs)")
    p.add_argument("--frame", default="pandas", choices=["pandas", "polars"])
    tolerance(p)
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    p = sub.add_parser("inspect", help="verify a bundle's integrity and summarise it")
    p.add_argument("bundle", help="bundle directory")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = {"check": _check, "export": _export, "verify": _verify, "inspect": _inspect}
    try:
        return commands[args.command](args)
    except CliError as exc:
        print(f"skiln {args.command}: {exc}", file=sys.stderr)
        return 2


# ============================================================================ inputs


def load_model(path: str) -> Any:
    file = Path(path)
    if not file.is_file():
        raise CliError(f"model file {path!r} does not exist")
    suffix = file.suffix.lower()
    if suffix not in (".joblib", ".pkl", ".pickle"):
        raise CliError(f"unsupported model format {suffix!r}: use .joblib, .pkl or .pickle")
    try:
        if suffix == ".joblib":
            return importlib.import_module("joblib").load(file)
        import pickle

        with open(file, "rb") as fh:
            return pickle.load(fh)
    except Exception as exc:  # any unpickling failure: a corrupt or foreign file
        raise CliError(f"cannot read model file {path!r}: {type(exc).__name__}: {exc}") from None


def load_sample(path: str, frame: str = "pandas") -> Any:
    file = Path(path)
    if not file.is_file():
        raise CliError(f"sample file {path!r} does not exist")
    suffix = file.suffix.lower()
    if suffix not in (".parquet", ".csv", ".npy", ".npz", ".pkl", ".pickle"):
        raise CliError(
            f"unsupported sample format {suffix!r}: use .parquet, .csv, .npy, .npz or .pkl"
        )
    try:
        sample = _read_sample(file, suffix, frame)
    except Exception as exc:  # a corrupt file: every reader raises its own error types
        raise CliError(f"cannot read sample file {path!r}: {type(exc).__name__}: {exc}") from None
    if isinstance(sample, list):
        raise CliError(f"{path!r} must hold exactly one array, found {sample}")
    return sample


def _read_sample(file: Path, suffix: str, frame: str) -> Any:
    """The sample in ``file``; for an ``.npz`` without exactly one array, its key list."""
    if suffix in (".parquet", ".csv"):
        lib = importlib.import_module(frame)  # polars or pandas
        reader = "read_parquet" if suffix == ".parquet" else "read_csv"
        return getattr(lib, reader)(file)
    if suffix in (".npy", ".npz"):
        import numpy as np

        if suffix == ".npy":
            return np.load(file, allow_pickle=False)
        with np.load(file, allow_pickle=False) as loaded:
            if len(loaded.files) != 1:
                return list(loaded.files)
            return loaded[loaded.files[0]]
    import pickle

    with open(file, "rb") as fh:
        return pickle.load(fh)


def _emit(args: argparse.Namespace, payload: dict[str, Any], text: str) -> None:
    if args.json:
        from skiln.ir.diagnostics import json_safe

        text = json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False)
        sys.stdout.write(text + "\n")
    else:
        print(text)


# ============================================================================ check / export


def _check(args: argparse.Namespace) -> int:
    import skiln

    pipeline, sample = load_model(args.model), load_sample(args.sample, args.frame)
    report = skiln.check(
        pipeline,
        sample,
        target=args.target,
        precision=args.precision,
        verify=args.verify,
        atol=args.atol,
        rtol=args.rtol,
    )
    _emit(args, report.to_dict(), report.format())
    return 0 if report.ok else 1


def _export(args: argparse.Namespace) -> int:
    import skiln

    pipeline, sample = load_model(args.model), load_sample(args.sample, args.frame)
    try:
        model = skiln.export(
            pipeline,
            sample,
            target=args.target,
            precision=args.precision,
            verify=args.verify,
            atol=args.atol,
            rtol=args.rtol,
            to=args.out,
        )
    except skiln.PortabilityError as exc:
        if args.json:
            _emit(args, {"ok": False, "report": exc.report.to_dict()}, "")
        else:
            print(exc.report.format(), file=sys.stderr)
        return 1
    except FileExistsError as exc:
        raise CliError(str(exc)) from None
    parity = model.parity_report or {}
    text = "\n".join(
        [
            f"wrote {args.out}",
            f"target:     {model.manifest.target}",
            f"task:       {model.manifest.task}",
            "parity:     "
            + (
                f"{'passed' if parity.get('passed') else 'FAILED'} ({parity.get('mode')}, "
                f"{parity.get('rows_checked')} rows)"
                if parity
                else "not verified (--verify none)"
            ),
        ]
    )
    _emit(
        args,
        {
            "ok": True,
            "bundle": str(args.out),
            "manifest": model.manifest.to_dict(),
            "parity": parity,
        },
        text,
    )
    return 0


# ============================================================================ inspect


def _load(path: str) -> Any:
    from skiln.runtime.bundle import BundleIntegrityError
    from skiln.runtime.model import load_bundle

    try:
        return load_bundle(path)
    except BundleIntegrityError:
        raise
    except FileNotFoundError as exc:
        raise CliError(str(exc)) from None


def _inspect(args: argparse.Namespace) -> int:
    from skiln.runtime.bundle import BundleIntegrityError

    try:
        model = _load(args.bundle)
    except BundleIntegrityError as exc:
        if args.json:
            _emit(args, {"ok": False, "bundle": args.bundle, "error": str(exc)}, "")
        else:
            print(f"skiln inspect: {exc}", file=sys.stderr)
        return 1
    m = model.manifest
    meta = m.metadata
    parity = model.parity_report
    summary = {
        "ok": True,
        "bundle": args.bundle,
        "integrity": {"ok": True, "artifacts": {k: a.sha256 for k, a in m.artifacts.items()}},
        "manifest": m.to_dict(),
        "onnx": {
            "opsets": dict(m.opsets),
            "nodes": meta.get("onnx_nodes"),
            "bytes": len(model.onnx_bytes),
        },
        "boundary": None if model.boundary is None else model.boundary.to_dict(),
        "split": meta.get("split"),
        "parity": None if parity is None else _parity_summary(parity),
    }
    if args.json:
        _emit(args, summary, "")
        return 0
    lines = [
        f"bundle:     {args.bundle}",
        f"integrity:  OK (sha256 verified for {len(m.artifacts)} artifact(s))",
        f"skiln:      {m.skiln_version} (manifest schema {m.schema_version})",
        f"task:       {m.task}",
        f"target:     {m.target}",
        f"precision:  {m.precision}",
        "opsets:     " + ", ".join(f"{d}:{v}" for d, v in sorted(m.opsets.items())),
        f"onnx:       {meta.get('onnx_nodes', '?')} nodes, {len(model.onnx_bytes)} bytes",
        f"inputs:     {m.input_schema.kind}, {len(m.input_schema.columns)} column(s)",
        *(
            f"  - {c.name}: {c.dtype}{'' if c.nullable else ' (not null)'}"
            + (f" [{c.temporal}]" if c.temporal else "")
            for c in m.input_schema.columns
        ),
        f"output:     {m.output_schema.dtype} {list(m.output_schema.shape)} "
        f"names={list(m.output_schema.names)}",
    ]
    if m.classes is not None:
        lines.append(f"classes:    {list(m.classes)}")
    if model.boundary is not None:
        lines.append(f"boundary:   {len(model.boundary.outputs)} step(s) before the graph")
        lines += [
            f"  - {o.source} -> {' -> '.join(str(op['op']) for op in o.ops)} => {o.name} "
            f"({o.vtype.kind})"
            for o in model.boundary.outputs
        ]
    split = meta.get("split")
    if split:
        card = split["scorecard"]
        lines.append(
            f"split:      cut {split['cut']}: {card['steps_python']} Python step(s) "
            f"(prefix.pkl), {card['steps_onnx']} ONNX step(s); handoff {split['handoff_kind']}"
        )
        lines += [f"  - python: {s['name']} ({s['type']})" for s in split["prefix_steps"]] + [
            f"  - onnx:   {s['name']} ({s['type']})" for s in split["suffix_steps"]
        ]
    if parity is not None:
        p = _parity_summary(parity)
        lines.append(
            f"parity:     {'passed' if p['passed'] else 'FAILED'} ({p['mode']}, "
            f"{p['rows_checked']} rows, {p['fuzz_rows_checked']} fuzzed, max abs err "
            f"{p['max_abs_error']})"
        )
    lines += [
        f"artifact:   {e.path} {e.size_bytes} B sha256={e.sha256}" for e in m.artifacts.values()
    ]
    print("\n".join(lines))
    return 0


def _parity_summary(parity: dict[str, Any]) -> dict[str, Any]:
    errors = [
        c.get("max_abs_error")
        for c in parity.get("checks", [])
        if isinstance(c.get("max_abs_error"), int | float)
    ]
    return {
        "passed": parity.get("passed"),
        "mode": parity.get("mode"),
        "rows_checked": parity.get("rows_checked"),
        "fuzz_rows_checked": parity.get("fuzz_rows_checked"),
        "max_abs_error": max(errors, default=None),
        "atol": parity.get("atol"),
        "rtol": parity.get("rtol"),
    }


# ============================================================================ verify


def _verify(args: argparse.Namespace) -> int:
    from skiln.runtime.bundle import BundleIntegrityError

    if args.model and not args.sample:
        raise CliError("--model needs --sample (the rows to compare on)")
    if args.runner and not args.sample:
        raise CliError("--runner needs --sample (the rows to compare on)")
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        model = _load(args.bundle)
        record("integrity", True, f"sha256 of {len(model.manifest.artifacts)} artifact(s)")
    except BundleIntegrityError as exc:
        record("integrity", False, str(exc))
        return _report_verify(args, checks)
    record(*_onnx_checker(model.onnx_bytes))
    try:
        model.session  # noqa: B018 (creates the ONNX Runtime session and checks its I/O)
        record("onnxruntime", True, f"providers {list(model.providers)}")
    except Exception as exc:
        record("onnxruntime", False, f"{type(exc).__name__}: {exc}")
        return _report_verify(args, checks)
    sample = load_sample(args.sample, args.frame) if args.sample else None
    if args.model:
        record(*_live_parity(model, load_model(args.model), sample, args))
    if args.runner:
        record(*_runner_parity(model, args.bundle, args.runner, sample, args))
    return _report_verify(args, checks)


def _report_verify(args: argparse.Namespace, checks: list[dict[str, Any]]) -> int:
    ok = all(c["ok"] for c in checks)
    text = "\n".join(
        f"{'OK  ' if c['ok'] else 'FAIL'} {c['name']}" + (f": {c['detail']}" if c["detail"] else "")
        for c in checks
    )
    _emit(args, {"ok": ok, "bundle": args.bundle, "checks": checks}, text)
    return 0 if ok else 1


def _onnx_checker(onnx_bytes: bytes) -> tuple[str, bool, str]:
    import onnx

    try:
        proto = onnx.load_model_from_string(onnx_bytes)
        onnx.checker.check_model(proto, full_check=True)
    except Exception as exc:
        return "onnx_checker", False, f"{type(exc).__name__}: {exc}"
    return "onnx_checker", True, f"{len(proto.graph.node)} nodes, full_check"


def _live_parity(
    model: Any, pipeline: Any, sample: Any, args: argparse.Namespace
) -> tuple[str, bool, str]:
    from skiln.ir.schema import infer_schema
    from skiln.verify.parity import verify

    m = model.manifest
    schema = m.input_schema
    if model.prefix is not None:
        schema, _ = infer_schema(sample, pipeline, m.precision)
    report, diagnostics = verify(
        pipeline,
        model,
        sample,
        transform_discrete=(False,) * len(m.output_schema.names),
        hard_proba="probabilities" in m.metadata,
        mode="adversarial",
        atol=args.atol,
        rtol=args.rtol,
        schema=schema,
    )
    errors = [d for d in diagnostics if d.severity.value == "error"]
    detail = (
        f"{report['rows_checked']} rows ({report['fuzz_rows_checked']} fuzzed) vs the source"
        if not errors
        else "; ".join(d.message for d in errors)
    )
    return "live_parity", report["passed"] and not errors, detail


def _runner_parity(
    model: Any, bundle: str, runner: str, sample: Any, args: argparse.Namespace
) -> tuple[str, bool, str]:
    import subprocess
    import tempfile

    import numpy as np

    from skiln.verify.parity import compare

    columns = list(model.graph_inputs(sample).values())
    expected = model.run_outputs(sample)
    with tempfile.TemporaryDirectory(prefix="skiln-runner-") as tmp:
        inp, out = Path(tmp) / "input.npz", Path(tmp) / "output.npz"
        arrays = {
            f"c{i}": col.astype(str) if col.dtype == object else col
            for i, col in enumerate(columns)
        }
        np.savez(inp, **arrays)
        cmd = [runner, "--bundle", str(bundle), "--input", str(inp), "--output", str(out)]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return "runner_parity", False, f"cannot run {runner!r}: {exc}"
        if done.returncode != 0:
            tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
            return "runner_parity", False, f"runner exited {done.returncode}: {' | '.join(tail)}"
        if not out.is_file():
            return "runner_parity", False, f"runner wrote no {out.name}"
        try:
            with np.load(out, allow_pickle=False) as got:
                actual = {k: got[k] for k in got.files}
        except Exception as exc:  # not an .npz, corrupt, or object arrays (pickles)
            return (
                "runner_parity",
                False,
                (f"cannot read the runner's {out.name}: {type(exc).__name__}: {exc}"),
            )
    problems = []
    for name, exp in expected.items():
        if name not in actual:
            problems.append(f"missing output {name!r}")
            continue
        discrete = name == "label"
        act = actual[name]
        if discrete and exp.dtype == object:
            act = act.astype(object)
        check = compare(name, exp, act, discrete, args.atol, args.rtol)
        if not check.passed:
            problems.append(
                f"{name}: {len(check.mismatched_rows)} of {check.n_rows} row(s) differ "
                f"(max abs err {check.max_abs_err:.3g}) {check.detail}".rstrip()
            )
    n = len(columns[0]) if columns else 0
    if problems:
        return "runner_parity", False, "; ".join(problems)
    return "runner_parity", True, f"{n} rows, outputs {sorted(expected)} match skiln.load"
