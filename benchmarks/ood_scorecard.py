"""Reproducible OOD scorecard: every Ring-1 OOD pipeline, measured.

Runs the exact cases the test suite verifies (``CASES`` in ``tests/ood/pool_*.py``, through
``tests.ood.harness.run_case``) and records, per pipeline: target tier and the tiers it
fails closed under, preprocessing and prediction parity against the source pipeline,
artifact sizes and ONNX node count, warm latency of the bundle vs the source pipeline at
``N = 1`` and in batch, and whether a fresh ``python -I`` process serving the bundle
imports any training-side library.

    uv run python benchmarks/ood_scorecard.py --output docs/scorecard.md
    uv run python benchmarks/ood_scorecard.py --pool 1 --repeats 5 --json scorecard.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the cases live in the test package

import numpy as np  # noqa: E402
import onnx  # noqa: E402
from tests.ood import (  # noqa: E402
    pool_hard_walls,
    pool_kaggle_polars,
    pool_modern_tabular,
    pool_sklearn_gallery,
)
from tests.ood.harness import (  # noqa: E402
    FORBIDDEN,
    Builder,
    OodCase,
    run_case,
    serve_in_fresh_process,
    take_rows,
)

import skiln  # noqa: E402

POOLS: dict[int, tuple[str, dict[str, Builder]]] = {
    1: ("scikit-learn gallery", pool_sklearn_gallery.CASES),
    2: ("Kaggle-style Polars features", pool_kaggle_polars.CASES),
    3: ("modern tabular (Polars, skrub, GBDT)", pool_modern_tabular.CASES),
    4: ("hard walls and escape hatches", pool_hard_walls.CASES),
}
POOL_FILES = {p: Path(m.__file__ or "").name for p, m in enumerate(
    (pool_sklearn_gallery, pool_kaggle_polars, pool_modern_tabular, pool_hard_walls), start=1
)}  # fmt: skip
PACKAGES = ("skiln", "onnxruntime", "onnx", "numpy", "scikit-learn", "polars", "pandas",
            "xgboost", "lightgbm", "skrub")  # fmt: skip
ISOLATION_ROWS = 8


@dataclass
class Row:
    pool: int
    pipeline: str
    label: str
    target: str
    walls: dict[str, str]  # tier -> rejection code
    status: str  # "pass" or the failure
    prep: dict[str, Any] | None = None
    prediction: dict[str, Any] | None = None
    adversarial: dict[str, Any] | None = None
    model_onnx_bytes: int | None = None
    bundle_bytes: int | None = None
    onnx_nodes: int | None = None
    latency: dict[str, dict[str, float]] | None = None
    isolation: str | None = None


def _nodes(graph: onnx.GraphProto) -> int:
    """Nodes in ``graph`` and every subgraph (``If``/``Loop``/``Scan`` bodies)."""
    total = 0
    for node in graph.node:
        total += 1
        for attr in node.attribute:
            total += sum(
                _nodes(g) for g in [*([attr.g] if attr.HasField("g") else []), *attr.graphs]
            )
    return total


def _median_ms(fn: Callable[[Any], Any], X: Any, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        fn(X)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(X)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def _latency(
    case: OodCase, model: skiln.PortableModel, batch: int, repeats: int, warmup: int
) -> dict[str, dict[str, float]]:
    """Median warm ms of the primary serving call (``predict_proba`` for classifiers,
    ``predict`` otherwise) at ``N = 1`` and ``N = batch`` rows drawn from the sample."""
    call = "predict_proba" if case.is_classifier else "predict"
    sample = case.export_sample
    rng = np.random.default_rng(0)
    out = {}
    for n in (1, batch):
        X = take_rows(sample, rng.integers(0, len(sample), n))
        source = _median_ms(getattr(case.pipe, call), X, repeats, warmup)
        onnx_ms = _median_ms(getattr(model, call), X, repeats, warmup)
        out[f"n{n}"] = {"source_ms": source, "ort_ms": onnx_ms, "speedup": source / onnx_ms}
    return out


def _isolation(case: OodCase, model: skiln.PortableModel, bundle: Path) -> str:
    if case.target == "split-auto":
        return "n/a (Python prefix)"
    rows = take_rows(case.export_sample, np.arange(min(ISOLATION_ROWS, len(case.export_sample))))
    served, imported = serve_in_fresh_process(bundle, rows)
    expected = model.predict(rows)
    same = (
        (served == expected).all()
        if expected.dtype.kind in "OUSb"
        else np.allclose(served.astype(float), expected.astype(float), equal_nan=True)
    )
    if imported or not same:
        return f"FAIL (imports {imported}, predictions match: {bool(same)})"
    return "0 forbidden imports"


def _parity(parity: Any) -> dict[str, Any]:
    return {
        "output": parity.output,
        "rows": parity.n_rows,
        "cols": parity.n_cols,
        "exact_cols": parity.n_discrete_cols,
        "max_abs_err": parity.max_abs_err,
        "max_rel_err": parity.max_rel_err,
    }


def score(
    pool: int, name: str, build: Builder, batch: int, repeats: int, warmup: int, tmp: Path
) -> Row:
    case = build()
    row = Row(pool, name, case.label, case.target, {}, "pass")
    try:
        result = run_case(case)
    except (AssertionError, skiln.PortabilityError) as exc:
        row.status = f"FAIL: {str(exc).splitlines()[0]}"
        return row
    row.walls = {t: r.errors[0].code.value for t, r in result.walls.items()}
    by_output = {p.output: p for p in result.parity}
    if "pipe[:-1].transform" in by_output:
        row.prep = _parity(by_output["pipe[:-1].transform"])
    row.prediction = {
        "predict": _parity(by_output["predict"]),
        "top1_exact": case.is_classifier,  # run_case asserts classifier labels are equal
    }
    if "predict_proba" in by_output:
        row.prediction["predict_proba"] = _parity(by_output["predict_proba"])
    report = result.model.parity_report or {}
    row.adversarial = {
        "passed": report["passed"],
        "rows_checked": report["rows_checked"],
        "fuzz_rows_checked": report["fuzz_rows_checked"],
        "fuzz_rows_skipped_domain": report["fuzz_rows_skipped_domain"],
    }
    bundle = result.model.save(tmp / f"pool{pool}_{name}")
    row.model_onnx_bytes = (bundle / "model.onnx").stat().st_size
    row.bundle_bytes = sum(f.stat().st_size for f in bundle.iterdir())
    row.onnx_nodes = _nodes(onnx.load_from_string(result.model.onnx_bytes).graph)
    row.latency = _latency(case, result.model, batch, repeats, warmup)
    row.isolation = _isolation(case, result.model, bundle)
    if row.isolation.startswith("FAIL"):
        row.status = f"FAIL: serving isolation {row.isolation}"
    return row


# --------------------------------------------------------------------------- environment


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return out.stdout.strip()


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment(args: argparse.Namespace) -> dict[str, Any]:
    commit = _git("rev-parse", "--short", "HEAD") or "unknown"
    if _git("status", "--porcelain", "--untracked-files=no"):
        commit += " (+ uncommitted changes)"
    return {
        "timestamp": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu(),
        "logical_cores": os.cpu_count(),
        "packages": {p: version(p) for p in PACKAGES},
        "timing": {"repeats": args.repeats, "warmup": args.warmup, "batch": args.batch},
    }


# --------------------------------------------------------------------------- markdown


def _err(p: dict[str, Any] | None) -> str:
    if p is None:
        return "n/a"
    return f"{p['max_abs_err']:.1e} / {p['max_rel_err']:.1e}"


def _exact(p: dict[str, Any] | None) -> str:
    return "n/a" if p is None else f"{p['exact_cols']}/{p['cols']}"


def _target(row: Row) -> str:
    walls = ", ".join(f"{t}: {c}" for t, c in row.walls.items())
    return f"`{row.target}`" + (f" ({walls})" if walls else "")


def _ms(x: float) -> str:
    return f"{x:.3f}" if x < 1 else f"{x:.2f}" if x < 100 else f"{x:.0f}"


def _worst_err(row: Row) -> float:
    """Max abs error over the row's labels/values and (classifiers) probabilities."""
    assert row.prediction is not None
    return max(
        row.prediction[k]["max_abs_err"]
        for k in ("predict", "predict_proba")
        if k in row.prediction
    )


def _speedups(rows: list[Row], key: str) -> list[float]:
    return [r.latency[key]["speedup"] for r in rows if r.latency]


def markdown(rows: list[Row], env: dict[str, Any], command: str) -> str:
    batch = env["timing"]["batch"]
    passed = [r for r in rows if r.status == "pass"]
    worst = max((_worst_err(r) for r in passed if r.prediction), default=0)
    s1, sb = _speedups(passed, "n1"), _speedups(passed, f"n{batch}")
    pkgs = env["packages"]
    out = [
        "# skiln OOD scorecard",
        "",
        "Every Ring-1 out-of-distribution pipeline from `tests/ood/` (the same `CASES` the test",
        'suite runs), exported with `verify="adversarial"` and measured against the source',
        "pipeline. Regenerate with:",
        "",
        "```console",
        f"{command}",
        "```",
        "",
        "## Summary",
        "",
        f"- **{len(passed)}/{len(rows)}** pipelines pass: fail-closed walls, preprocessing and "
        "prediction parity (atol = rtol = 1e-5), and skiln's adversarial verification.",
        f"- Worst prediction or probability error across all pipelines: max abs {worst:.1e}.",
        f"- Median speedup of the warm ONNX Runtime bundle over the source pipeline: "
        f"**{statistics.median(s1):.1f}x** at `N = 1`, **{statistics.median(sb):.1f}x** at "
        f"`N = {batch}`."
        if s1
        else "- No latency measured.",
        "- Fresh `python -I` serving processes for `onnx-strict` and `onnx-boundary` bundles "
        "import none of: " + ", ".join(sorted(FORBIDDEN)) + ".",
        "",
        "## Environment",
        "",
        "| | |",
        "| --- | --- |",
        f"| Generated | {env['timestamp']} at commit `{env['commit']}` |",
        f"| Python | {env['python']} on {env['platform']} |",
        f"| CPU | {env['cpu']} ({env['logical_cores']} logical cores) |",
        "| Packages | " + ", ".join(f"{k} {v}" for k, v in pkgs.items()) + " |",
        f"| Timing | median of {env['timing']['repeats']} calls after "
        f"{env['timing']['warmup']} warm-up call(s); default threading for every library |",
        "",
        "## Parity",
        "",
        "Errors are max abs / max rel against the source pipeline on the case's probe rows "
        "(unseen categories, nulls, out-of-range values, malformed strings). *Exact* counts the "
        "preprocessing columns whose values are all integral (one-hot, codes, flags) and must "
        "match bit for bit. Classifier labels must match exactly (*top-1*). *Adversarial* is "
        "skiln's own verification: rows checked (sample, `N = 1`, odd batches, fuzzed) / "
        "fuzzed rows.",
        "",
        "| Pool | Pipeline | Target (fail-closed tiers) | Prep err | Prep exact | Predict err "
        "| Proba err | Top-1 | Adversarial |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if r.status != "pass":
            out.append(f"| {r.pool} | `{r.pipeline}` | {_target(r)} | {r.status} | | | | | |")
            continue
        assert r.prediction is not None and r.adversarial is not None
        a = r.adversarial
        out.append(
            f"| {r.pool} | `{r.pipeline}` | {_target(r)} | {_err(r.prep)} | {_exact(r.prep)} "
            f"| {_err(r.prediction['predict'])} | {_err(r.prediction.get('predict_proba'))} "
            f"| {'exact' if r.prediction['top1_exact'] else 'n/a'} "
            f"| pass ({a['rows_checked']} / {a['fuzz_rows_checked']}) |"
        )
    out += [
        "",
        "## Artifacts and latency",
        "",
        "Warm median milliseconds per call: the source pipeline vs `skiln.load`-style "
        "`PortableModel` (`predict_proba` for classifiers, `predict` otherwise), on rows drawn "
        "from the case's sample. Speedup is source / ONNX Runtime. A split-auto bundle's time "
        "includes its Python prefix. *Isolation* serves the saved bundle in a fresh "
        "`python -I` process.",
        "",
        f"| Pool | Pipeline | model.onnx | Bundle | Nodes | N=1 source | N=1 ORT | N=1 speedup "
        f"| N={batch} source | N={batch} ORT | N={batch} speedup | Isolation |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in passed:
        assert r.latency is not None
        one, many = r.latency["n1"], r.latency[f"n{batch}"]
        out.append(
            f"| {r.pool} | `{r.pipeline}` | {r.model_onnx_bytes:,} | {r.bundle_bytes:,} "
            f"| {r.onnx_nodes} | {_ms(one['source_ms'])} | {_ms(one['ort_ms'])} "
            f"| {one['speedup']:.1f}x | {_ms(many['source_ms'])} | {_ms(many['ort_ms'])} "
            f"| {many['speedup']:.1f}x | {r.isolation} |"
        )
    out += ["", "## Pipelines", ""]
    for pool in sorted({r.pool for r in rows}):
        out += [f"Pool {pool}, {POOLS[pool][0]} (`tests/ood/{POOL_FILES[pool]}`):", ""]
        out += [f"- `{r.pipeline}`: {r.label}" for r in rows if r.pool == pool]
        out.append("")
    out.pop()
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--repeats", type=int, default=50, help="timed calls per measurement")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls first")
    parser.add_argument("--batch", type=int, default=256, help="batch size (besides N = 1)")
    parser.add_argument("--output", type=Path, help="Markdown file (default: stdout)")
    parser.add_argument("--json", type=Path, help="also write strict JSON here")
    return parser


def command(args: argparse.Namespace) -> str:
    """The regeneration command printed in the Markdown: the benchmark options that differ
    from the defaults and ``--output`` relative to the repository (when inside it). Never
    ``--json`` or a host path: the Markdown is committed."""
    defaults = _parser().parse_args([])
    parts = ["uv run python benchmarks/ood_scorecard.py"]
    for opt in ("pool", "repeats", "warmup", "batch"):
        if getattr(args, opt) != getattr(defaults, opt):
            parts += [f"--{opt}", str(getattr(args, opt))]
    if args.output is not None and args.output.resolve().is_relative_to(ROOT):
        parts += ["--output", args.output.resolve().relative_to(ROOT).as_posix()]
    return " ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.warmup < 0 or args.batch < 2:
        parser.error("need --repeats >= 1, --warmup >= 0 and --batch >= 2")

    env = environment(args)
    pools = list(POOLS) if args.pool == "all" else [int(args.pool)]
    rows = []
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # unknown-category warnings from probing on purpose
        for pool in pools:
            for name, build in POOLS[pool][1].items():
                print(f"pool {pool}: {name}", file=sys.stderr)
                rows.append(
                    score(pool, name, build, args.batch, args.repeats, args.warmup, Path(tmp))
                )

    text = markdown(rows, env, command(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.json:
        payload = {"environment": env, "pipelines": [asdict(r) for r in rows]}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", "utf-8")
    failed = [r for r in rows if r.status != "pass"]
    for r in failed:
        print(f"pool {r.pool} {r.pipeline}: {r.status}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
