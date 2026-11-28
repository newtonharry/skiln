"""``skiln`` command line: ``check``, ``export``, ``verify``, ``inspect``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from skiln._version import __version__
from skiln.runtime.bundle import BundleIntegrityError
from skiln.runtime.model import load_bundle

_MILESTONE_1 = "not implemented yet (Milestone 1)"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skiln",
        description="Compile fitted scikit-learn + polars pipelines to verified ONNX bundles.",
    )
    parser.add_argument("--version", action="version", version=f"skiln {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("check", "report whether a pickled pipeline is portable"),
        ("export", "compile a pickled pipeline to a bundle"),
    ):
        p = sub.add_parser(name, help=f"{help_text} ({_MILESTONE_1})")
        p.add_argument("pipeline", help="path to a pickled fitted pipeline")
        p.add_argument("--sample", required=True, help="sample input data (.parquet/.csv)")
        p.add_argument(
            "--target",
            default="onnx-strict",
            choices=["onnx-strict", "onnx-boundary", "split-auto"],
        )
        p.add_argument("--precision", default="float64", choices=["float64", "float32"])
        if name == "export":
            p.add_argument("--to", required=True, help="output bundle directory")

    p = sub.add_parser("verify", help=f"re-run parity checks on a bundle ({_MILESTONE_1})")
    p.add_argument("bundle", help="bundle directory")
    p.add_argument("--pipeline", required=True, help="path to the source pickled pipeline")
    p.add_argument("--sample", required=True, help="sample input data (.parquet/.csv)")

    p = sub.add_parser("inspect", help="verify a bundle's integrity and print its manifest")
    p.add_argument("bundle", help="bundle directory")
    p.add_argument("--json", action="store_true", help="print the raw manifest JSON")
    return parser


def _inspect(path: str, as_json: bool) -> int:
    try:
        model = load_bundle(path)
    except BundleIntegrityError as exc:
        print(f"skiln inspect: {exc}", file=sys.stderr)
        return 1
    m = model.manifest
    if as_json:
        sys.stdout.write(m.to_json())
        return 0
    lines = [
        f"bundle:     {path}",
        f"integrity:  OK (sha256 verified for {len(m.artifacts)} artifact(s))",
        f"skiln:      {m.skiln_version} (manifest schema {m.schema_version})",
        f"task:       {m.task}",
        f"target:     {m.target}",
        f"precision:  {m.precision}",
        "opsets:     " + ", ".join(f"{d}:{v}" for d, v in sorted(m.opsets.items())),
        f"inputs:     {m.input_schema.kind}, {len(m.input_schema.columns)} column(s)",
        *(
            f"  - {c.name}: {c.dtype}{'' if c.nullable else ' (not null)'}"
            for c in m.input_schema.columns
        ),
        f"output:     {m.output_schema.dtype} {list(m.output_schema.shape)} "
        f"names={list(m.output_schema.names)}",
    ]
    if m.classes is not None:
        lines.append(f"classes:    {list(m.classes)}")
    lines += [
        f"artifact:   {e.path} {e.size_bytes} B sha256={e.sha256}" for e in m.artifacts.values()
    ]
    print("\n".join(lines))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "inspect":
        return _inspect(args.bundle, args.json)
    print(f"skiln {args.command}: {_MILESTONE_1}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
