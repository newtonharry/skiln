"""Serve an onnx-strict and an onnx-boundary bundle in a fresh ``python -I`` process.

Exports two OOD cases (``tests/ood``: Titanic -> LogisticRegression in ``onnx-strict``;
string / locale-date / time-zone ingress -> HGB in ``onnx-boundary``), saves the bundles,
loads each with ``skiln.load`` in a fresh isolated interpreter, and checks that the
predictions match and that no training-side library (scikit-learn, Polars, pandas, onnx,
XGBoost, ...) was imported. Exit status 1 on any failure.

    uv run python benchmarks/serving_isolation.py
    uv run python benchmarks/serving_isolation.py --python /opt/serve/bin/python
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the cases live in the test package

import numpy as np  # noqa: E402
from tests.ood import pool_hard_walls, pool_sklearn_gallery  # noqa: E402
from tests.ood.harness import ATOL, RTOL, serve_in_fresh_process  # noqa: E402

import skiln  # noqa: E402

CASES = {
    "onnx-strict": pool_sklearn_gallery.CASES["titanic"],
    "onnx-boundary": pool_hard_walls.CASES["ingress_boundary"],
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", default=sys.executable, help="interpreter that serves")
    args = parser.parse_args(argv)
    results, ok = {}, True
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for target, build in CASES.items():
            case = build()
            model = skiln.export(case.pipe, case.export_sample, target=target)  # type: ignore[arg-type]
            bundle = model.save(Path(tmp) / target)
            served, imported = serve_in_fresh_process(bundle, case.probe, args.python)
            expected = case.pipe.predict(case.probe)
            match = bool(np.allclose(served, expected, atol=ATOL, rtol=RTOL))
            files = sorted(p.name for p in bundle.iterdir())
            results[target] = {"forbidden_modules": imported, "predictions_match": match,
                               "rows": len(served), "files": files}  # fmt: skip
            ok = ok and match and not imported
    print(json.dumps({"python": args.python, "bundles": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
