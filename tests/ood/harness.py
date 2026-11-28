"""Shared out-of-distribution harness: the case type, the runner and the serving check.

Every OOD pool (``tests/ood/pool_*.py``) registers its pipelines as ``CASES``: builders
returning a fitted :class:`OodCase`. pytest and ``benchmarks/ood_scorecard.py`` both run
them through :func:`run_case`, so the scorecard measures exactly what the suite verifies.

``run_case`` checks, independently of skiln's own parity report:

1. each tier listed in ``walls`` fails closed (``check`` and ``export``) with
   ``wall_code`` at ``wall_step``;
2. preprocessing only (``pipe[:-1]``, exported to ``target``): same feature count, NaN in
   exactly the same cells, exact match on discrete columns (one-hot, missing flags,
   codes: every column whose scikit-learn values are all integral), ``ATOL``/``RTOL`` on
   the rest;
3. the full pipeline in ``target``: ``predict`` (exact for classifiers) and
   ``predict_proba``.

Both exports run skiln's own ``verify="adversarial"`` (sample, ``N = 1``, fuzzed rows and
odd batches) and must pass it.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

import skiln
from skiln import DiagnosticCode, PortabilityReport, PortableModel

ATOL = RTOL = 1e-5
FORBIDDEN = frozenset(
    {"sklearn", "polars", "pandas", "pyarrow", "onnx", "spox", "xgboost", "lightgbm", "skrub",
     "scipy", "treelite"}
)  # fmt: skip


@dataclass(frozen=True)
class OodCase:
    """A fitted pipeline, the rows it is probed on and the tier it must compile to.

    ``sample`` is the export sample (defaults to ``probe``). ``walls`` are the tiers that
    must reject the pipeline with ``wall_code`` at ``wall_step``. ``prep_parity`` is False
    when ``pipe[:-1]`` alone cannot be compiled (a split-auto prefix covering all of it).
    """

    pool: int
    label: str
    pipe: Any
    probe: Any
    sample: Any = None
    target: str = "onnx-strict"
    walls: tuple[str, ...] = ()
    wall_code: DiagnosticCode | None = None
    wall_step: str = ""
    prep_parity: bool = True

    @property
    def export_sample(self) -> Any:
        return self.probe if self.sample is None else self.sample

    @property
    def is_classifier(self) -> bool:
        return hasattr(self.pipe, "classes_")


Builder = Callable[[], OodCase]


@dataclass(frozen=True)
class Parity:
    output: str
    n_rows: int
    n_cols: int
    n_discrete_cols: int
    max_abs_err: float
    max_rel_err: float

    def __str__(self) -> str:
        return (
            f"{self.output}: {self.n_rows} rows x {self.n_cols} cols "
            f"({self.n_discrete_cols} exact), max abs err {self.max_abs_err:.3g}, "
            f"max rel err {self.max_rel_err:.3g}"
        )


@dataclass
class CaseResult:
    case: OodCase
    model: PortableModel
    prep_model: PortableModel | None
    walls: dict[str, PortabilityReport] = field(default_factory=dict)
    parity: list[Parity] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = []
        for target, report in self.walls.items():
            error = report.errors[0]
            where = error.provenance.format() if error.provenance else "?"
            out.append(f"{target}: {error.code.value} at {where}")
        report = self.model.parity_report or {}
        out.append(
            f"{self.case.target}: {report.get('rows_checked')} rows, "
            f"{report.get('fuzz_rows_checked')} fuzzed"
        )
        return out + [str(p) for p in self.parity]


def _dense(x: Any) -> np.ndarray:
    x = x.toarray() if hasattr(x, "toarray") else x
    return np.asarray(x)


def compare(output: str, expected: Any, actual: Any, *, exact: bool = False) -> Parity:
    exp, act = _dense(expected), _dense(actual)
    assert act.shape == exp.shape, f"{output}: shape {act.shape} != {exp.shape}"
    if exp.dtype.kind in "OUS" or exact:
        assert (exp == act).all(), f"{output}: labels differ in {np.flatnonzero(exp != act)}"
        return Parity(output, len(exp), 1, 1, 0.0, 0.0)
    exp2 = exp.reshape(len(exp), -1).astype(np.float64)
    act2 = act.reshape(len(act), -1).astype(np.float64)
    np.testing.assert_array_equal(np.isnan(act2), np.isnan(exp2), err_msg=f"{output}: NaN cells")
    discrete = np.all(np.isnan(exp2) | (exp2 == np.round(exp2)), axis=0)
    np.testing.assert_array_equal(act2[:, discrete], exp2[:, discrete], err_msg=f"{output}: exact")
    np.testing.assert_allclose(act2, exp2, atol=ATOL, rtol=RTOL, err_msg=output)
    finite = np.isfinite(exp2)
    err = np.where(finite, np.abs(act2 - exp2), 0.0)
    scale = np.where(finite, np.abs(exp2), 0.0)
    rel = np.divide(err, scale, out=np.zeros_like(err), where=scale > 0)
    return Parity(
        output,
        len(exp2),
        exp2.shape[1],
        int(discrete.sum()),
        float(err.max(initial=0.0)),
        float(rel.max(initial=0.0)),
    )


def preprocessing(pipe: Any) -> Any:
    inner = pipe.regressor_ if isinstance(pipe, TransformedTargetRegressor) else pipe
    assert isinstance(inner, Pipeline), "OOD pipelines end in a model after preprocessing"
    return inner[:-1]


def fails_closed(case: OodCase, target: str) -> PortabilityReport:
    """``check`` and ``export`` to ``target`` both refuse, with the case's code and step."""
    assert case.wall_code is not None
    report = skiln.check(case.pipe, case.export_sample, target=target, verify="none")  # type: ignore[arg-type]
    assert not report.ok, f"{target} should fail closed"
    error = report.errors[0]
    assert error.code is case.wall_code, error.format()
    assert error.provenance is not None and case.wall_step in error.provenance.step_path
    hint = error.fix_hint or ""
    if case.wall_code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY:
        assert "onnx-boundary" in hint or "split-auto" in hint, hint
    else:
        assert "split-auto" in hint, hint
    try:
        skiln.export(case.pipe, case.export_sample, target=target, verify="none")  # type: ignore[arg-type]
    except skiln.PortabilityError:
        return report
    raise AssertionError(f"export to {target} should raise PortabilityError")


def _export(est: Any, case: OodCase) -> PortableModel:
    model = skiln.export(
        est,
        case.export_sample,
        target=case.target,  # type: ignore[arg-type]
        verify="adversarial",
        atol=ATOL,
        rtol=RTOL,
    )
    report = model.parity_report
    assert report is not None and report["passed"] and report["mode"] == "adversarial"
    assert report["fuzz_white_box_error"] is None
    return model


def run_case(case: OodCase) -> CaseResult:
    walls = {target: fails_closed(case, target) for target in case.walls}
    parity, prep_model = [], None
    if case.prep_parity:
        prep = preprocessing(case.pipe)
        prep_model = _export(prep, case)
        parity.append(
            compare(
                "pipe[:-1].transform", prep.transform(case.probe), prep_model.transform(case.probe)
            )
        )

    model = _export(case.pipe, case)
    report = model.parity_report
    assert report is not None and report["fuzz_rows_checked"] > 0
    assert report["batches"]["single_row"] == 1 and report["batches"].get("odd_batch_3") == 3
    assert model.manifest.target == case.target
    pipe, probe = case.pipe, case.probe
    parity.append(
        compare("predict", pipe.predict(probe), model.predict(probe), exact=case.is_classifier)
    )
    if case.is_classifier:
        parity.append(
            compare("predict_proba", pipe.predict_proba(probe), model.predict_proba(probe))
        )
    return CaseResult(case, model, prep_model, walls, parity)


def print_result(result: CaseResult, *extra: str) -> None:
    print(f"\n[OOD pool {result.case.pool}] {result.case.label}")
    for line in [*result.lines(), *extra]:
        print(f"  {line}")


# --------------------------------------------------------------------------- rows


def take_rows(X: Any, index: np.ndarray) -> Any:
    """Rows ``index`` of a numpy array, pandas or Polars frame."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[index].reset_index(drop=True)
    if isinstance(X, pl.DataFrame):
        return X[index.tolist()]
    return np.asarray(X)[index]


def plain_columns(X: Any) -> Any:
    """``X`` as numpy only (no pandas/Polars objects), as a serving process receives it:
    numbers and naive datetimes as typed arrays, strings and Polars temporals as object
    arrays of Python values (``None``/``NaN`` for missing)."""
    if isinstance(X, pd.DataFrame):
        return {
            c: X[c].to_numpy() if X[c].dtype.kind in "biufM" else np.array(X[c].tolist(), object)
            for c in X.columns
        }
    if isinstance(X, pl.DataFrame):
        return {
            c: X[c].to_numpy()
            if X[c].dtype.is_numeric() or X[c].dtype == pl.Boolean
            else np.array(X[c].to_list(), object)
            for c in X.columns
        }
    return np.asarray(X)


_SERVE = """
import json, pickle, sys
import skiln
model = skiln.load(sys.argv[1])
with open(sys.argv[2], "rb") as f:
    X = pickle.load(f)
print(json.dumps(model.predict(X).tolist()))
banned = set(sys.argv[3].split(","))
print(json.dumps(sorted({m.split(".")[0] for m in sys.modules} & banned)))
"""


def serve_in_fresh_process(
    bundle: Path, rows: Any, python: str = sys.executable
) -> tuple[np.ndarray, list[str]]:
    """``skiln.load(bundle).predict(rows)`` in a fresh ``python -I`` process.

    Returns the predictions and the forbidden modules (``FORBIDDEN``) that process
    imported. ``rows`` is passed as plain numpy columns (see ``plain_columns``); ``python``
    may be another environment's interpreter (say one with only onnxruntime and numpy).
    """
    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / "rows.pkl"
        payload.write_bytes(pickle.dumps(plain_columns(rows)))
        result = subprocess.run(
            [python, "-I", "-c", _SERVE, str(bundle), str(payload), ",".join(FORBIDDEN)],
            capture_output=True,
            text=True,
            check=True,
        )
    served, imported = result.stdout.strip().splitlines()
    return np.array(json.loads(served)), json.loads(imported)
