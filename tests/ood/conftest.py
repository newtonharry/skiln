"""Reusable out-of-distribution parity runner for skiln OOD pools.

``ood_parity`` exports a pipeline twice and compares both graphs to scikit-learn on
probe rows the pipeline never saw (unseen and infrequent categories, NaNs, values beyond
the training range):

1. preprocessing only (``pipe[:-1]``): same feature count, NaN in exactly the same
   cells, exact match on discrete columns (one-hot, missing flags, codes: every column
   whose scikit-learn values are all integral), ``atol``/``rtol`` on the rest;
2. the full pipeline: ``predict`` (exact for classifiers) and ``predict_proba``.

Both exports run skiln's own ``verify="adversarial"`` (sample, ``N = 1``, fuzzed rows and
odd batches) and must pass it.

The comparison here is independent of skiln's own parity report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

import skiln

ATOL = RTOL = 1e-5


@dataclass(frozen=True)
class Parity:
    output: str
    n_rows: int
    n_cols: int
    n_discrete_cols: int
    max_abs_err: float

    def __str__(self) -> str:
        return (
            f"{self.output}: {self.n_rows} rows x {self.n_cols} cols "
            f"({self.n_discrete_cols} exact), max abs err {self.max_abs_err:.3g}"
        )


def _dense(x: Any) -> np.ndarray:
    x = x.toarray() if hasattr(x, "toarray") else x
    return np.asarray(x)


def compare(output: str, expected: Any, actual: Any, *, exact: bool = False) -> Parity:
    exp, act = _dense(expected), _dense(actual)
    assert act.shape == exp.shape, f"{output}: shape {act.shape} != {exp.shape}"
    if exp.dtype.kind in "OUS" or exact:
        assert (exp == act).all(), f"{output}: labels differ in {np.flatnonzero(exp != act)}"
        return Parity(output, len(exp), 1, 1, 0.0)
    exp2 = exp.reshape(len(exp), -1).astype(np.float64)
    act2 = act.reshape(len(act), -1).astype(np.float64)
    np.testing.assert_array_equal(np.isnan(act2), np.isnan(exp2), err_msg=f"{output}: NaN cells")
    discrete = np.all(np.isnan(exp2) | (exp2 == np.round(exp2)), axis=0)
    np.testing.assert_array_equal(act2[:, discrete], exp2[:, discrete], err_msg=f"{output}: exact")
    np.testing.assert_allclose(act2, exp2, atol=ATOL, rtol=RTOL, err_msg=output)
    err = np.abs(np.nan_to_num(act2) - np.nan_to_num(exp2)).max(initial=0.0)
    return Parity(output, len(exp2), exp2.shape[1], int(discrete.sum()), float(err))


def _preprocessing(pipe: Any) -> Any:
    inner = pipe.regressor_ if isinstance(pipe, TransformedTargetRegressor) else pipe
    assert isinstance(inner, Pipeline), "OOD pipelines end in a model after preprocessing"
    return inner[:-1]


def run_ood_parity(pipe: Any, probe: Any) -> list[Parity]:
    prep = _preprocessing(pipe)
    prep_model = skiln.export(prep, probe, atol=ATOL, rtol=RTOL, verify="adversarial")
    expected = prep.transform(probe)
    actual = prep_model.transform(probe)
    assert actual.shape[1] == _dense(expected).shape[1], "feature count differs"
    results = [compare("pipe[:-1].transform", expected, actual)]

    model = skiln.export(pipe, probe, atol=ATOL, rtol=RTOL, verify="adversarial")
    report = model.parity_report
    assert report is not None and report["passed"] and report["mode"] == "adversarial"
    assert report["fuzz_rows_checked"] > 0
    assert report["fuzz_white_box_error"] is None
    assert prep_model.parity_report is not None
    assert prep_model.parity_report["fuzz_white_box_error"] is None
    is_classifier = hasattr(pipe, "classes_")
    results.append(
        compare("predict", pipe.predict(probe), model.predict(probe), exact=is_classifier)
    )
    if is_classifier:
        results.append(
            compare("predict_proba", pipe.predict_proba(probe), model.predict_proba(probe))
        )
    return results


@pytest.fixture
def ood_parity() -> Any:
    return run_ood_parity
