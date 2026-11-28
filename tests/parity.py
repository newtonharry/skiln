"""Independent parity assertions for unit tests (on top of skiln's own parity report)."""

from __future__ import annotations

from typing import Any

import numpy as np

import skiln
from skiln.runtime.model import PortableModel


def dense(x: Any) -> np.ndarray:
    x = x.toarray() if hasattr(x, "toarray") else x
    return np.asarray(x)


def assert_close(actual: Any, expected: Any, *, exact: bool = False, rtol: float = 1e-9) -> None:
    act, exp = dense(actual), dense(expected)
    assert act.shape == exp.shape, f"shape {act.shape} != {exp.shape}"
    if exact or exp.dtype.kind in "OUSb":
        assert (
            (act == exp).all()
            if exp.dtype.kind in "OUS"
            else np.array_equal(act.astype(np.float64), exp.astype(np.float64), equal_nan=True)
        ), f"not exactly equal:\n{act}\n{exp}"
        return
    np.testing.assert_array_equal(np.isnan(act), np.isnan(exp.astype(np.float64)))
    np.testing.assert_allclose(act, exp, rtol=rtol, atol=1e-12)


def exports(est: Any, sample: Any, *, exact: bool = False, **kw: Any) -> PortableModel:
    """Export ``est`` (parity-checked on ``sample``) and compare again independently."""
    model = skiln.export(est, sample, **kw)
    assert model.parity_report is not None and model.parity_report["passed"]
    assert model.parity_report["fuzz_white_box_error"] is None
    task = model.manifest.task
    if task == "transform":
        assert_close(model.transform(sample), est.transform(sample), exact=exact)
    else:
        assert_close(
            model.predict(sample), est.predict(sample), exact=exact or task == "classification"
        )
        if task == "classification" and hasattr(est, "predict_proba"):
            try:
                expected = est.predict_proba(sample)
            except (AttributeError, NotImplementedError):
                return model
            assert_close(model.predict_proba(sample), expected, exact=exact)
    return model
