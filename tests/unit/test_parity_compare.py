"""Parity comparisons: exact for discrete outputs, tolerant for continuous ones."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.preprocessing import StandardScaler

import skiln
from skiln.verify.parity import compare

BIG = 2**53


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (np.array([BIG, 1], dtype=np.int64), np.array([BIG + 1, 1], dtype=np.int64)),
        (np.array([BIG + 1, 1], dtype=np.int64), np.array([float(BIG), 1.0])),  # mixed
        (np.array([2**63 - 1], dtype=np.int64), np.array([2**63 - 2], dtype=np.uint64)),
        (np.array([2**64 - 1], dtype=np.uint64), np.array([-1], dtype=np.int64)),
    ],
)
def test_discrete_integers_beyond_2_53_are_compared_exactly(
    expected: np.ndarray, actual: np.ndarray
) -> None:
    check = compare("labels", expected, actual, True, atol=1e-5, rtol=1e-5)
    assert not check.passed
    assert check.mismatched_rows == (0,)


def test_equal_discrete_values_pass_including_nan_and_mixed_dtypes() -> None:
    ints = np.array([BIG + 1, -3, 0], dtype=np.int64)
    assert compare("a", ints, ints.copy(), True, 0.0, 0.0).passed
    assert compare("b", np.array([1, 0]), np.array([1.0, 0.0]), True, 0.0, 0.0).passed
    nan = np.array([[1.0, np.nan]])
    assert compare("c", nan, nan.astype(np.float32), True, 0.0, 0.0).passed
    objects = np.array([["x", np.nan]], dtype=object)
    assert compare("d", objects, objects.copy(), True, 0.0, 0.0).passed
    assert not compare("e", objects, np.array([["x", "nan"]], dtype=object), True, 0, 0).passed


@pytest.mark.parametrize("frame", ["pandas", "polars"])
def test_parity_accepts_extra_and_reordered_dataframe_columns(frame: str) -> None:
    train = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [3.0, 1.0, 2.0]})
    sample = train.assign(extra=["u", "v", "w"])[["extra", "b", "a"]]
    scaler = StandardScaler().fit(train)
    model = skiln.export(
        scaler, sample if frame == "pandas" else pl.DataFrame(sample.to_dict("list"))
    )
    assert model.parity_report is not None and model.parity_report["passed"]
    assert model.manifest.input_schema.names == ("a", "b")
    np.testing.assert_allclose(model.transform(sample), scaler.transform(train), rtol=1e-12)
