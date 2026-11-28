"""Inputs reach ONNX Runtime exactly, or fail with ``InputValidationError`` — never silently."""

from __future__ import annotations

import datetime
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import skiln
from skiln.ir.types import STRING_NULL, ColumnSchema, DType
from skiln.runtime import BundleIntegrityError, PortableModel
from skiln.runtime.model import _coerce
from tests.conftest import linear_reference

pytestmark = pytest.mark.filterwarnings("error")  # a NumPy RuntimeWarning fails the test

BIG = 2**60 + 1  # not representable in float64


def _identity_rows(model: PortableModel, n: Any, k: Any, flag: Any) -> list[list[int]]:
    return model.transform({"n": n, "k": k, "flag": flag}).tolist()  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- batch shape


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        ({"x0": [1.0, 2.0, 3.0], "x1": [1.0]}, r"same length: \{'x0': 3, 'x1': 1\}"),
        ({"x0": [1.0, 2.0], "x1": []}, r"same length: \{'x0': 2, 'x1': 0\}"),
    ],
)
def test_ndarray_schema_rejects_mismatched_column_lengths(
    regression_model: PortableModel, frame: dict[str, Any], match: str
) -> None:
    with pytest.raises(skiln.InputValidationError, match=match):
        regression_model.predict(frame)


def test_dataframe_schema_rejects_mismatched_column_lengths(
    transform_model: PortableModel,
) -> None:
    """Without the check, ONNX Runtime would broadcast the length-1 column across N rows."""
    with pytest.raises(skiln.InputValidationError, match=r"\{'a': 1, 'city': 3\}"):
        transform_model.transform({"a": [1.0], "city": ["syd", "perth", "syd"]})


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_single_row_batches(
    n: int,
    regression_model: PortableModel,
    transform_model: PortableModel,
    classifier_model: PortableModel,
) -> None:
    X = np.arange(2 * n, dtype=np.float64).reshape(n, 2)
    np.testing.assert_array_equal(regression_model.predict(X), linear_reference(X))
    assert regression_model.predict({"x0": X[:, 0], "x1": X[:, 1]}).shape == (n,)
    assert classifier_model.predict_proba(X).shape == (n, 2)
    assert classifier_model.predict(X).shape == (n,)
    frame = {"a": [1.5] * n, "city": ["sydney"] * n}  # n=0: plain empty lists
    np.testing.assert_array_equal(
        transform_model.transform(frame), np.array([[3.0, 1.0]] * n).reshape(n, 2)
    )
    typed = pl.DataFrame(frame, schema={"a": pl.Float64, "city": pl.String})
    assert transform_model.transform(typed).shape == (n, 2)


# --------------------------------------------------------------------------- strings


@pytest.mark.skipif(not hasattr(np.dtypes, "StringDType"), reason="NumPy 2 StringDType")
def test_numpy_string_dtype_is_accepted(transform_model: PortableModel) -> None:
    city = np.array(["sydney", "perth"], dtype=np.dtypes.StringDType())
    np.testing.assert_array_equal(
        transform_model.transform({"a": [1.0, 2.0], "city": city}), [[2.0, 1.0], [4.0, 0.0]]
    )


@pytest.mark.parametrize(
    "city",
    [
        np.array(["syd", None], dtype=object),
        np.array(["syd", np.nan], dtype=object),
        pd.array(["syd", pd.NA], dtype="string"),
        pd.Series(["syd", None], dtype=object),
    ],
    ids=["None", "NaN", "pd.NA", "pandas-object-None"],
)
def test_string_nulls_report_nulls(transform_model: PortableModel, city: Any) -> None:
    with pytest.raises(skiln.InputValidationError, match=r"\(string\) contains nulls"):
        transform_model.transform({"a": [1.0, 2.0], "city": city})


def test_mixed_object_strings_are_rejected(transform_model: PortableModel) -> None:
    with pytest.raises(skiln.InputValidationError, match="only str values"):
        transform_model.transform({"a": [1.0, 2.0], "city": np.array(["syd", 3], dtype=object)})


def test_string_labeled_classifier(string_label_model: PortableModel) -> None:
    X = np.array([[0.0, 0.0], [-3.0, 0.0], [1.0, 2.0]])
    labels = string_label_model.predict(X)
    p = 1 / (1 + np.exp(-linear_reference(X)))
    assert labels.tolist() == ["dear" if pi > 0.5 else "cheap" for pi in p]
    np.testing.assert_allclose(string_label_model.predict_proba(X)[:, 1], p, rtol=1e-12)


# --------------------------------------------------------------------------- numeric objects


@pytest.mark.parametrize("bad", ["1.5", b"1.5", bytearray(b"1"), object(), "nan"], ids=repr)
def test_object_columns_never_parse_strings_as_numbers(
    regression_model: PortableModel, integer_model: PortableModel, bad: Any
) -> None:
    column = np.array([1.0, bad], dtype=object)
    with pytest.raises(skiln.InputValidationError, match="must be numeric"):
        regression_model.predict({"x0": column, "x1": [1.0, 2.0]})
    with pytest.raises(skiln.InputValidationError, match="must be numeric"):
        _identity_rows(integer_model, np.array([1, bad], dtype=object), [1, 2], [True, False])


def test_int64_keeps_full_precision_from_every_container(integer_model: PortableModel) -> None:
    expected = [[BIG, 7, 1], [-BIG, -7, 0]]
    containers = [
        np.array([BIG, -BIG], dtype=object),  # nullable column read as objects
        [BIG, -BIG],
        np.array([BIG, -BIG], dtype=np.int64),
        pd.Series([BIG, -BIG], dtype="Int64"),
        pl.Series([BIG, -BIG], dtype=pl.Int64),
    ]
    for n in containers:
        assert _identity_rows(integer_model, n, [7, -7], [True, False]) == expected
    frame = pd.DataFrame({"n": [BIG, -BIG], "k": [7, -7], "flag": [True, False]})
    assert integer_model.transform(frame).tolist() == expected


def test_object_numbers_with_nulls(
    regression_model: PortableModel, integer_model: PortableModel
) -> None:
    pred = regression_model.predict({"x0": np.array([1, None], dtype=object), "x1": [0.0, 0.0]})
    np.testing.assert_array_equal(pred, linear_reference(np.array([[1.0, 0.0], [np.nan, 0.0]])))
    for nullish in (None, np.nan, pd.NA):
        with pytest.raises(skiln.InputValidationError, match=r"\(int64\) contains nulls"):
            _identity_rows(integer_model, np.array([1, nullish], dtype=object), [1, 2], [1, 0])


def test_whole_floats_and_bools_in_object_columns(integer_model: PortableModel) -> None:
    rows = _identity_rows(
        integer_model,
        np.array([3.0, np.int64(4)], dtype=object),
        np.array([np.int32(5), 6], dtype=object),
        np.array([True, 0], dtype=object),
    )
    assert rows == [[3, 5, 1], [4, 6, 0]]


@pytest.mark.parametrize(
    ("n", "k", "flag", "match"),
    [
        (np.array([True, 1], dtype=object), [1, 2], [1, 0], r"\(int64\) got bool"),
        (np.array([True, False]), [1, 2], [1, 0], r"\(int64\) got bool"),
        (np.array([1.5, 1], dtype=object), [1, 2], [1, 0], "non-integer"),
        ([1.5, 1.0], [1, 2], [1, 0], "non-integer"),
        ([1, 2], [1, 2], np.array([2, 0], dtype=object), "other than 0/1"),
        ([1, 2], [1, 2], [0.5, 1.0], "other than 0/1"),
        ([1, 2], [1, 2], np.array([True, None], dtype=object), r"\(bool\) contains nulls"),
    ],
)
def test_integer_and_bool_type_errors(
    integer_model: PortableModel, n: Any, k: Any, flag: Any, match: str
) -> None:
    with pytest.raises(skiln.InputValidationError, match=match):
        _identity_rows(integer_model, n, k, flag)


# --------------------------------------------------------------------------- integer ranges

I64_MIN, I64_MAX = -(2**63), 2**63 - 1
I32_MIN, I32_MAX = -(2**31), 2**31 - 1


@pytest.mark.parametrize(
    "n",
    [
        [1e20, 0.0],
        [2.0**63, 0.0],  # float(2**63 - 1) rounds up to 2**63: out of range
        [-(2.0**63) - 2048.0, 0.0],  # next float below int64 min
        np.array([I64_MAX + 1, 0], dtype=object),
        np.array([I64_MIN - 1, 0], dtype=object),
        [2**64, 0],  # NumPy keeps this as a Python int in an object array
        np.array([np.iinfo(np.uint64).max, 0], dtype=np.uint64),
    ],
    ids=["1e20", "2.0**63", "below-min-float", "max+1", "min-1", "2**64", "uint64-max"],
)
def test_int64_overflow_is_rejected(integer_model: PortableModel, n: Any) -> None:
    with pytest.raises(skiln.InputValidationError, match=r"\(int64\) has values outside"):
        _identity_rows(integer_model, n, [1, 2], [1, 0])


@pytest.mark.parametrize(
    "k",
    [
        np.array([I32_MAX + 1, 0], dtype=np.int64),
        np.array([I32_MIN - 1, 0], dtype=np.int64),
        [2.0**31, 0.0],
        np.array([I32_MAX + 1, 0], dtype=object),
    ],
    ids=["int64-max+1", "int64-min-1", "float-2**31", "object-max+1"],
)
def test_int32_overflow_is_rejected(integer_model: PortableModel, k: Any) -> None:
    with pytest.raises(skiln.InputValidationError, match=r"\(int32\) has values outside"):
        _identity_rows(integer_model, [1, 2], k, [1, 0])


def test_integer_range_bounds_are_inclusive(integer_model: PortableModel) -> None:
    rows = _identity_rows(
        integer_model,
        np.array([I64_MIN, I64_MAX], dtype=object),
        np.array([I32_MIN, I32_MAX], dtype=np.int64),
        [0, 1],
    )
    assert rows == [[I64_MIN, I32_MIN, 0], [I64_MAX, I32_MAX, 1]]
    assert _identity_rows(integer_model, [-(2.0**63), 0.0], [1, 2], [0, 1])[0][0] == I64_MIN


# --------------------------------------------------------------------------- floats


def test_non_nullable_float_rejects_nan_and_float32_rejects_overflow() -> None:
    strict = ColumnSchema("x", DType.FLOAT64, nullable=False)
    with pytest.raises(skiln.InputValidationError, match="not nullable but contains NaN"):
        _coerce([1.0, np.nan], strict)
    with pytest.raises(skiln.InputValidationError, match="not nullable but contains NaN"):
        _coerce(np.array([1.0, None], dtype=object), strict)
    f32 = ColumnSchema("x", DType.FLOAT32)
    with pytest.raises(skiln.InputValidationError, match=r"\(float32\) has finite values beyond"):
        _coerce([1e300, 0.0], f32)
    assert _coerce([np.inf, np.nan, 1.0], f32).dtype == np.float32
    with pytest.raises(skiln.InputValidationError, match="beyond float64"):
        _coerce(np.array([10**400], dtype=object), ColumnSchema("x", DType.FLOAT64))


# --------------------------------------------------------------------------- graph outputs


def test_graph_outputs_must_match_the_task(
    regression_model: PortableModel,
    classifier_model: PortableModel,
    transform_model: PortableModel,
) -> None:
    for onnx_bytes, manifest in [
        (regression_model.onnx_bytes, classifier_model.manifest),
        (classifier_model.onnx_bytes, regression_model.manifest),
    ]:
        with pytest.raises(BundleIntegrityError, match="graph outputs"):
            PortableModel(onnx_bytes, manifest).predict(np.ones((1, 2)))
    as_regression = replace(transform_model.manifest, task="regression")
    mislabeled = PortableModel(transform_model.onnx_bytes, as_regression)
    with pytest.raises(BundleIntegrityError, match=r"must have: \[.prediction.\]"):
        mislabeled.predict({"a": [1.0], "city": ["syd"]})


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max, reason="longdouble is float64 here"
)
def test_longdouble_overflow_is_an_input_error_not_a_warning(
    regression_model: PortableModel,
) -> None:
    huge = np.array([[np.longdouble("1e400"), 1.0]], dtype=np.longdouble)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning from the narrowing cast
        with pytest.raises(
            skiln.InputValidationError, match=r"\(float64\) has finite values beyond"
        ):
            regression_model.predict(huge)
    fine = np.array([[np.longdouble("1.5"), 2.0]], dtype=np.longdouble)
    np.testing.assert_array_equal(regression_model.predict(fine), [2.0 * 1.5 - 0.5 * 2.0 + 0.25])


def test_nullable_string_columns_map_nulls_to_the_null_token(
    transform_model: PortableModel,
) -> None:
    nullable = replace(
        transform_model.manifest,
        input_schema=replace(
            transform_model.manifest.input_schema,
            columns=(ColumnSchema("a", DType.FLOAT64), ColumnSchema("city", DType.STRING)),
        ),
    )
    model = PortableModel(transform_model.onnx_bytes, nullable)
    out = model.transform({"a": [1.0, 1.0], "city": np.array(["syd", None], dtype=object)})
    np.testing.assert_array_equal(out, [[2.0, 1.0], [2.0, 0.0]])  # the null token is not "syd*"
    with pytest.raises(skiln.InputValidationError, match="reserved null token"):
        model.transform({"a": [1.0], "city": [STRING_NULL]})


# --------------------------------------------------------------------------- review regressions


NEAR_MISSES = [
    STRING_NULL[:-1],
    STRING_NULL[1:],
    "\x00skiln:null\x00",  # the old NUL-terminated token
    "\x00skiln:null",  # what a <U array made of the old token
    "skiln:null",
]
STRING_CONTAINERS = {
    "object": lambda v: np.array(v, dtype=object),
    "unicode": lambda v: np.array([x for x in v if x is not None], dtype=str),
    "stringdtype": lambda v: np.array(
        [x for x in v if x is not None], dtype=np.dtypes.StringDType()
    ),
    "pandas": lambda v: pd.Series(v, dtype=object),
    "pandas_string": lambda v: pd.Series(v, dtype="string"),
    "polars": lambda v: pl.Series(v, dtype=pl.String),
}


def _nullable_city_model(transform_model: PortableModel) -> PortableModel:
    nullable = replace(
        transform_model.manifest,
        input_schema=replace(
            transform_model.manifest.input_schema,
            columns=(ColumnSchema("a", DType.FLOAT64), ColumnSchema("city", DType.STRING)),
        ),
    )
    return PortableModel(transform_model.onnx_bytes, nullable)


def _city_feed(model: PortableModel, city: Any) -> list[Any]:
    return model._feeds({"a": np.ones(len(city)), "city": city})["city"].tolist()  # type: ignore[no-any-return]


@pytest.mark.parametrize("container", sorted(STRING_CONTAINERS))
def test_null_token_is_rejected_exactly_in_every_string_container(
    transform_model: PortableModel, container: str
) -> None:
    """The token itself is rejected; strings that differ from it by a byte pass unchanged."""
    model = _nullable_city_model(transform_model)
    make = STRING_CONTAINERS[container]
    with pytest.raises(skiln.InputValidationError, match="reserved null token"):
        _city_feed(model, make(["syd", STRING_NULL]))
    near = make(["syd", *NEAR_MISSES])
    assert _city_feed(model, near) == [str(v) for v in near]  # <U strips trailing NULs itself


@pytest.mark.parametrize("container", ["object", "pandas", "pandas_string", "polars"])
def test_nulls_become_the_token_next_to_near_miss_strings(
    transform_model: PortableModel, container: str
) -> None:
    model = _nullable_city_model(transform_model)
    values = _city_feed(model, STRING_CONTAINERS[container]([None, *NEAR_MISSES]))
    assert values == [STRING_NULL, *NEAR_MISSES]


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max, reason="longdouble is float64 here"
)
@pytest.mark.parametrize("dtype", [DType.FLOAT64, DType.FLOAT32])
def test_object_longdouble_beyond_float64_is_an_input_error(dtype: DType) -> None:
    col = ColumnSchema("x", dtype)
    with pytest.raises(skiln.InputValidationError, match="beyond"):  # and no RuntimeWarning
        _coerce(np.array([np.longdouble("1e400"), 1.0], dtype=object), col)
    with pytest.raises(skiln.InputValidationError, match="beyond"):
        _coerce(np.array([-np.longdouble("1e400")], dtype=object), col)
    out = _coerce(np.array([np.longdouble("1.5"), np.longdouble("inf"), None], dtype=object), col)
    np.testing.assert_array_equal(out, np.array([1.5, np.inf, np.nan], dtype=out.dtype))


def test_object_values_beyond_float32_are_rejected_for_float32_columns() -> None:
    col = ColumnSchema("x", DType.FLOAT32)
    for big in (np.float64(1e300), 10**39):
        with pytest.raises(skiln.InputValidationError, match=r"\(float32\) has finite values"):
            _coerce(np.array([big], dtype=object), col)


_IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
_MST = datetime.timezone(-datetime.timedelta(hours=7))
_US_PER_DAY = 86_400 * 10**6


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # 0001-01-01 00:00+05:30 is 0000-12-31 18:30 UTC (before datetime.min)
        (datetime.datetime(1, 1, 1, tzinfo=_IST), -719162 * _US_PER_DAY - 19_800 * 10**6),
        # 9999-12-31 23:59:59.999999-07:00 is 10000-01-01 06:59:59.999999 UTC (past .max)
        (
            datetime.datetime(9999, 12, 31, 23, 59, 59, 999_999, tzinfo=_MST),
            2_932_897 * _US_PER_DAY + (6 * 3600 + 59 * 60 + 59) * 10**6 + 999_999,
        ),
    ],
)
def test_aware_datetimes_at_the_calendar_edges_convert_exactly(
    value: datetime.datetime, expected: int
) -> None:
    """astimezone(UTC) overflows at years 1 and 9999; subtracting an aware epoch does not."""
    col = ColumnSchema("t", DType.INT64, True, "datetime[us]")
    assert _coerce(np.array([value], dtype=object), col).tolist() == [expected]
