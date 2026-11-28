"""Input schema inference from numpy / pandas / polars samples, and mismatch diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

import skiln
from skiln.ir.diagnostics import DiagnosticCode, Severity
from skiln.ir.schema import infer_schema
from skiln.ir.types import ColumnSchema, DType


def _cols(schema: object) -> list[tuple[str, DType, bool]]:
    return [(c.name, c.dtype, c.nullable) for c in schema.columns]  # type: ignore[attr-defined]


def test_ndarray_uses_fitted_feature_names_or_positional_names() -> None:
    X = np.arange(6.0).reshape(3, 2)
    schema, diags = infer_schema(X, StandardScaler().fit(X), "float64")
    assert diags == []
    assert schema is not None and schema.kind == "ndarray"
    assert _cols(schema) == [("x0", DType.FLOAT64, True), ("x1", DType.FLOAT64, True)]

    named = StandardScaler().fit(pd.DataFrame(X, columns=["km", "kg"]))
    schema, _ = infer_schema(X, named, "float32")
    assert schema is not None
    assert _cols(schema) == [("km", DType.FLOAT32, True), ("kg", DType.FLOAT32, True)]

    ints, _ = infer_schema(np.ones((2, 3), dtype=np.int32), None, "float64")
    assert ints is not None and {c.dtype for c in ints.columns} == {DType.INT64}
    strings, _ = infer_schema(np.array([["a", None]], dtype=object), None, "float64")
    assert strings is not None and {c.dtype for c in strings.columns} == {DType.STRING}


def test_pandas_dtypes() -> None:
    df = pd.DataFrame(
        {
            "f64": [1.5, np.nan],
            "f32": np.array([1.0, 2.0], dtype=np.float32),
            "i": [1, 2],
            "nullable_int": pd.array([1, None], dtype="Int64"),
            "full_int": pd.array([1, 2], dtype="Int64"),
            "flag": [True, False],
            "obj": ["a", None],
            "string": pd.array(["a", pd.NA], dtype="string"),
            "cat": pd.Categorical(["x", "y"]),
            "num_obj": pd.Series([1.5, None], dtype=object),
        }
    )
    schema, diags = infer_schema(df, None, "float64")
    assert diags == []
    assert schema is not None and schema.kind == "dataframe"
    assert _cols(schema) == [
        ("f64", DType.FLOAT64, True),
        ("f32", DType.FLOAT64, True),
        ("i", DType.INT64, False),
        ("nullable_int", DType.FLOAT64, True),
        ("full_int", DType.INT64, False),
        ("flag", DType.BOOL, False),
        ("obj", DType.STRING, True),
        ("string", DType.STRING, True),
        ("cat", DType.STRING, True),
        ("num_obj", DType.FLOAT64, True),
    ]


def test_polars_dtypes() -> None:
    df = pl.DataFrame(
        {
            "f": [1.5, None],
            "i": [1, 2],
            "i_null": [1, None],
            "b": [True, False],
            "s": ["a", None],
            "c": pl.Series(["x", "y"], dtype=pl.Categorical),
        }
    )
    schema, diags = infer_schema(df, None, "float32")
    assert diags == []
    assert schema is not None
    assert _cols(schema) == [
        ("f", DType.FLOAT32, True),
        ("i", DType.INT64, False),
        ("i_null", DType.FLOAT32, True),
        ("b", DType.BOOL, False),
        ("s", DType.STRING, True),
        ("c", DType.STRING, True),
    ]


@pytest.mark.parametrize(
    ("sample", "match"),
    [
        ([[1.0, 2.0]], "unsupported sample type list"),
        (np.ones(3), "must be 2-D"),
        (np.array([["a", 1]], dtype=object), "mixes value types"),
        (pd.DataFrame({"t": pd.to_datetime(["2026-01-01"])}), "unsupported pandas dtype"),
        (
            pl.DataFrame({"d": [pl.date(2026, 1, 1)]}).with_columns(pl.col("d")),
            "unsupported polars",
        ),
    ],
)
def test_unsupported_samples_are_schema_errors(sample: object, match: str) -> None:
    schema, diags = infer_schema(sample, None, "float64")
    assert schema is None
    assert any(d.code is DiagnosticCode.SCHEMA_ERROR and match in d.message for d in diags)


def test_mismatch_with_fitted_pipeline_metadata() -> None:
    fitted = LinearRegression().fit(
        pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 0.0, 1.0]}), [0, 1, 2]
    )
    missing = pd.DataFrame({"a": [1.0]})
    schema, diags = infer_schema(missing, fitted, "float64")
    assert schema is None
    assert [d.severity for d in diags] == [Severity.ERROR]
    assert "missing column(s) ['b']" in diags[0].message

    extra = pd.DataFrame({"z": ["x"], "b": [1.0], "a": [2.0]})
    schema, diags = infer_schema(extra, fitted, "float64")
    assert schema is not None
    assert schema.names == ("a", "b")  # fitted order; the unseen column is dropped
    assert [(d.severity, d.code) for d in diags] == [
        (Severity.WARNING, DiagnosticCode.SCHEMA_ERROR)
    ]

    positional = LinearRegression().fit(np.ones((3, 3)), [0, 1, 2])
    schema, diags = infer_schema(np.ones((2, 2)), positional, "float64")
    assert schema is None
    assert "fitted on 3" in diags[0].message


def test_check_reports_schema_problems_without_raising() -> None:
    fitted = LinearRegression().fit(np.ones((3, 3)), [0, 1, 2])
    report = skiln.check(fitted, np.ones((2, 2)))
    assert not report.ok
    assert report.errors[0].code is DiagnosticCode.SCHEMA_ERROR
    assert report.errors[0].provenance is not None
    with pytest.raises(skiln.PortabilityError, match="SKL009"):
        skiln.export(fitted, np.ones((2, 2)))


def test_output_name_collision_is_reported() -> None:
    X = pd.DataFrame({"prediction": [0.0, 1.0, 2.0]})
    report = skiln.check(LinearRegression().fit(X, [0, 1, 2]), X)
    assert "collide" in report.errors[0].message


def test_exported_schema_round_trips_through_the_manifest(tmp_path: object) -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, None], "n": [1, 2, 3]})
    fitted = StandardScaler().fit(pd.DataFrame({"a": [1.0, 2.0, np.nan], "n": [1, 2, 3]}))
    model = skiln.export(fitted, df)
    assert model.manifest.input_schema.columns == (
        ColumnSchema("a", DType.FLOAT64, True),
        ColumnSchema("n", DType.INT64, False),
    )


def test_duplicate_dataframe_columns_are_a_schema_error() -> None:
    df = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
    fitted = StandardScaler().fit(np.ones((2, 2)))
    report = skiln.check(fitted, df)
    assert [(d.code, d.message) for d in report.errors] == [
        (DiagnosticCode.SCHEMA_ERROR, "duplicate column names ['a']")
    ]
    with pytest.raises(skiln.PortabilityError, match="duplicate column names"):
        skiln.export(fitted, df)


@pytest.mark.parametrize(
    "sample",
    [
        pd.DataFrame({"a": pd.Series([None, np.nan], dtype=object)}),
        np.array([[None], [None]], dtype=object),
    ],
)
def test_object_columns_without_values_have_no_inferable_dtype(sample: object) -> None:
    schema, diags = infer_schema(sample, None, "float64")
    assert schema is None
    assert [d.code for d in diags] == [DiagnosticCode.SCHEMA_ERROR]
    assert "all-null or empty object column" in diags[0].message


def test_zero_row_samples_are_rejected_before_dtype_inference() -> None:
    schema, diags = infer_schema(pd.DataFrame({"a": pd.Series([], dtype=object)}), None, "float64")
    assert schema is None
    assert [(d.code, d.message) for d in diags] == [
        (DiagnosticCode.SCHEMA_ERROR, "sample has no rows")
    ]


def test_float32_nan_in_an_object_column_is_a_null() -> None:
    df = pd.DataFrame(
        {
            "s": pd.Series(["a", np.float32("nan")], dtype=object),
            "f": pd.Series([1.5, np.float32("nan")], dtype=object),
        }
    )
    schema, diags = infer_schema(df, None, "float64")
    assert diags == []
    assert _cols(schema) == [("s", DType.STRING, True), ("f", DType.FLOAT64, True)]


@pytest.mark.parametrize("frame", ["numpy", "pandas", "polars"])
def test_uint64_values_beyond_int64_are_a_schema_error(frame: str) -> None:
    def build(values: list[int]) -> object:
        arr = np.array(values, dtype=np.uint64)
        if frame == "numpy":
            return arr[:, None]
        return pd.DataFrame({"a": arr}) if frame == "pandas" else pl.DataFrame({"a": arr})

    schema, diags = infer_schema(build([2**63, 1]), None, "float64")
    assert schema is None
    assert [d.code for d in diags] == [DiagnosticCode.SCHEMA_ERROR]
    assert "do not fit int64" in diags[0].message
    schema, diags = infer_schema(build([2**63 - 1, 1]), None, "float64")
    assert diags == [] and schema is not None
    assert schema.columns[0].dtype is DType.INT64
