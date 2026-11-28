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
