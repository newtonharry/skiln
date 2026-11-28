from __future__ import annotations

import pytest

import skiln
from skiln import Diagnostic, DiagnosticCode, PortabilityError, PortabilityReport, Severity
from skiln.ir.types import (
    ColumnSchema,
    DType,
    InputSchema,
    OutputSchema,
    Provenance,
    TensorType,
)


def _diag(severity: Severity, code: DiagnosticCode = DiagnosticCode.SCHEMA_ERROR) -> Diagnostic:
    return Diagnostic(code=code, severity=severity, message=f"{severity} message")


# --------------------------------------------------------------------------- IR types


def test_input_schema_names_and_dataframe_mixed_dtypes() -> None:
    schema = InputSchema(
        columns=(ColumnSchema("km", DType.FLOAT64), ColumnSchema("state", DType.STRING)),
        kind="dataframe",
    )
    assert schema.names == ("km", "state")
    assert schema.columns[0].nullable is True


def test_input_schema_rejects_duplicates_empty_and_mixed_ndarray() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        InputSchema((ColumnSchema("a", DType.FLOAT64), ColumnSchema("a", DType.FLOAT64)), "ndarray")
    with pytest.raises(ValueError, match="at least one"):
        InputSchema((), "dataframe")
    with pytest.raises(ValueError, match="share one dtype"):
        InputSchema((ColumnSchema("a", DType.FLOAT64), ColumnSchema("b", DType.INT64)), "ndarray")
    with pytest.raises(ValueError, match="non-empty"):
        ColumnSchema("", DType.FLOAT64)


def test_shapes_accept_fixed_symbolic_unknown_and_reject_bad_dims() -> None:
    assert TensorType(DType.FLOAT64, ("N", 3, None)).shape == ("N", 3, None)
    assert OutputSchema(("y",), DType.FLOAT64, ("N",)).names == ("y",)
    with pytest.raises(ValueError):
        TensorType(DType.FLOAT64, (-1,))
    with pytest.raises(TypeError):
        TensorType(DType.FLOAT64, (True,))  # bool is not a dim
    with pytest.raises(TypeError):
        OutputSchema(("y",), DType.FLOAT64, (1.5,))  # type: ignore[arg-type]


def test_dtype_values_are_stable_wire_names() -> None:
    assert [d.value for d in DType] == ["float64", "float32", "int64", "int32", "bool", "string"]


def test_provenance_format() -> None:
    p = Provenance(("pipeline", "prep", "km_log"), "polars.Expr", "pl.col('km').log1p()")
    assert p.format() == "pipeline > prep > km_log (polars.Expr): pl.col('km').log1p()"
    assert Provenance((), "Pipeline").format() == "<root> (Pipeline)"


# --------------------------------------------------------------------------- diagnostics


def test_report_ok_iff_no_errors() -> None:
    assert PortabilityReport("onnx-strict").ok
    warn_only = PortabilityReport("onnx-strict", (_diag(Severity.WARNING), _diag(Severity.INFO)))
    assert warn_only.ok
    assert len(warn_only.warnings) == 1
    assert warn_only.errors == ()
    failed = PortabilityReport("onnx-strict", (_diag(Severity.INFO), _diag(Severity.ERROR)))
    assert not failed.ok
    assert [d.severity for d in failed.errors] == [Severity.ERROR]


def test_raise_for_errors_carries_report() -> None:
    PortabilityReport("onnx-boundary", (_diag(Severity.WARNING),)).raise_for_errors()
    report = PortabilityReport("onnx-strict", (_diag(Severity.ERROR, DiagnosticCode.UDF_REJECTED),))
    with pytest.raises(PortabilityError) as excinfo:
        report.raise_for_errors()
    assert excinfo.value.report is report
    assert "SKL004" in str(excinfo.value)


def test_format_orders_errors_first_with_provenance_fix_and_counterexample() -> None:
    report = PortabilityReport(
        target="onnx-strict",
        diagnostics=(
            Diagnostic(
                DiagnosticCode.LOOKUP_TABLE_SIZE,
                Severity.WARNING,
                "category map has 250000 entries",
            ),
            Diagnostic(
                DiagnosticCode.PARITY_FAILURE,
                Severity.ERROR,
                "prediction differs from scikit-learn",
                provenance=Provenance(("pipeline", "model"), "xgboost.XGBRegressor"),
                fix_hint="export with precision='float64'",
                counterexample={"km": 0.1, "state": "NSW"},
            ),
        ),
    )
    text = report.format()
    lines = text.splitlines()
    assert lines[0] == (
        "skiln portability report: target=onnx-strict precision=float64: "
        "FAILED (1 error, 1 warning)"
    )
    assert lines[1].split()[:2] == ["ERROR", "SKL007"]
    assert "at: pipeline > model (xgboost.XGBRegressor)" in text
    assert "fix: export with precision='float64'" in text
    assert 'counterexample: {"km": 0.1, "state": "NSW"}' in text
    assert lines[-1].split()[:2] == ["WARNING", "SKL008"]


def test_diagnostic_codes_are_unique() -> None:
    codes = [c.value for c in DiagnosticCode]
    assert len(codes) == len(set(codes))


def test_export_and_check_validate_their_arguments() -> None:
    import numpy as np
    from sklearn.linear_model import LinearRegression

    X = np.arange(6.0).reshape(3, 2)
    fitted = LinearRegression().fit(X, [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="target must be one of"):
        skiln.export(fitted, X, target="tflite")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision must be one of"):
        skiln.check(fitted, X, precision="float16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="verify must be one of"):
        skiln.check(fitted, X, verify="maybe")  # type: ignore[arg-type]
    report = skiln.check(fitted, X, target="onnx-boundary", verify="none")
    assert report.ok and report.target == "onnx-boundary"
    unsupported = skiln.check(object(), X)
    assert [d.code for d in unsupported.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
