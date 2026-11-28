"""Infer the ``InputSchema`` a compiled model accepts from the training-side sample.

Supports 2-D ``numpy`` arrays, pandas DataFrames and polars DataFrames. pandas and polars
are recognised by duck typing (their module name), so neither is imported here. The
schema is cross-checked against the fitted pipeline's ``n_features_in_`` and
``feature_names_in_``; problems come back as ``Diagnostic``s, never exceptions.

Dtype mapping (float columns take the export ``precision``):

========================================  ==========================================
sample column                             schema column
========================================  ==========================================
float (any width)                         float64/float32, nullable
int / uint (no nulls)                     int64, not nullable
int with nulls (pandas ``Int64``+NA,      float, nullable (scikit-learn reads NA as NaN)
polars ints with nulls)
bool (no nulls)                           bool, not nullable
str / object of str / string / category   string, nullable (nulls become ``STRING_NULL``)
datetime (pandas ``datetime64[unit]``,    int64 epoch in that unit, nullable, ``temporal``
polars ``Datetime``), polars ``Date``     ``"datetime[unit(, tz)]"`` / ``"date"`` (days);
                                          nulls are ``INT64_MIN`` (NumPy's ``NaT``)
========================================  ==========================================
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.graph import INTERNAL_PREFIX
from skiln.ir.types import ColumnSchema, DType, InputSchema, Precision, Provenance

_HINT = "pass a 2-D numpy array, a pandas DataFrame or a polars DataFrame"


def _error(message: str, fix_hint: str | None = None, *, warning: bool = False) -> Diagnostic:
    return Diagnostic(
        DiagnosticCode.SCHEMA_ERROR,
        Severity.WARNING if warning else Severity.ERROR,
        message,
        Provenance((), "sample"),
        fix_hint,
    )


def _module(obj: Any) -> str:
    return type(obj).__module__.split(".")[0]


def is_pandas(obj: Any) -> bool:
    return _module(obj) == "pandas" and hasattr(obj, "iloc") and hasattr(obj, "dtypes")


def is_polars(obj: Any) -> bool:
    return _module(obj) == "polars" and hasattr(obj, "schema") and hasattr(obj, "null_count")


def infer_schema(
    sample: Any, pipeline: Any, precision: Precision
) -> tuple[InputSchema | None, list[Diagnostic]]:
    """The input schema for ``sample`` plus diagnostics; ``None`` if no schema is possible."""
    float_dtype = DType.FLOAT32 if precision == "float32" else DType.FLOAT64
    diagnostics: list[Diagnostic] = []
    if (is_pandas(sample) or is_polars(sample) or isinstance(sample, np.ndarray)) and (
        len(sample.shape) == 2 and sample.shape[0] == 0
    ):
        return None, [_error("sample has no rows", "pass at least one representative row")]
    if is_pandas(sample) or is_polars(sample):
        reader = _pandas_column if is_pandas(sample) else _polars_column
        names = list(sample.columns)
        duplicates = sorted({str(n) for n in names if names.count(n) > 1})
        if duplicates:  # sample[name] would return a DataFrame, not a column
            return None, [_error(f"duplicate column names {duplicates}", "rename them")]
        columns: list[ColumnSchema] = []
        for name in sample.columns:
            if not isinstance(name, str) or not name:
                diagnostics.append(
                    _error(f"column name {name!r} is not a non-empty string", "rename it")
                )
                continue
            temporal = _temporal(sample[name])
            if temporal is not None:
                columns.append(ColumnSchema(name, DType.INT64, True, temporal))
                continue
            dtype, nullable, problem = reader(sample[name], float_dtype)
            if problem:
                diagnostics.append(_error(f"column {name!r}: {problem}", _HINT))
            else:
                columns.append(ColumnSchema(name, dtype, nullable))
        kind = "dataframe"
    elif isinstance(sample, np.ndarray):
        if sample.ndim != 2 or sample.shape[1] == 0:
            return None, [
                _error(f"sample array must be 2-D with columns, got {sample.shape}", _HINT)
            ]
        dtype, nullable, problem = _array_column(sample.ravel(), float_dtype)
        if problem:
            return None, [_error(f"sample array: {problem}", "use a DataFrame for mixed types")]
        names = _ndarray_names(pipeline, sample.shape[1])
        columns = [ColumnSchema(n, dtype, nullable) for n in names]
        kind = "ndarray"
    else:
        return None, [_error(f"unsupported sample type {type(sample).__name__}", _HINT)]

    reserved = [c.name for c in columns if c.name.startswith(INTERNAL_PREFIX)]
    if reserved:
        diagnostics.append(
            _error(f"column names {reserved} use the reserved prefix {INTERNAL_PREFIX!r}", "rename")
        )
    diagnostics += _cross_check(pipeline, columns, kind)
    if kind == "dataframe":
        fitted = _feature_names(pipeline)
        if fitted is not None:  # keep the fitted columns, in fitted order; extras are dropped
            by_name = {c.name: c for c in columns}
            columns = [by_name[n] for n in fitted if n in by_name]
    if any(d.severity is Severity.ERROR for d in diagnostics) or not columns:
        return None, diagnostics or [_error("sample has no columns", _HINT)]
    return InputSchema(tuple(columns), kind), diagnostics  # type: ignore[arg-type]


def _feature_names(pipeline: Any) -> list[str] | None:
    names = getattr(pipeline, "feature_names_in_", None)
    return None if names is None else [str(n) for n in names]


def _ndarray_names(pipeline: Any, n: int) -> list[str]:
    fitted = _feature_names(pipeline)
    if fitted is not None and len(fitted) == n and len(set(fitted)) == n and all(fitted):
        return fitted
    return [f"x{i}" for i in range(n)]


def _cross_check(pipeline: Any, columns: list[ColumnSchema], kind: str) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    names = [c.name for c in columns]
    fitted = _feature_names(pipeline)
    if fitted is not None and kind == "dataframe":
        missing = [n for n in fitted if n not in names]
        extra = [n for n in names if n not in fitted]
        if missing:
            out.append(
                _error(
                    f"sample is missing column(s) {missing} the pipeline was fitted on",
                    "pass a sample with every column in pipeline.feature_names_in_",
                )
            )
        if extra:
            out.append(
                _error(
                    f"column(s) {extra} were not seen during fit and are left out of the schema",
                    "drop them from the sample to silence this warning",
                    warning=True,
                )
            )
        return out
    n_fitted = getattr(pipeline, "n_features_in_", None)
    if n_fitted is not None and int(n_fitted) != len(columns):
        out.append(
            _error(
                f"sample has {len(columns)} column(s); the pipeline was fitted on {n_fitted}",
                "pass a sample with the same columns used to fit the pipeline",
            )
        )
    return out


# ----------------------------------------------------------------------------- columns

Column = tuple[DType, bool, str | None]
"""(dtype, nullable, problem): ``problem`` is set when the column cannot be represented."""


def _array_column(values: np.ndarray[Any, Any], float_dtype: DType) -> Column:
    kind = values.dtype.kind
    if kind == "f":
        return float_dtype, True, None
    if kind in "iu":
        return DType.INT64, False, _int64_problem(values)
    if kind == "b":
        return DType.BOOL, False, None
    if kind in "UT":
        return DType.STRING, True, None
    if kind == "O":
        return _object_column(values, float_dtype)
    return DType.FLOAT64, True, f"unsupported dtype {values.dtype}"


def _int64_problem(values: Any) -> str | None:
    """Integer values beyond int64 (e.g. large uint64) cannot become an int64 column."""
    info = np.iinfo(np.int64)
    if len(values) and (int(values.max()) > info.max or int(values.min()) < info.min):
        return f"integer values outside [{info.min}, {info.max}] do not fit int64"
    return None


def is_null(v: object) -> bool:
    if v is None or type(v).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(v, np.datetime64 | np.timedelta64):
        return bool(np.isnat(v))
    return isinstance(v, float | np.floating) and math.isnan(v)


def _temporal(series: Any) -> str | None:
    """``ColumnSchema.temporal`` for a pandas/polars datetime or date column, else None."""
    dtype = series.dtype
    if _module(series) == "polars":
        name = type(dtype).__name__ if not isinstance(dtype, type) else dtype.__name__
        if name == "Date":
            return "date"
        if name == "Datetime":
            unit = getattr(dtype, "time_unit", None) or "us"
            tz = getattr(dtype, "time_zone", None)
            return f"datetime[{unit}, {tz}]" if tz else f"datetime[{unit}]"
        return None
    kind = getattr(dtype, "kind", None)
    unit = None
    if kind == "M" and isinstance(dtype, np.dtype):
        unit = np.datetime_data(dtype)[0]
        tz = None
    elif type(dtype).__name__ == "DatetimeTZDtype":
        unit, tz = str(dtype.unit), str(dtype.tz)
    else:
        return None
    unit = unit if unit in ("ns", "us", "ms") else "us"
    return f"datetime[{unit}, {tz}]" if tz else f"datetime[{unit}]"


def _object_column(values: Any, float_dtype: DType) -> Column:
    present = [v for v in values if not is_null(v)]
    if not present:
        return DType.STRING, True, "cannot infer a dtype from an all-null or empty object column"
    if all(isinstance(v, str) for v in present):
        return DType.STRING, True, None
    if all(isinstance(v, int | float | np.integer | np.floating) for v in present) and not any(
        isinstance(v, bool | np.bool_) for v in present
    ):
        return float_dtype, True, None
    kinds = sorted({type(v).__name__ for v in present})
    return DType.STRING, True, f"object column mixes value types {kinds}"


def _pandas_column(series: Any, float_dtype: DType) -> Column:
    dtype = series.dtype
    name = str(dtype)
    has_nulls = bool(series.isna().any())
    if name == "category":
        cats = series.cat.categories
        values = np.asarray(cats.to_numpy())
        if values.dtype.kind in "iub" and has_nulls:
            return float_dtype, True, None
        return (
            _array_column(values, float_dtype)
            if values.dtype != object
            else _object_column(values, float_dtype)
        )
    if name in ("string", "str") or name.startswith("string["):
        return DType.STRING, True, None
    if name in ("boolean",):  # nullable boolean: scikit-learn reads it as float with NaN
        return (float_dtype, True, None) if has_nulls else (DType.BOOL, False, None)
    kind = getattr(dtype, "kind", "O")
    if kind in "iu":
        if has_nulls:
            return float_dtype, True, None
        return DType.INT64, False, _int64_problem(series.to_numpy())
    if kind == "f":
        return float_dtype, True, None
    if kind == "b":
        return DType.BOOL, False, None
    if kind == "O":
        return _object_column(series.to_numpy(dtype=object), float_dtype)
    return DType.FLOAT64, True, f"unsupported pandas dtype {name}"


def _polars_column(series: Any, float_dtype: DType) -> Column:
    dtype = series.dtype
    name = type(dtype).__name__ if not isinstance(dtype, type) else dtype.__name__
    has_nulls = series.null_count() > 0
    if name in ("Float32", "Float64"):
        return float_dtype, True, None
    if name.startswith(("Int", "UInt")):
        if has_nulls:
            return float_dtype, True, None
        return DType.INT64, False, _int64_problem(series.to_numpy())
    if name == "Boolean":
        return (float_dtype, True, None) if has_nulls else (DType.BOOL, False, None)
    if name in ("String", "Utf8", "Categorical", "Enum"):
        return DType.STRING, True, None
    return DType.FLOAT64, True, f"unsupported polars dtype {dtype}"
