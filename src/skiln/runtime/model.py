"""``PortableModel``: a compiled graph plus its manifest, served with ONNX Runtime.

HARD INVARIANT: this module imports only numpy, onnxruntime, the standard library and
other ``skiln.runtime`` / ``skiln.ir.types`` modules. DataFrames are handled by duck
typing so serving never imports polars or pandas.

Graph I/O conventions (fixed by manifest schema 1.0):

- inputs follow ``InputSchema`` (one 1-D input per column, or a single 2-D ``ndarray``);
- outputs are named by task: ``prediction`` (regression), ``label`` + ``probabilities``
  (classification), ``transformed`` (transform).
"""

from __future__ import annotations

import datetime as _dt
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from skiln.ir.types import STRING_NULL, ColumnSchema, DType, parse_temporal
from skiln.runtime.bundle import BundleIntegrityError, read_bundle, write_bundle
from skiln.runtime.manifest import BundleManifest

PREDICTION = "prediction"
LABEL = "label"
PROBABILITIES = "probabilities"
TRANSFORMED = "transformed"
TASK_OUTPUTS: dict[str, tuple[str, ...]] = {
    "regression": (PREDICTION,),
    "classification": (LABEL, PROBABILITIES),
    "transform": (TRANSFORMED,),
}

_NP_DTYPES: dict[DType, np.dtype[Any]] = {
    DType.FLOAT64: np.dtype(np.float64),
    DType.FLOAT32: np.dtype(np.float32),
    DType.INT64: np.dtype(np.int64),
    DType.INT32: np.dtype(np.int32),
    DType.BOOL: np.dtype(np.bool_),
    DType.STRING: np.dtype(object),
}
_FLOATS = (DType.FLOAT64, DType.FLOAT32)
_NUMBER_TYPES = (int, float, np.integer, np.floating, np.bool_)  # Python bool is an int


class InputValidationError(ValueError):
    """Input data does not match the bundle's ``InputSchema``."""


class PortableModel:
    """A verified ONNX graph and its manifest. Build with ``skiln.export``/``skiln.load``."""

    def __init__(
        self,
        onnx_bytes: bytes,
        manifest: BundleManifest,
        parity_report: dict[str, Any] | None = None,
        *,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        self.onnx_bytes = onnx_bytes
        self.manifest = manifest
        self.parity_report = parity_report
        self.providers = tuple(providers)
        self._session: Any = None

    def __repr__(self) -> str:
        m = self.manifest
        return (
            f"PortableModel(task={m.task!r}, target={m.target!r}, precision={m.precision!r}, "
            f"inputs={len(m.input_schema.columns)}, onnx_bytes={len(self.onnx_bytes)})"
        )

    # ------------------------------------------------------------------ inference

    @property
    def session(self) -> Any:
        """The lazily created ``onnxruntime.InferenceSession``."""
        if self._session is None:
            session = ort.InferenceSession(self.onnx_bytes, providers=list(self.providers))
            schema = self.manifest.input_schema
            got = sorted(i.name for i in session.get_inputs())
            mismatch = len(got) != 1 if schema.kind == "ndarray" else got != sorted(schema.names)
            if mismatch:
                raise BundleIntegrityError(
                    f"graph inputs {got} do not match the manifest {schema.kind} input schema "
                    f"{list(schema.names)}"
                )
            outputs = sorted(o.name for o in session.get_outputs())
            expected = sorted(TASK_OUTPUTS[self.manifest.task])
            if outputs != expected:
                raise BundleIntegrityError(
                    f"graph outputs {outputs} do not match the outputs a "
                    f"{self.manifest.task} bundle must have: {expected}"
                )
            self._session = session
        return self._session

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        """Predictions (regression) or labels (classification), shaped like scikit-learn."""
        if self.manifest.task == "transform":
            raise TypeError("this bundle is a transformer; call .transform(X)")
        name = PREDICTION if self.manifest.task == "regression" else LABEL
        out = self._run(X, name)
        if len(self.manifest.output_schema.shape) == 1 and out.ndim == 2 and out.shape[1] == 1:
            out = out[:, 0]
        return out

    def predict_proba(self, X: Any) -> np.ndarray[Any, Any]:
        """Class probabilities, columns ordered as ``manifest.classes``."""
        if self.manifest.task != "classification":
            raise TypeError(
                f"predict_proba needs a classification bundle, not {self.manifest.task}"
            )
        return self._run(X, PROBABILITIES)

    def transform(self, X: Any) -> np.ndarray[Any, Any]:
        """Transformed feature matrix, columns named by ``manifest.output_schema.names``."""
        if self.manifest.task != "transform":
            raise TypeError(f"transform needs a transform bundle, not {self.manifest.task}")
        return self._run(X, TRANSFORMED)

    def _run(self, X: Any, output: str) -> np.ndarray[Any, Any]:
        feeds = self._feeds(X)
        (result,) = self.session.run([output], feeds)
        return np.asarray(result)

    def _feeds(self, X: Any) -> dict[str, np.ndarray[Any, Any]]:
        schema = self.manifest.input_schema
        columns = _columns(X, schema.columns)
        coerced = {c.name: _coerce(columns[c.name], c) for c in schema.columns}
        lengths = {name: len(values) for name, values in coerced.items()}
        if len(set(lengths.values())) > 1:
            raise InputValidationError(f"input columns must all have the same length: {lengths}")
        if schema.kind == "dataframe":
            return coerced
        (input_name,) = (i.name for i in self.session.get_inputs())
        return {input_name: np.stack(list(coerced.values()), axis=1)}

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically write ``model.onnx``, ``manifest.json`` (+ ``parity_report.json``)."""
        self.manifest = write_bundle(path, self.onnx_bytes, self.manifest, self.parity_report)
        return Path(path)


def load_bundle(
    path: str | os.PathLike[str], *, providers: Sequence[str] = ("CPUExecutionProvider",)
) -> PortableModel:
    """Load a bundle, verifying schema version and every artifact's size and SHA-256."""
    onnx_bytes, manifest, parity = read_bundle(path)
    return PortableModel(onnx_bytes, manifest, parity, providers=providers)


# --------------------------------------------------------------------------- input coercion


def _columns(X: Any, schema: tuple[ColumnSchema, ...]) -> dict[str, Any]:
    """Split ``X`` into ``{column name: 1-D values}`` for every schema column.

    Accepts a 2-D array (columns by position), a mapping of arrays, or any DataFrame-like
    object with ``.columns`` and ``df[name]`` (polars, pandas). Extra columns in a mapping
    or DataFrame are ignored.
    """
    names = [c.name for c in schema]
    if isinstance(X, Mapping) or hasattr(X, "columns"):
        available = set(X.keys() if isinstance(X, Mapping) else X.columns)
        missing = [n for n in names if n not in available]
        if missing:
            raise InputValidationError(f"missing input column(s): {missing}")
        return {n: _to_numpy(X[n]) for n in names}
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise InputValidationError(
            f"expected a 2-D array with {len(names)} columns {names}, got shape {arr.shape}"
        )
    return {n: arr[:, i] for i, n in enumerate(names)}


def _to_numpy(values: Any) -> np.ndarray[Any, Any]:
    if hasattr(values, "to_numpy"):
        return np.asarray(values.to_numpy())
    return np.asarray(values)


def _coerce(values: Any, col: ColumnSchema) -> np.ndarray[Any, Any]:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise InputValidationError(f"column {col.name!r} must be 1-D, got shape {arr.shape}")
    if col.temporal is not None:
        return _coerce_temporal(arr, col)
    if col.dtype is DType.STRING:
        return _coerce_strings(arr, col)
    if arr.dtype == object:
        return _coerce_objects(arr, col)
    if arr.dtype.kind not in "biuf":
        raise InputValidationError(f"column {col.name!r} must be numeric, got {arr.dtype}")
    if col.dtype in _FLOATS:
        return _coerce_floats(arr, col)
    if col.dtype is DType.BOOL:
        if not np.isin(arr, (0, 1)).all():
            raise InputValidationError(f"column {col.name!r} (bool) contains values other than 0/1")
        return arr.astype(np.bool_)
    if arr.dtype.kind == "b":
        raise InputValidationError(f"column {col.name!r} ({col.dtype}) got bool values")
    if arr.dtype.kind == "f" and not _integral(arr):
        raise InputValidationError(
            f"column {col.name!r} ({col.dtype}) contains nulls, NaN or non-integer values"
        )
    if arr.size:  # integral floats convert to int exactly, so the bounds check is exact
        _check_int_range(int(arr.min()), int(arr.max()), col)
    return arr.astype(_NP_DTYPES[col.dtype])


def _coerce_floats(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    target = _NP_DTYPES[col.dtype]
    if arr.dtype.kind == "f" and arr.dtype.itemsize > target.itemsize:  # e.g. longdouble
        limit = np.finfo(target).max
        if (np.isfinite(arr) & (np.abs(arr) > limit)).any():
            raise InputValidationError(
                f"column {col.name!r} ({col.dtype}) has finite values beyond +/-{limit:.6e}"
            )
    out = arr.astype(target)
    if not col.nullable and np.isnan(out).any():
        raise InputValidationError(f"column {col.name!r} is not nullable but contains NaN")
    return out


def _coerce_objects(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    """An object column of Python/NumPy scalars, e.g. a nullable column read as objects.

    Checked value by value, so strings are never parsed as numbers and integers are never
    routed through float64 (which would round values beyond 2**53).
    """
    values = list(arr)
    for v in values:
        if not (_is_null(v) or isinstance(v, _NUMBER_TYPES)):
            raise InputValidationError(
                f"column {col.name!r} must be numeric, got {type(v).__name__} value {v!r}"
            )
    if col.dtype in _FLOATS:
        limit = np.finfo(np.float64).max
        for v in values:  # e.g. np.longdouble: float(v) would warn and become inf
            if isinstance(v, np.floating) and np.isfinite(v) and abs(v) > limit:
                raise InputValidationError(f"column {col.name!r} has a value beyond float64")
        try:
            floats = [math.nan if _is_null(v) else float(v) for v in values]
        except OverflowError as exc:
            raise InputValidationError(f"column {col.name!r} has a value beyond float64") from exc
        return _coerce_floats(np.array(floats, dtype=np.float64), col)
    if any(_is_null(v) for v in values):
        raise InputValidationError(f"column {col.name!r} ({col.dtype}) contains nulls")
    if col.dtype is DType.BOOL:
        if not all(v in (0, 1) for v in values):
            raise InputValidationError(f"column {col.name!r} (bool) contains values other than 0/1")
        return np.array([bool(v) for v in values], dtype=np.bool_)
    if any(isinstance(v, bool | np.bool_) for v in values):
        raise InputValidationError(f"column {col.name!r} ({col.dtype}) got bool values")
    if not all(isinstance(v, int | np.integer) or float(v).is_integer() for v in values):
        raise InputValidationError(f"column {col.name!r} ({col.dtype}) has non-integer values")
    ints = [int(v) for v in values]
    if ints:
        _check_int_range(min(ints), max(ints), col)
    return np.array(ints, dtype=_NP_DTYPES[col.dtype])


def _check_int_range(lo: int, hi: int, col: ColumnSchema) -> None:
    info = np.iinfo(_NP_DTYPES[col.dtype])
    if lo < info.min or hi > info.max:
        raise InputValidationError(
            f"column {col.name!r} ({col.dtype}) has values outside [{info.min}, {info.max}]"
        )


def _integral(arr: np.ndarray[Any, Any]) -> bool:
    """Float values that are all finite whole numbers (e.g. an int column read as float)."""
    return bool(np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)))


def _is_null(v: object) -> bool:
    """None, NaN, ``pandas.NA`` or ``NaT`` (duck-typed: serving never imports pandas)."""
    if v is None or type(v).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(v, np.datetime64):
        return bool(np.isnat(v))
    return isinstance(v, float | np.floating) and math.isnan(v)


_NAT = np.iinfo(np.int64).min


def _coerce_temporal(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    """Datetimes as int64 epochs in the column's unit (days for a date); nulls -> NaT.

    Accepts datetime64 arrays (what pandas and polars ``to_numpy`` give) and object
    arrays of ``datetime``/``date``/pandas ``Timestamp`` values (timezone-aware values are
    converted to UTC) or nulls. Integers and strings are rejected: their unit is ambiguous.
    """
    assert col.temporal is not None
    unit, _ = parse_temporal(col.temporal)
    np_unit = "D" if unit == "d" else unit
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if arr.dtype.kind == "M":
        return _to_epoch(arr, np_unit, col)
    if arr.dtype != object:
        raise InputValidationError(
            f"column {col.name!r} ({col.temporal}) needs datetime values, got {arr.dtype}"
        )
    items: list[Any] = []
    for v in arr:
        if _is_null(v) or type(v).__name__ == "NaTType":
            items.append(np.datetime64("NaT", "ns"))
            continue
        if hasattr(v, "to_datetime64"):  # pandas Timestamp (keeps nanoseconds)
            if getattr(v, "tzinfo", None) is not None:
                v = v.tz_convert("UTC").tz_localize(None)
            items.append(v.to_datetime64())
        elif hasattr(v, "isoformat") and hasattr(v, "year"):  # datetime / date
            if getattr(v, "tzinfo", None) is not None:
                v = v.astimezone(_dt.UTC).replace(tzinfo=None)
            items.append(np.datetime64(v))
        else:
            raise InputValidationError(
                f"column {col.name!r} ({col.temporal}) needs datetime values, got "
                f"{type(v).__name__} value {v!r}"
            )
    values = np.array(items, dtype=f"datetime64[{'ns' if np_unit == 'D' else np_unit}]")
    return _to_epoch(values, np_unit, col)


def _to_epoch(arr: np.ndarray[Any, Any], np_unit: str, col: ColumnSchema) -> np.ndarray[Any, Any]:
    nat = np.isnat(arr)
    if nat.any() and not col.nullable:
        raise InputValidationError(f"column {col.name!r} is not nullable but contains NaT")
    if np_unit == "D":  # floor to whole days, as a Date column holds
        out = arr.astype("datetime64[D]").astype(np.int64)
    else:
        with np.errstate(over="raise"):
            try:
                out = arr.astype(f"datetime64[{np_unit}]").astype(np.int64)
            except FloatingPointError as exc:
                raise InputValidationError(
                    f"column {col.name!r} has datetimes out of range"
                ) from exc
    out[nat] = _NAT
    return out


def _coerce_strings(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    if arr.size == 0:  # an empty list arrives as float64; nothing to check
        return np.empty(0, dtype=object)
    if arr.dtype.kind not in "UTO":  # T: NumPy 2 StringDType
        raise InputValidationError(f"column {col.name!r} must be strings, got {arr.dtype}")
    out = arr.astype(object)
    nulls = np.array([_is_null(v) for v in out], dtype=bool)
    if nulls.any():
        if not col.nullable:
            raise InputValidationError(f"column {col.name!r} (string) contains nulls")
        out[nulls] = STRING_NULL
    if not all(isinstance(v, str) for v in out):
        raise InputValidationError(f"column {col.name!r} must contain only str values")
    if any(v == STRING_NULL for v in out[~nulls]):  # Python ==: exact, NUL-safe
        raise InputValidationError(
            f"column {col.name!r} contains skiln's reserved null token {STRING_NULL!r}"
        )
    return out
