"""``PortableModel``: a compiled graph plus its manifest, served with ONNX Runtime.

HARD INVARIANT: this module imports only numpy, onnxruntime, the standard library and
other ``skiln.runtime`` / ``skiln.ir.types`` modules. DataFrames are handled by duck
typing so serving never imports polars or pandas.

Graph I/O conventions (fixed by manifest schema 1.0):

- inputs follow ``InputSchema`` (one 1-D input per column, or a single 2-D ``ndarray``),
  plus one input per ``boundary.json`` output (onnx-boundary bundles);
- outputs are named by task: ``prediction`` (regression), ``label`` + ``probabilities``
  (classification), ``transformed`` (transform).

A split-auto bundle's ``prefix.pkl`` (its SHA-256 verified first) is the only thing that
loads more: unpickling it imports whatever its fitted steps need (scikit-learn, pandas,
...). No other bundle is ever unpickled (NumPy imports the ``pickle`` module itself).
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
    """A verified ONNX graph and its manifest. Build with ``skiln.export``/``skiln.load``.

    ``boundary_json`` (onnx-boundary) computes extra graph inputs from raw columns before
    inference; ``prefix`` (split-auto, pickled bytes) is the fitted pipeline prefix run on
    the raw input first, its output being what the graph's ``InputSchema`` describes.
    """

    def __init__(
        self,
        onnx_bytes: bytes,
        manifest: BundleManifest,
        parity_report: dict[str, Any] | None = None,
        *,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        boundary_json: str | None = None,
        prefix: bytes | None = None,
    ) -> None:
        self.onnx_bytes = onnx_bytes
        self.manifest = manifest
        self.parity_report = parity_report
        self.providers = tuple(providers)
        if boundary_json is not None and manifest.target != "onnx-boundary":
            raise BundleIntegrityError(
                f"only an onnx-boundary bundle has a boundary spec, not target={manifest.target!r}"
            )
        if prefix is not None and manifest.target != "split-auto":
            raise BundleIntegrityError(
                f"only a split-auto bundle has a pickled prefix, not target={manifest.target!r}"
            )
        self.boundary_json = boundary_json
        self.boundary: Any = None if boundary_json is None else _boundary(boundary_json, manifest)
        self.prefix_bytes = prefix
        self.prefix: Any = None if prefix is None else _unpickle(prefix)
        self._session: Any = None

    def __repr__(self) -> str:
        m = self.manifest
        extra = ""
        if self.boundary is not None:
            extra += f", boundary_outputs={len(self.boundary.outputs)}"
        if self.prefix is not None:
            extra += f", prefix_steps={len(_steps(self.prefix))}"
        return (
            f"PortableModel(task={m.task!r}, target={m.target!r}, precision={m.precision!r}, "
            f"inputs={len(m.input_schema.columns)}, onnx_bytes={len(self.onnx_bytes)}{extra})"
        )

    # ------------------------------------------------------------------ inference

    @property
    def session(self) -> Any:
        """The lazily created ``onnxruntime.InferenceSession``."""
        if self._session is None:
            session = ort.InferenceSession(self.onnx_bytes, providers=list(self.providers))
            schema = self.manifest.input_schema
            got = sorted(i.name for i in session.get_inputs())
            extra = self.boundary.output_names if self.boundary is not None else ()
            expected = sorted((*schema.names, *extra))
            mismatch = len(got) != 1 if schema.kind == "ndarray" else got != expected
            if mismatch:
                raise BundleIntegrityError(
                    f"graph inputs {got} do not match the manifest {schema.kind} input schema "
                    f"{list(schema.names)}"
                    + (f" plus boundary outputs {list(extra)}" if extra else "")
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

    def run_outputs(self, X: Any) -> dict[str, np.ndarray[Any, Any]]:
        """Every graph output for ``X`` (``prediction``; ``label`` + ``probabilities``;
        ``transformed``), as ONNX Runtime returns them."""
        if self.prefix is not None:
            X = run_prefix(self.prefix, X)
        names = list(TASK_OUTPUTS[self.manifest.task])
        results = self.session.run(names, self._feeds(X))
        return {name: np.asarray(r) for name, r in zip(names, results, strict=True)}

    def graph_inputs(self, X: Any) -> dict[str, np.ndarray[Any, Any]]:
        """``X`` (after the split-auto prefix) as the coerced input-schema columns, before any
        boundary step: what an external runner receives (``skiln verify --runner``)."""
        if self.prefix is not None:
            X = run_prefix(self.prefix, X)
        schema = self.manifest.input_schema
        columns = _columns(X, schema.columns)
        return {c.name: _coerce(columns[c.name], c) for c in schema.columns}

    def _run(self, X: Any, output: str) -> np.ndarray[Any, Any]:
        if self.prefix is not None:
            X = run_prefix(self.prefix, X)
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
        if self.boundary is not None:
            from skiln.runtime.boundary import BoundaryInputError

            try:
                return {**coerced, **self.boundary.run(coerced)}
            except BoundaryInputError as exc:
                raise InputValidationError(str(exc)) from exc
        if schema.kind == "dataframe":
            return coerced
        (input_name,) = (i.name for i in self.session.get_inputs())
        return {input_name: np.stack(list(coerced.values()), axis=1)}

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically write ``model.onnx``, ``manifest.json`` (+ ``parity_report.json``,
        ``boundary.json``, ``prefix.pkl``)."""
        self.manifest = write_bundle(
            path,
            self.onnx_bytes,
            self.manifest,
            self.parity_report,
            boundary_json=self.boundary_json,
            prefix=self.prefix_bytes,
        )
        return Path(path)


def load_bundle(
    path: str | os.PathLike[str], *, providers: Sequence[str] = ("CPUExecutionProvider",)
) -> PortableModel:
    """Load a bundle, verifying schema version and every artifact's size and SHA-256.

    ``prefix.pkl`` is unpickled only after its SHA-256 matched the manifest.
    """
    files = read_bundle(path)
    return PortableModel(
        files.onnx_bytes,
        files.manifest,
        files.parity_report,
        providers=providers,
        boundary_json=files.boundary_json,
        prefix=files.prefix,
    )


def _boundary(text: str, manifest: BundleManifest) -> Any:
    """Parse ``boundary.json`` and check its raw inputs against the input schema."""
    from skiln.runtime.boundary import Boundary, BoundaryError

    try:
        boundary = Boundary.from_json(text)
    except BoundaryError as exc:
        raise BundleIntegrityError(f"invalid boundary.json: {exc}") from exc
    clash = sorted(set(boundary.output_names) & set(manifest.input_schema.names))
    if clash:
        raise BundleIntegrityError(
            f"boundary.json outputs {clash} collide with manifest input columns of the same name"
        )
    columns = {c.name: c for c in manifest.input_schema.columns}
    for name, vtype in boundary.inputs.items():
        col = columns.get(name)
        if vtype.kind == "string":
            expected = col is not None and col.dtype is DType.STRING
        elif vtype.kind == "date":
            expected = col is not None and col.temporal == "date"
        elif vtype.kind == "datetime" and col is not None and col.temporal is not None:
            unit, tz = parse_temporal(col.temporal)
            expected = (unit, tz) == (vtype.unit, vtype.time_zone)
        else:
            expected = False
        if not expected or manifest.input_schema.kind != "dataframe":
            raise BundleIntegrityError(
                f"boundary.json reads input {name!r} as {vtype.to_dict()}, which the manifest "
                "input schema does not declare"
            )
    return boundary


def _unpickle(data: bytes) -> Any:
    import pickle

    try:
        return pickle.loads(data)
    except Exception as exc:  # a missing module or a changed library version
        raise BundleIntegrityError(
            f"prefix.pkl cannot be unpickled ({type(exc).__name__}: {exc}); install the "
            "libraries (and versions) the pipeline prefix was fitted with"
        ) from exc


def _steps(prefix: Any) -> list[Any]:
    steps = getattr(prefix, "steps", None)
    if steps is None:
        raise BundleIntegrityError("prefix.pkl must hold a fitted Pipeline prefix")
    return [s for _, s in steps if not (s is None or (isinstance(s, str) and s == "passthrough"))]


def run_prefix(prefix: Any, X: Any) -> Any:
    """``X`` through each step of a fitted pipeline prefix (``transform`` step by step, so a
    stateless custom last step works), as a dense table."""
    for step in _steps(prefix):
        X = step.transform(X)
    if hasattr(X, "toarray"):  # a SciPy sparse matrix (duck-typed: serving never imports it)
        X = X.toarray()
    return X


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
_INT64_MAX = int(np.iinfo(np.int64).max)
_TICK_NS = {
    "W": 7 * 86_400 * 10**9,
    "D": 86_400 * 10**9,
    "h": 3_600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "ns": 1,
}
"""Nanoseconds per ``datetime64`` tick unit (months and years have no fixed length)."""
_EPOCH = _dt.datetime(1970, 1, 1)
_EPOCH_UTC = _dt.datetime(1970, 1, 1, tzinfo=_dt.UTC)


def _coerce_temporal(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    """Datetimes as int64 epochs in the column's unit (days for a date); nulls -> NaT.

    Accepts datetime64 arrays (what pandas and polars ``to_numpy`` give) and object
    arrays of ``datetime``/``date``/``datetime64``/pandas ``Timestamp`` values
    (timezone-aware values are converted to UTC) or nulls. Integers and strings are
    rejected: their unit is ambiguous. Units are converted with exact integer arithmetic
    (flooring to the column's unit, e.g. a datetime to its day); values the column's
    int64 epoch cannot hold raise ``InputValidationError``.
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
    out = np.empty(arr.shape, dtype=np.int64)
    for i, v in enumerate(arr):
        if _is_null(v):
            if not col.nullable:
                raise InputValidationError(f"column {col.name!r} is not nullable but contains NaT")
            out[i] = _NAT
            continue
        ticks, tick_unit = _ticks(v, col)
        epoch = ticks * _TICK_NS[tick_unit] // _TICK_NS[np_unit]  # Python ints: exact floor
        if not -_INT64_MAX <= epoch <= _INT64_MAX:
            raise _out_of_range(col)
        out[i] = epoch
    return out


def _ticks(v: Any, col: ColumnSchema) -> tuple[int, str]:
    """``(ticks, unit)`` since 1970-01-01 UTC of one non-null datetime-like value."""
    if hasattr(v, "to_datetime64"):  # pandas Timestamp (keeps nanoseconds)
        if getattr(v, "tzinfo", None) is not None:
            v = v.tz_convert("UTC").tz_localize(None)
        v = v.to_datetime64()
    if isinstance(v, np.datetime64):
        unit, count = np.datetime_data(v.dtype)
        if unit not in _TICK_NS:  # months / years: whole days
            unit, count, v = "D", 1, v.astype("datetime64[D]")
        return int(v.astype(np.int64)) * count, unit
    if isinstance(v, _dt.datetime):  # aware - aware is exact (astimezone overflows at 1/9999)
        epoch = _EPOCH_UTC if v.tzinfo is not None else _EPOCH
        return (v - epoch) // _dt.timedelta(microseconds=1), "us"
    if isinstance(v, _dt.date):
        return (v - _EPOCH.date()).days, "D"
    raise InputValidationError(
        f"column {col.name!r} ({col.temporal}) needs datetime values, got "
        f"{type(v).__name__} value {v!r}"
    )


def _to_epoch(arr: np.ndarray[Any, Any], np_unit: str, col: ColumnSchema) -> np.ndarray[Any, Any]:
    nat = np.isnat(arr)
    if nat.any() and not col.nullable:
        raise InputValidationError(f"column {col.name!r} is not nullable but contains NaT")
    unit, count = np.datetime_data(arr.dtype)
    if unit not in _TICK_NS:  # months / years: whole days (cannot overflow)
        unit, count, arr = "D", 1, arr.astype("datetime64[D]")
    ticks = np.where(nat, 0, arr.astype(np.int64))
    src, dst = _TICK_NS[unit] * count, _TICK_NS[np_unit]
    if src % dst == 0:  # to a finer (or the same) unit
        ratio = src // dst
        if (np.abs(ticks) > _INT64_MAX // ratio).any():
            raise _out_of_range(col)
        out = ticks * ratio
    elif dst % src == 0:  # to a coarser unit: floor (a datetime -> its day)
        out = np.floor_divide(ticks, dst // src)
    else:  # e.g. datetime64[7s] -> ms: exact Python integers
        exact = [int(v) * src // dst for v in ticks]
        if any(abs(v) > _INT64_MAX for v in exact):
            raise _out_of_range(col)
        out = np.array(exact, dtype=np.int64)
    out[nat] = _NAT
    return out


def _out_of_range(col: ColumnSchema) -> InputValidationError:
    return InputValidationError(
        f"column {col.name!r} has datetimes out of range for {col.temporal} (an int64 epoch)"
    )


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
    if col.categories is not None:
        known = set(col.categories)
        unseen = sorted({v for v in out[~nulls] if v not in known})
        if unseen:
            raise InputValidationError(
                f"column {col.name!r} has value(s) {unseen[:5]!r} outside the categories the "
                "model was fitted on (the source model raises on them too)"
            )
    return out
