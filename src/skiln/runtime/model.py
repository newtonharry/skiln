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

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from skiln.ir.types import ColumnSchema, DType
from skiln.runtime.bundle import read_bundle, write_bundle
from skiln.runtime.manifest import BundleManifest

PREDICTION = "prediction"
LABEL = "label"
PROBABILITIES = "probabilities"
TRANSFORMED = "transformed"

_NP_DTYPES: dict[DType, np.dtype[Any]] = {
    DType.FLOAT64: np.dtype(np.float64),
    DType.FLOAT32: np.dtype(np.float32),
    DType.INT64: np.dtype(np.int64),
    DType.INT32: np.dtype(np.int32),
    DType.BOOL: np.dtype(np.bool_),
    DType.STRING: np.dtype(object),
}
_FLOATS = (DType.FLOAT64, DType.FLOAT32)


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
                raise InputValidationError(
                    f"graph inputs {got} do not match the manifest {schema.kind} input schema "
                    f"{list(schema.names)}"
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
        if schema.kind == "dataframe":
            return {c.name: _coerce(columns[c.name], c) for c in schema.columns}
        coerced = [_coerce(columns[c.name], c) for c in schema.columns]
        (input_name,) = (i.name for i in self.session.get_inputs())
        return {input_name: np.stack(coerced, axis=1)}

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
    object with ``.columns`` and ``df[name]`` (polars, pandas, pyarrow). Extra columns in a
    mapping or DataFrame are ignored.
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
    if col.dtype is DType.STRING:
        return _coerce_strings(arr, col)
    if arr.dtype == object:  # e.g. a nullable column read as Python objects; None -> NaN
        try:
            arr = np.array([np.nan if v is None else v for v in arr], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"column {col.name!r} is not numeric: {exc}") from exc
    if arr.dtype.kind not in "biuf":
        raise InputValidationError(f"column {col.name!r} must be numeric, got {arr.dtype}")
    target = _NP_DTYPES[col.dtype]
    if col.dtype in _FLOATS:
        out = arr.astype(target)
        if not col.nullable and np.isnan(out).any():
            raise InputValidationError(f"column {col.name!r} is not nullable but contains NaN")
        return out
    if arr.dtype.kind == "f" and not _integral(arr):
        raise InputValidationError(
            f"column {col.name!r} ({col.dtype}) contains nulls, NaN or non-integer values"
        )
    if col.dtype is DType.BOOL and not np.isin(arr, (0, 1)).all():
        raise InputValidationError(f"column {col.name!r} (bool) contains values other than 0/1")
    return arr.astype(target)


def _integral(arr: np.ndarray[Any, Any]) -> bool:
    """Float values that are all finite whole numbers (e.g. an int column read as float)."""
    return bool(np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)))


def _coerce_strings(arr: np.ndarray[Any, Any], col: ColumnSchema) -> np.ndarray[Any, Any]:
    if arr.dtype.kind not in "USO":
        raise InputValidationError(f"column {col.name!r} must be strings, got {arr.dtype}")
    out = arr.astype(object)
    if any(v is None for v in out):
        # shortcut: string nulls are rejected; define a null token in the compiler (Milestone 1).
        raise InputValidationError(f"column {col.name!r} (string) contains nulls")
    if not all(isinstance(v, str) for v in out):
        raise InputValidationError(f"column {col.name!r} must contain only str values")
    return out
