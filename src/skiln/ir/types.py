"""Core value types shared by the compiler and the serving runtime.

Pure standard library: the serving runtime imports this module, so it must never import
numpy, onnx, scikit-learn or polars.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

TargetTier = Literal["onnx-strict", "onnx-boundary", "split-auto"]
Precision = Literal["float64", "float32"]
TARGET_TIERS: tuple[TargetTier, ...] = ("onnx-strict", "onnx-boundary", "split-auto")
PRECISIONS: tuple[Precision, ...] = ("float64", "float32")

STRING_NULL = "\x1fskiln:null\x1f"
"""What a null in a nullable string column becomes at the graph boundary.

ONNX string tensors have no null, so the serving runtime replaces None/NaN/NA in a
nullable string column with this token, and compiled graphs test for it wherever
scikit-learn tests for a missing category. Real strings equal to it are rejected.
It contains no NUL: NumPy ``<U`` arrays silently strip trailing NULs, which would let a
near-miss string compare equal to the token (or the token escape the check).
"""

Dim = int | str | None
"""One tensor dimension: a fixed size, a symbolic name (e.g. ``"N"``), or unknown."""


class DType(StrEnum):
    FLOAT64 = "float64"
    FLOAT32 = "float32"
    INT64 = "int64"
    INT32 = "int32"
    BOOL = "bool"
    STRING = "string"


def _check_shape(shape: tuple[Dim, ...]) -> None:
    for dim in shape:
        if isinstance(dim, bool) or not (dim is None or isinstance(dim, int | str)):
            raise TypeError(f"shape dims must be int, str or None, got {dim!r}")
        if isinstance(dim, int) and dim < 0:
            raise ValueError(f"shape dims must be >= 0, got {dim}")
        if isinstance(dim, str) and not dim:
            raise ValueError("symbolic shape dims must be non-empty strings")


@dataclass(frozen=True)
class TensorType:
    dtype: DType
    shape: tuple[Dim, ...]

    def __post_init__(self) -> None:
        _check_shape(self.shape)


TEMPORAL_UNITS: tuple[str, ...] = ("ns", "us", "ms")


TEMPORAL_PATTERN = r"^(date|datetime\[(ns|us|ms)(, [^\]]+)?\])$"
"""Valid ``temporal`` strings (the manifest JSON schema uses the same pattern)."""


def parse_temporal(temporal: str) -> tuple[str, str | None]:
    """``"datetime[us]"`` -> ``("us", None)``, ``"datetime[ns, UTC]"`` -> ``("ns", "UTC")``,
    ``"date"`` -> ``("d", None)``; raises ``ValueError`` for anything else."""
    m = re.fullmatch(TEMPORAL_PATTERN[1:-1], temporal)
    if m is None:
        raise ValueError(
            f"temporal must be 'date' or 'datetime[<ns|us|ms>[, <tz>]]', got {temporal!r}"
        )
    if m[1] == "date":
        return "d", None
    return m[2], m[3][2:] if m[3] else None


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    dtype: DType
    nullable: bool = True
    temporal: str | None = None
    """A datetime/date input (``"datetime[us]"``, ``"datetime[ns, UTC]"``, ``"date"``).

    The graph input is then int64: the epoch in that unit (days for a date), with null as
    ``INT64_MIN`` (NumPy's ``NaT``). The serving runtime converts datetime64 arrays,
    Python ``datetime``/``date`` objects and pandas/polars datetime columns.
    """
    categories: tuple[str, ...] | None = None
    """A string input whose non-null values must be one of these labels: the model raises
    on any other label at prediction time (XGBoost's native categorical columns), so the
    serving runtime rejects it too instead of predicting."""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("column name must be non-empty")
        if self.temporal is not None:
            parse_temporal(self.temporal)
            if self.dtype is not DType.INT64:
                raise ValueError("a temporal column must have dtype int64")
        if self.categories is not None:
            cats = self.categories
            if self.dtype is not DType.STRING or not cats:
                raise ValueError("categories need a string column and at least one label")
            if not all(isinstance(c, str) for c in cats) or len(set(cats)) != len(cats):
                raise ValueError("categories must be unique strings")
            if STRING_NULL in cats:
                raise ValueError("categories may not contain skiln's reserved null token")


@dataclass(frozen=True)
class InputSchema:
    """What a compiled model accepts.

    ``kind="dataframe"``: one graph input per column, named exactly as the column, shape
    ``[N]``. ``kind="ndarray"``: a single 2-D graph input of shape ``[N, len(columns)]``;
    all columns then share one dtype.
    """

    columns: tuple[ColumnSchema, ...]
    kind: Literal["dataframe", "ndarray"]

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("input schema needs at least one column")
        names = [c.name for c in self.columns]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate input column names: {duplicates}")
        if self.kind not in ("dataframe", "ndarray"):
            raise ValueError(f"kind must be 'dataframe' or 'ndarray', got {self.kind!r}")
        if self.kind == "ndarray" and len({c.dtype for c in self.columns}) > 1:
            raise ValueError("ndarray input schema requires every column to share one dtype")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)


@dataclass(frozen=True)
class OutputSchema:
    """The primary output: ``names`` are its column names, ``dtype``/``shape`` its tensor."""

    names: tuple[str, ...]
    dtype: DType
    shape: tuple[Dim, ...]

    def __post_init__(self) -> None:
        if not self.names:
            raise ValueError("output schema needs at least one name")
        if any(not name for name in self.names):
            raise ValueError(f"output names must be non-empty strings, got {self.names!r}")
        _check_shape(self.shape)


@dataclass(frozen=True)
class Provenance:
    """Where in the source pipeline a graph fragment or diagnostic came from."""

    step_path: tuple[str, ...]
    estimator_type: str
    expr_desc: str | None = None

    def format(self) -> str:
        where = " > ".join(self.step_path) or "<root>"
        text = f"{where} ({self.estimator_type})"
        return f"{text}: {self.expr_desc}" if self.expr_desc else text
