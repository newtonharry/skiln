"""Tabular values flowing between compiled steps: a ``Frame`` of homogeneous ``Block``s.

A block is one 2-D IR value ``[N, k]`` of a single dtype plus a name and a
"discrete" flag per column. Discrete columns (one-hot, ordinal codes, missing flags) must
match scikit-learn exactly in parity checks; continuous ones within ``atol``/``rtol``.
Concatenating frames is free (blocks are just listed); a matrix is only materialised
when a step needs one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.graph import IRGraph, Value
from skiln.ir.types import DType, Provenance


class Unsupported(Exception):
    """A step (or one of its parameters) cannot be compiled faithfully."""

    def __init__(
        self,
        message: str,
        fix_hint: str | None = None,
        code: DiagnosticCode = DiagnosticCode.UNSUPPORTED_ESTIMATOR,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.fix_hint = fix_hint
        self.code = code
        self.provenance: Provenance | None = None
        """The innermost step that raised it (set by ``compile_step``)."""

    def diagnostic(self) -> Diagnostic:
        return Diagnostic(self.code, Severity.ERROR, self.message, self.provenance, self.fix_hint)


class AlreadyReported(Unsupported):
    """A container already recorded its children's diagnostics; stop without adding one."""

    def __init__(self) -> None:
        super().__init__("(reported by a nested step)")


@dataclass(frozen=True)
class Fold:
    """A Polars string normalisation that is never materialised.

    ``str.strip_chars()`` / ``str.to_lowercase()`` / ``str.to_uppercase()`` have no ONNX
    op. When their result only feeds a bounded vocabulary (an encoder's categories,
    ``replace_strict``, ``is_in``, ``==``, a static join), each vocabulary entry ``v`` is
    matched against the raw string with one ``RegexFullMatch`` (``polars_reader.fold_pattern``).
    """

    strip: bool = False
    strip_chars: str | None = None
    """Characters stripped from both ends (``None``: Unicode whitespace)."""
    case: Literal["lower", "upper"] | None = None


@dataclass(frozen=True)
class ColMeta:
    """What a block column is beyond its IR dtype (all optional)."""

    polars_dtype: Any = None
    """The Polars dtype the column has where a Polars step sees it."""
    temporal: str | None = None
    """``"ns"``/``"us"``/``"ms"`` (a Datetime) or ``"d"`` (a Date): an int64 epoch column
    whose nulls are ``INT64_MIN``."""
    tz: str | None = None
    valid: Value | None = None
    """``[N]`` bool validity from a Polars step (null and NaN are distinct there; the
    block value holds NaN for null, as scikit-learn sees it)."""
    fold: Fold | None = None
    """The block value is the raw string; the column is its ``fold`` (see ``Fold``)."""
    ingress: Any = None
    """``backend.boundary.Ingress``: the boundary ops computing this column from one raw
    input column, when it is such a pure function (``onnx-boundary`` can lift it)."""


@dataclass(frozen=True)
class Block:
    value: Value
    names: tuple[str, ...]
    discrete: tuple[bool, ...]
    meta: tuple[ColMeta | None, ...] = ()
    """Per column (empty: no metadata for any column)."""

    def __post_init__(self) -> None:
        width = self.value.shape[1]
        if self.value.rank != 2 or width != len(self.names) or width != len(self.discrete):
            raise ValueError(f"block value {self.value} does not match {len(self.names)} names")
        if self.meta and len(self.meta) != width:
            raise ValueError("block meta must have one entry per column")

    @property
    def dtype(self) -> DType:
        return self.value.dtype

    def meta_of(self, j: int) -> ColMeta | None:
        return self.meta[j] if self.meta else None


@dataclass(frozen=True)
class Frame:
    blocks: tuple[Block, ...]
    sparse: bool = False
    """scikit-learn hands these values on as a SciPy sparse matrix (the graph is always
    dense). Most models read absent entries as 0.0; XGBoost reads them as missing."""

    @property
    def width(self) -> int:
        return sum(len(b.names) for b in self.blocks)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n for b in self.blocks for n in b.names)

    @property
    def discrete(self) -> tuple[bool, ...]:
        return tuple(d for b in self.blocks for d in b.discrete)

    @property
    def dtypes(self) -> tuple[DType, ...]:
        return tuple(b.dtype for b in self.blocks for _ in b.names)

    @property
    def metas(self) -> tuple[ColMeta | None, ...]:
        return tuple(b.meta_of(j) for b in self.blocks for j in range(len(b.names)))

    @staticmethod
    def concat(frames: Sequence[Frame]) -> Frame:
        """Side by side; sparse if any part is (scikit-learn's ``hstack``)."""
        return Frame(tuple(b for f in frames for b in f.blocks), any(f.sparse for f in frames))


@dataclass
class Context:
    """Compilation state shared by every step."""

    graph: IRGraph
    ftype: DType
    diagnostics: list[Diagnostic] = field(default_factory=list)
    path: tuple[str, ...] = ()
    target: str = "onnx-strict"
    polars_input: bool = False
    """The data reaching the current step is a Polars DataFrame (scikit-learn passes it
    through unchanged), so a custom step may be read as a Polars transformation."""
    polars_steps: int = 0
    """Polars transformations compiled so far."""
    boundary: Any = None
    """``backend.boundary.BoundaryBuilder`` with ``target="onnx-boundary"``, else None."""
    categories: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Raw string input columns whose values must be one of these labels (the source model
    raises on others); the compiler writes them into the input schema."""

    def require_categories(self, source: str, labels: tuple[str, ...]) -> None:
        if self.categories.setdefault(source, labels) != labels:
            raise Unsupported(
                f"input column {source!r} feeds two steps with different fitted categories",
                "fit both steps on the same categories",
            )

    def warn(
        self, message: str, code: DiagnosticCode = DiagnosticCode.UNSUPPORTED_ESTIMATOR
    ) -> None:
        self.diagnostics.append(Diagnostic(code, Severity.WARNING, message, self.graph.provenance))

    # ------------------------------------------------------------------ frame helpers

    def block(self, value: Value, names: Sequence[str], discrete: bool | Sequence[bool]) -> Frame:
        flags = (discrete,) * len(names) if isinstance(discrete, bool) else tuple(discrete)
        return Frame((Block(value, tuple(names), flags),))

    def select(self, frame: Frame, indices: Sequence[int]) -> Frame:
        """Columns ``indices`` of ``frame`` (in that order), as few Slice/Gather ops as possible."""
        g = self.graph
        where: list[tuple[int, int]] = []  # (block index, column within block)
        for b, block in enumerate(frame.blocks):
            where += [(b, j) for j in range(len(block.names))]
        picked = [where[i] for i in indices]
        out: list[Block] = []
        start = 0
        while start < len(picked):  # group runs taken from the same block
            b = picked[start][0]
            stop = start
            while stop < len(picked) and picked[stop][0] == b:
                stop += 1
            cols = [j for _, j in picked[start:stop]]
            block = frame.blocks[b]
            if cols == list(range(len(block.names))):
                value = block.value
            elif cols == list(range(cols[0], cols[0] + len(cols))):
                value = g.op("Slice", block.value, starts=[cols[0]], ends=[cols[-1] + 1], axes=[1])
            else:
                value = g.op("Gather", block.value, g.const(cols, DType.INT64), axis=1)
            out.append(
                Block(
                    value,
                    tuple(block.names[j] for j in cols),
                    tuple(block.discrete[j] for j in cols),
                    tuple(block.meta[j] for j in cols) if block.meta else (),
                )
            )
            start = stop
        return Frame(tuple(out), frame.sparse)

    def columns(self, frame: Frame) -> list[tuple[Value, DType]]:
        """Each column of ``frame`` as an ``[N, 1]`` value."""
        return [(self.select(frame, [i]).blocks[0].value, d) for i, d in enumerate(frame.dtypes)]

    def matrix(self, frame: Frame, dtype: DType | None = None) -> Value:
        """``frame`` as one ``[N, k]`` value of ``dtype`` (default: the compute float)."""
        dtype = dtype or self.ftype
        g = self.graph
        parts: list[Value] = []
        for block in frame.blocks:
            block = self.unfold(block)
            check_plain(block)
            if block.dtype is DType.STRING and dtype is not DType.STRING:
                raise Unsupported(
                    f"string column(s) {list(block.names)} reach a numeric step",
                    "encode string columns (OneHotEncoder/OrdinalEncoder) before numeric steps",
                    DiagnosticCode.SCHEMA_ERROR,
                )
            value = block.value
            parts.append(value if value.dtype is dtype else g.op("Cast", value, to=dtype.value))
        if not parts:
            raise Unsupported("step receives no columns")
        return parts[0] if len(parts) == 1 else g.op("Concat", *parts, axis=1)

    def unfold(self, block: Block) -> Block:
        """With a boundary, materialise unmaterialised string folds (``ColMeta.fold``) of
        raw input columns as boundary outputs; other blocks are returned unchanged."""
        metas = [block.meta_of(j) for j in range(len(block.names))]
        if self.boundary is None or not any(m and m.fold and m.ingress for m in metas):
            return block
        g = self.graph
        columns: list[Value] = []
        new_metas: list[ColMeta | None] = []
        for j, meta in enumerate(metas):
            if meta is not None and meta.fold is not None and meta.ingress is not None:
                value, _ = self.boundary.lift(meta.ingress, g.provenance)
                columns.append(g.op("Unsqueeze", value, axes=[1]))
                meta = replace(meta, fold=None)
            else:
                columns.append(g.op("Slice", block.value, starts=[j], ends=[j + 1], axes=[1]))
            new_metas.append(meta)
        value = columns[0] if len(columns) == 1 else g.op("Concat", *columns, axis=1)
        return Block(value, block.names, block.discrete, tuple(new_metas))


def check_plain(block: Block) -> None:
    """Datetime columns and unmaterialised string folds cannot feed an ordinary step."""
    metas = [block.meta_of(j) for j in range(len(block.names))]
    temporal = [n for n, m in zip(block.names, metas, strict=True) if m and m.temporal]
    if temporal:
        raise Unsupported(
            f"datetime column(s) {temporal} reach a step that needs numbers",
            "extract numeric features first (Polars .dt.hour(), .dt.epoch(), ... or "
            "skrub's DatetimeEncoder)",
            DiagnosticCode.SCHEMA_ERROR,
        )
    folded = [n for n, m in zip(block.names, metas, strict=True) if m and m.fold]
    if folded:
        raise Unsupported(
            f"string column(s) {folded} were normalised in Polars (str.strip_chars / "
            "str.to_lowercase / str.to_uppercase) and reach a step that needs the normalised "
            "string itself; ONNX has no op for that. Only bounded vocabularies can be "
            "compiled: OneHotEncoder / OrdinalEncoder categories, replace_strict, is_in, ==, "
            "or a static join on the column",
            "encode the column right after normalising it, normalise it before calling the "
            "model, or target='onnx-boundary' (runs the normalisation of a raw input column "
            "at the graph boundary)",
            DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        )


# ----------------------------------------------------------------------------- heads


@dataclass(frozen=True)
class Regression:
    value: Value
    """``[N, T]`` predictions in the compute float."""
    squeeze: bool
    """scikit-learn returns 1-D predictions (``T == 1``)."""


@dataclass(frozen=True)
class Classification:
    label: Value
    """``[N]`` labels: int64 or string, values from ``classes``."""
    proba: Value
    """``[N, K]`` class probabilities, columns ordered as ``classes``."""
    classes: tuple[int | str, ...]
    hard_proba: bool = False
    """``proba`` is a one-hot of ``label``: the estimator has no ``predict_proba``."""


Head = Regression | Classification


def class_labels(classes: object) -> tuple[tuple[int | str, ...], DType]:
    """scikit-learn ``classes_`` as manifest classes (all int or all str) and label dtype."""
    arr = np.asarray(classes)
    if arr.dtype.kind in "iub":
        return tuple(int(c) for c in arr), DType.INT64
    if arr.dtype.kind == "f" and np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)):
        return tuple(int(c) for c in arr), DType.INT64
    if arr.dtype.kind in "UT" or (arr.dtype.kind == "O" and all(isinstance(c, str) for c in arr)):
        return tuple(str(c) for c in arr), DType.STRING
    raise Unsupported(
        f"classes_ {arr.tolist()!r} are neither all integers nor all strings",
        "encode the target as integers or strings before fitting",
    )


def label_head(ctx: Context, index: Value, proba: Value, classes: object, **kw: bool) -> Head:
    """Map ``[N]`` int64 class indices to ``classes`` labels (``Gather``; ties already resolved)."""
    labels, dtype = class_labels(classes)
    g = ctx.graph
    if dtype is DType.INT64 and labels == tuple(range(len(labels))):
        label = index
    else:
        table = np.array(labels, dtype=object if dtype is DType.STRING else np.int64)
        label = g.op("Gather", g.const(table), index, axis=0)
    return Classification(label, proba, labels, **kw)
