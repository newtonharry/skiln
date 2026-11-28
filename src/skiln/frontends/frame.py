"""Tabular values flowing between compiled steps: a ``Frame`` of homogeneous ``Block``s.

A block is one 2-D IR value ``[N, k]`` of a single dtype plus a name and a
"discrete" flag per column. Discrete columns (one-hot, ordinal codes, missing flags) must
match scikit-learn exactly in parity checks; continuous ones within ``atol``/``rtol``.
Concatenating frames is free (blocks are just listed); a matrix is only materialised
when a step needs one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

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
class Block:
    value: Value
    names: tuple[str, ...]
    discrete: tuple[bool, ...]

    def __post_init__(self) -> None:
        width = self.value.shape[1]
        if self.value.rank != 2 or width != len(self.names) or width != len(self.discrete):
            raise ValueError(f"block value {self.value} does not match {len(self.names)} names")

    @property
    def dtype(self) -> DType:
        return self.value.dtype


@dataclass(frozen=True)
class Frame:
    blocks: tuple[Block, ...]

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

    @staticmethod
    def concat(frames: Sequence[Frame]) -> Frame:
        return Frame(tuple(b for f in frames for b in f.blocks))


@dataclass
class Context:
    """Compilation state shared by every step."""

    graph: IRGraph
    ftype: DType
    diagnostics: list[Diagnostic] = field(default_factory=list)
    path: tuple[str, ...] = ()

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
                )
            )
            start = stop
        return Frame(tuple(out))

    def columns(self, frame: Frame) -> list[tuple[Value, DType]]:
        """Each column of ``frame`` as an ``[N, 1]`` value."""
        return [(self.select(frame, [i]).blocks[0].value, d) for i, d in enumerate(frame.dtypes)]

    def matrix(self, frame: Frame, dtype: DType | None = None) -> Value:
        """``frame`` as one ``[N, k]`` value of ``dtype`` (default: the compute float)."""
        dtype = dtype or self.ftype
        g = self.graph
        parts: list[Value] = []
        for block in frame.blocks:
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
