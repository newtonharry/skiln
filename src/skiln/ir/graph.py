"""Typed SSA tabular-tensor IR: the compiler's hand-off between frontends and the backend.

Frontends build an ``IRGraph`` with high-level ops (``Log1p``, ``Clip`` with static bounds,
``TreeEnsemble`` with a ``TreeEnsembleSpec``...). The legalizer lowers it to an ``IRGraph``
whose ops map one-to-one to ``ai.onnx:21`` / ``ai.onnx.ml:5`` nodes, which the emitter
serializes. Every node carries the ``Provenance`` of the pipeline step that produced it.

Values are named deterministically (``skiln/v<n>`` for node outputs, ``skiln/c<n>`` for
constants), so building the same pipeline twice gives the same graph.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from skiln.ir.types import Dim, DType, Provenance

INTERNAL_PREFIX = "skiln/"

NP_DTYPES: dict[DType, np.dtype[Any]] = {
    DType.FLOAT64: np.dtype(np.float64),
    DType.FLOAT32: np.dtype(np.float32),
    DType.INT64: np.dtype(np.int64),
    DType.INT32: np.dtype(np.int32),
    DType.BOOL: np.dtype(np.bool_),
    DType.STRING: np.dtype(object),
}
FLOATS = (DType.FLOAT64, DType.FLOAT32)
NUMERIC = (DType.FLOAT64, DType.FLOAT32, DType.INT64, DType.INT32)


class IRError(ValueError):
    """An IR graph is malformed: a compiler bug, never a user-facing portability issue."""


@dataclass(frozen=True)
class Value:
    """One SSA value: defined exactly once, by a graph input, a constant or a node output."""

    name: str
    dtype: DType
    shape: tuple[Dim, ...]

    @property
    def rank(self) -> int:
        return len(self.shape)


@dataclass(frozen=True, eq=False)
class IRNode:
    op: str
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    attrs: Mapping[str, Any]
    provenance: Provenance
    domain: str = ""
    """ONNX domain; set by the legalizer (``""`` or ``"ai.onnx.ml"``)."""


# ----------------------------------------------------------------------------- trees

LEQ, LT, GTE, GT, EQ, NEQ, MEMBER = 0, 1, 2, 3, 4, 5, 6
PostTransform = Literal["NONE", "LOGISTIC", "SOFTMAX", "PROBIT"]
Aggregate = Literal["SUM", "AVERAGE"]


@dataclass(frozen=True, eq=False)
class TreeEnsembleSpec:
    """A tree ensemble in ``ai.onnx.ml:5`` ``TreeEnsemble`` layout.

    ``nodes_*`` arrays describe interior nodes and ``leaf_*`` arrays describe leaves; a
    branch whose ``*leafs`` flag is 1 indexes the leaf arrays. Each leaf adds one weight
    to one target. ``nodes_splits``/``leaf_weights`` are float64 or float32 and must
    match the input dtype. ``base_values`` (one per target) are added after aggregation
    and before ``post_transform``.

    A ``MEMBER`` node (``BRANCH_MEMBER``) takes its true branch when the feature equals one
    of its members. ``membership_values`` lists the members of every ``MEMBER`` node in
    node order, each node's set followed by one NaN (``ai.onnx.ml:5`` layout); it is
    ``None`` when there are no ``MEMBER`` nodes.
    """

    n_targets: int
    tree_roots: np.ndarray[Any, np.dtype[np.int64]]
    nodes_featureids: np.ndarray[Any, np.dtype[np.int64]]
    nodes_modes: np.ndarray[Any, np.dtype[np.uint8]]
    nodes_splits: np.ndarray[Any, Any]
    nodes_truenodeids: np.ndarray[Any, np.dtype[np.int64]]
    nodes_trueleafs: np.ndarray[Any, np.dtype[np.int64]]
    nodes_falsenodeids: np.ndarray[Any, np.dtype[np.int64]]
    nodes_falseleafs: np.ndarray[Any, np.dtype[np.int64]]
    nodes_missing_value_tracks_true: np.ndarray[Any, np.dtype[np.int64]]
    leaf_targetids: np.ndarray[Any, np.dtype[np.int64]]
    leaf_weights: np.ndarray[Any, Any]
    aggregate: Aggregate = "SUM"
    post_transform: PostTransform = "NONE"
    base_values: np.ndarray[Any, Any] | None = None
    membership_values: np.ndarray[Any, Any] | None = None

    @property
    def dtype(self) -> DType:
        return DType.FLOAT32 if self.nodes_splits.dtype == np.float32 else DType.FLOAT64

    def validate(self, n_features: Dim) -> None:
        n_nodes, n_leaves = len(self.nodes_modes), len(self.leaf_weights)
        node_arrays = (
            self.nodes_featureids,
            self.nodes_splits,
            self.nodes_truenodeids,
            self.nodes_trueleafs,
            self.nodes_falsenodeids,
            self.nodes_falseleafs,
            self.nodes_missing_value_tracks_true,
        )
        if any(len(a) != n_nodes for a in node_arrays) or len(self.leaf_targetids) != n_leaves:
            raise IRError("TreeEnsembleSpec arrays have inconsistent lengths")
        if self.n_targets < 1 or not len(self.tree_roots) or not n_nodes:
            raise IRError("TreeEnsembleSpec needs at least one target, tree and node")
        if self.nodes_splits.dtype not in (np.float64, np.float32):
            raise IRError(f"nodes_splits must be float64/float32, not {self.nodes_splits.dtype}")
        if self.leaf_weights.dtype != self.nodes_splits.dtype:
            raise IRError("leaf_weights and nodes_splits must share one float dtype")
        if not set(np.unique(self.nodes_modes).tolist()) <= {LEQ, LT, GTE, GT, EQ, NEQ, MEMBER}:
            raise IRError("nodes_modes must be BRANCH_LEQ/LT/GTE/GT/EQ/NEQ/MEMBER")
        n_member = int((self.nodes_modes == MEMBER).sum())
        members = self.membership_values
        if (members is None) != (n_member == 0):
            raise IRError("membership_values must be set exactly when there are MEMBER nodes")
        if members is not None:
            if members.ndim != 1 or members.dtype != self.nodes_splits.dtype:
                raise IRError("membership_values must be 1-D with the nodes_splits dtype")
            delimiters = np.flatnonzero(np.isnan(members))
            if len(delimiters) != n_member or (len(members) and not np.isnan(members[-1])):
                raise IRError("membership_values needs one trailing NaN per MEMBER node")
            if (np.diff(delimiters, prepend=-1) < 2).any():
                raise IRError("every MEMBER node needs at least one member")
        for ids, leafs in (
            (self.nodes_truenodeids, self.nodes_trueleafs),
            (self.nodes_falsenodeids, self.nodes_falseleafs),
        ):
            limit = np.where(leafs == 1, n_leaves, n_nodes)
            if (ids < 0).any() or (ids >= limit).any():
                raise IRError("TreeEnsembleSpec branch index out of range")
        if ((self.leaf_targetids < 0) | (self.leaf_targetids >= self.n_targets)).any():
            raise IRError("leaf_targetids out of range")
        if ((self.tree_roots < 0) | (self.tree_roots >= n_nodes)).any():
            raise IRError("tree_roots out of range")
        if (
            isinstance(n_features, int)
            and ((self.nodes_featureids < 0) | (self.nodes_featureids >= n_features)).any()
        ):
            raise IRError(f"nodes_featureids out of range for {n_features} features")
        if self.base_values is not None and self.base_values.shape != (self.n_targets,):
            raise IRError("base_values must have one entry per target")


# ----------------------------------------------------------------------------- type rules

UNARY_FLOAT = frozenset(
    {
        "Sqrt", "Exp", "Log", "Log1p", "Expm1", "Sin", "Cos", "Tan", "Asin", "Acos",
        "Atan", "Floor", "Ceil", "Round", "Reciprocal", "Sigmoid", "Tanh", "Erf",
    }
)  # fmt: skip
UNARY_NUMERIC = frozenset({"Neg", "Abs", "Sign"})
BINARY_ARITH = frozenset({"Add", "Sub", "Mul", "Div", "Pow", "Mod", "Max", "Min"})
COMPARE = frozenset({"Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual"})
LOGIC = frozenset({"And", "Or"})
REDUCE = frozenset({"ReduceSum", "ReduceMean", "ReduceMax"})

CALENDAR_FIELDS = frozenset(
    {"year", "month", "day", "hour", "minute", "second", "weekday", "ordinal_day", "days"}
)
TIME_UNITS = {"ns": 86_400_000_000_000, "us": 86_400_000_000, "ms": 86_400_000, "s": 86_400, "d": 1}
"""Units per day of each epoch unit (``"d"``: a ``Date``, days since 1970-01-01)."""
NUMBER_PARSE_DTYPES = frozenset({DType.FLOAT64, DType.FLOAT32, DType.INT64})
POLYFILL_OPS = frozenset(
    {
        "Atan2", "CalendarField", "DaysFromCivil", "RegexFullMatch", "StringSplitGet",
        "StringConcat", "ParseNumber", "ParseDatetime", "TableLookup", "SortRows",
    }
)  # fmt: skip
"""High-level ops with no single ONNX node; ``backend/polyfills.py`` lowers them:

- ``Atan2(y, x)``: float64 IEEE ``atan2`` (all quadrants, signed zeros, infinities).
- ``CalendarField(t, unit, field)``: an int64 UTC epoch in ``unit`` -> ``field`` (ISO
  weekday 1 = Monday, ``days`` = floor days since 1970-01-01), proleptic Gregorian.
- ``DaysFromCivil(y, m, d)``: int64 days since 1970-01-01 of a valid calendar date.
- ``RegexFullMatch(s, pattern)``: RE2 full match (native ``ai.onnx`` 20).
- ``StringSplitGet(s, delimiter, index)``: Python ``s.split(delimiter)[index]`` or
  ``STRING_NULL`` when out of range.
- ``StringConcat(a, b)``: native ``ai.onnx`` 20 concatenation.
- ``ParseNumber(s, to)``: Polars ``cast(to, strict=False)`` of a string (value only; rows
  that do not parse give NaN / 0, see ``polyfills.number_pattern`` for validity).
- ``ParseDatetime(s, format, unit)``: Polars ``str.strptime`` of a fixed ISO format to an
  int64 epoch in ``unit``; ``INT64_MIN`` where the string does not parse.
- ``TableLookup(*keys, keys=...)``: the row of a static table whose key columns equal
  the inputs, or ``len(table)`` when none does.
- ``SortRows(x)``: each row of a 2-D float matrix sorted ascending (``TopK``).
"""

HIGH_LEVEL_OPS = frozenset(
    UNARY_FLOAT
    | UNARY_NUMERIC
    | BINARY_ARITH
    | COMPARE
    | LOGIC
    | REDUCE
    | {
        "Clip", "Softmax", "IsNaN", "IsInf", "Not", "Where", "Cast", "Concat", "Slice",
        "Gather", "Reshape", "Unsqueeze", "Squeeze", "ConstantOfShape", "ArgMax",
        "MatMul", "Gemm", "LabelEncoder", "TreeEnsemble", "Identity",
    }
    | POLYFILL_OPS
)  # fmt: skip
"""Every op a frontend may emit. ``Identity`` is only used to expose an input as an output."""


def _broadcast(*shapes: tuple[Dim, ...]) -> tuple[Dim, ...]:
    rank = max(len(s) for s in shapes)
    padded = [(1,) * (rank - len(s)) + s for s in shapes]
    out: list[Dim] = []
    for dims in zip(*padded, strict=True):
        known = [d for d in dims if d != 1]
        if not known:
            out.append(1)
            continue
        ints = {d for d in known if isinstance(d, int)}
        if len(ints) > 1:
            raise IRError(f"shapes {shapes} do not broadcast")
        syms = [d for d in known if isinstance(d, str)]
        out.append(next(iter(ints)) if ints else (syms[0] if syms else None))
    return tuple(out)


def _same_dtype(op: str, values: Sequence[Value]) -> DType:
    dtypes = {v.dtype for v in values}
    if len(dtypes) != 1:
        raise IRError(f"{op} inputs must share one dtype, got {sorted(dtypes)}")
    return values[0].dtype


def _norm_axis(axis: int, rank: int) -> int:
    if not -rank <= axis < rank:
        raise IRError(f"axis {axis} out of range for rank {rank}")
    return axis % rank


def infer(
    op: str, inputs: Sequence[Value], attrs: Mapping[str, Any]
) -> tuple[DType, tuple[Dim, ...]]:
    """Output dtype and shape of a single-output high-level op (raises ``IRError``)."""
    x = inputs[0] if inputs else None
    if op in UNARY_FLOAT:
        assert x is not None
        if x.dtype not in FLOATS:
            raise IRError(f"{op} needs a float input, got {x.dtype}")
        return x.dtype, x.shape
    if op in UNARY_NUMERIC or op in ("Clip", "Identity"):
        assert x is not None
        if op != "Identity" and x.dtype not in NUMERIC:
            raise IRError(f"{op} needs a numeric input, got {x.dtype}")
        return x.dtype, x.shape
    if op in BINARY_ARITH:
        return _same_dtype(op, inputs), _broadcast(*(v.shape for v in inputs))
    if op in COMPARE:
        _same_dtype(op, inputs)
        if op != "Equal" and inputs[0].dtype in (DType.STRING, DType.BOOL):
            raise IRError(f"{op} needs numeric inputs")
        return DType.BOOL, _broadcast(*(v.shape for v in inputs))
    if op in LOGIC:
        if _same_dtype(op, inputs) is not DType.BOOL:
            raise IRError(f"{op} needs bool inputs")
        return DType.BOOL, _broadcast(*(v.shape for v in inputs))
    assert x is not None
    if op == "Not":
        if x.dtype is not DType.BOOL:
            raise IRError("Not needs a bool input")
        return DType.BOOL, x.shape
    if op in ("IsNaN", "IsInf"):
        if x.dtype not in FLOATS:
            raise IRError(f"{op} needs a float input")
        return DType.BOOL, x.shape
    if op == "Where":
        cond, a, b = inputs
        if cond.dtype is not DType.BOOL:
            raise IRError("Where condition must be bool")
        return _same_dtype(op, [a, b]), _broadcast(cond.shape, a.shape, b.shape)
    if op == "Softmax":
        if x.dtype not in FLOATS:
            raise IRError("Softmax needs a float input")
        _norm_axis(attrs["axis"], x.rank)
        return x.dtype, x.shape
    if op == "Cast":
        return DType(attrs["to"]), x.shape
    if op == "Concat":
        axis = _norm_axis(attrs["axis"], x.rank)
        dtype = _same_dtype(op, inputs)
        if any(v.rank != x.rank for v in inputs):
            raise IRError("Concat inputs must share one rank")
        dims = [v.shape[axis] for v in inputs]
        total: Dim = sum(d for d in dims if isinstance(d, int))
        if not all(isinstance(d, int) for d in dims):
            total = None
        shape = list(_broadcast(*((*v.shape[:axis], 1, *v.shape[axis + 1 :]) for v in inputs)))
        shape[axis] = total
        return dtype, tuple(shape)
    if op == "Slice":
        shape = list(x.shape)
        for start, end, axis in zip(attrs["starts"], attrs["ends"], attrs["axes"], strict=True):
            dim = shape[_norm_axis(axis, x.rank)]
            if isinstance(dim, int):
                shape[axis] = len(range(*slice(start, end).indices(dim)))
            else:  # a symbolic dim may be shorter than `end`: the length is unknown
                shape[axis] = None
        return x.dtype, tuple(shape)
    if op == "Gather":
        data, indices = inputs
        if indices.dtype not in (DType.INT64, DType.INT32):
            raise IRError("Gather indices must be int64/int32")
        axis = _norm_axis(attrs.get("axis", 0), data.rank)
        return data.dtype, data.shape[:axis] + indices.shape + data.shape[axis + 1 :]
    if op == "Reshape":
        target = tuple(attrs["shape"])
        out: list[Dim] = []
        for i, d in enumerate(target):
            out.append(x.shape[i] if d == 0 else (None if d == -1 else d))
        if out.count(None) == 1 and all(isinstance(d, int) for d in x.shape):
            known = int(np.prod([d for d in out if isinstance(d, int)]))
            out[out.index(None)] = int(np.prod(x.shape)) // max(known, 1)  # type: ignore[arg-type]
        return x.dtype, tuple(out)
    if op == "Unsqueeze":
        shape = list(x.shape)
        rank = x.rank + len(attrs["axes"])
        for axis in sorted(_norm_axis(a, rank) for a in attrs["axes"]):
            shape.insert(axis, 1)
        return x.dtype, tuple(shape)
    if op == "Squeeze":
        axes = {_norm_axis(a, x.rank) for a in attrs["axes"]}
        if any(x.shape[a] not in (1, None) for a in axes):
            raise IRError(f"Squeeze of non-unit axes {sorted(axes)} of shape {x.shape}")
        return x.dtype, tuple(d for i, d in enumerate(x.shape) if i not in axes)
    if op == "ConstantOfShape":
        if x.dtype is not DType.INT64 or x.rank != 1 or not isinstance(x.shape[0], int):
            raise IRError("ConstantOfShape needs a 1-D int64 shape of known length")
        return DType(attrs["dtype"]), tuple(attrs.get("out_shape", (None,) * x.shape[0]))
    if op in REDUCE:
        axes = {_norm_axis(a, x.rank) for a in attrs["axes"]}
        keep = attrs.get("keepdims", 1)
        shape = [1 if i in axes else d for i, d in enumerate(x.shape) if keep or i not in axes]
        return x.dtype, tuple(shape)
    if op == "ArgMax":
        axis = _norm_axis(attrs["axis"], x.rank)
        keep = attrs.get("keepdims", 1)
        shape = [1 if i == axis else d for i, d in enumerate(x.shape) if keep or i != axis]
        return DType.INT64, tuple(shape)
    if op == "MatMul":
        a, b = inputs
        dtype = _same_dtype(op, inputs)
        if a.rank != 2 or b.rank != 2:
            raise IRError("MatMul is only used on 2-D operands")
        if None not in (a.shape[1], b.shape[0]) and a.shape[1] != b.shape[0]:
            raise IRError(f"MatMul shapes {a.shape} x {b.shape} do not match")
        return dtype, (a.shape[0], b.shape[1])
    if op == "Gemm":
        a, b, *c = inputs
        dtype = _same_dtype(op, inputs)
        m = a.shape[1] if attrs.get("transA", 0) else a.shape[0]
        n = b.shape[0] if attrs.get("transB", 0) else b.shape[1]
        if c:
            _broadcast((m, n), c[0].shape)
        return dtype, (m, n)
    if op == "LabelEncoder":
        keys, values = attrs["keys"], attrs["values"]
        if len(keys) != len(values) or len(keys) == 0:
            raise IRError("LabelEncoder keys/values must be non-empty and equally long")
        if _dtype_of(keys) is not x.dtype:
            raise IRError(f"LabelEncoder keys are {_dtype_of(keys)}, input is {x.dtype}")
        return _dtype_of(values), x.shape
    if op in POLYFILL_OPS:
        return _infer_polyfill(op, inputs, attrs)
    if op == "TreeEnsemble":
        spec: TreeEnsembleSpec = attrs["spec"]
        if x.rank != 2 or x.dtype is not spec.dtype:
            raise IRError(f"TreeEnsemble needs a 2-D {spec.dtype} input, got {x}")
        spec.validate(x.shape[1])
        return x.dtype, (x.shape[0], spec.n_targets)
    raise IRError(f"unknown IR op {op!r}")


def _infer_polyfill(
    op: str, inputs: Sequence[Value], attrs: Mapping[str, Any]
) -> tuple[DType, tuple[Dim, ...]]:
    x = inputs[0]

    def need(dtype: DType, *values: Value) -> None:
        if any(v.dtype is not dtype for v in values):
            raise IRError(f"{op} needs {dtype} inputs, got {[v.dtype.value for v in values]}")

    shape = _broadcast(*(v.shape for v in inputs))
    if op == "Atan2":
        if _same_dtype(op, inputs) not in FLOATS:
            raise IRError("Atan2 needs float inputs")
        return x.dtype, shape
    if op == "SortRows":
        if x.dtype not in FLOATS or x.rank != 2 or not isinstance(x.shape[1], int):
            raise IRError("SortRows needs a 2-D float input with a known width")
        return x.dtype, x.shape
    if op == "CalendarField":
        need(DType.INT64, x)
        if attrs["field"] not in CALENDAR_FIELDS or attrs["unit"] not in TIME_UNITS:
            raise IRError(f"CalendarField: bad field/unit {attrs['field']!r}/{attrs['unit']!r}")
        return DType.INT64, x.shape
    if op == "DaysFromCivil":
        need(DType.INT64, *inputs)
        return DType.INT64, shape
    if op == "StringConcat":
        need(DType.STRING, *inputs)
        return DType.STRING, shape
    if op != "TableLookup":
        need(DType.STRING, *inputs)
    if op == "RegexFullMatch":
        if not isinstance(attrs["pattern"], str):
            raise IRError("RegexFullMatch pattern must be a str")
        return DType.BOOL, x.shape
    if op == "StringSplitGet":
        if not isinstance(attrs["delimiter"], str) or not attrs["delimiter"]:
            raise IRError("StringSplitGet needs a non-empty delimiter")
        return DType.STRING, x.shape
    if op == "ParseNumber":
        to = DType(attrs["to"])
        if to not in NUMBER_PARSE_DTYPES:
            raise IRError(f"ParseNumber cannot produce {to}")
        return to, x.shape
    if op == "ParseDatetime":
        if attrs["unit"] not in TIME_UNITS or attrs["unit"] == "s":
            raise IRError(f"ParseDatetime: bad unit {attrs['unit']!r}")
        return DType.INT64, x.shape
    assert op == "TableLookup"
    tables = attrs["keys"]
    if len(tables) != len(inputs) or not tables:
        raise IRError("TableLookup needs one key array per input")
    n = len(tables[0])
    for v, table in zip(inputs, tables, strict=True):
        if v.dtype not in (DType.STRING, DType.INT64) or _dtype_of(table) is not v.dtype:
            raise IRError(f"TableLookup keys must be string/int64 and match the input {v}")
        if len(table) != n or n == 0:
            raise IRError("TableLookup key arrays must be non-empty and equally long")
    return DType.INT64, shape


def _dtype_of(array: np.ndarray[Any, Any]) -> DType:
    for dtype, np_dtype in NP_DTYPES.items():
        if array.dtype == np_dtype:
            return dtype
    if array.dtype.kind in "UT":
        return DType.STRING
    raise IRError(f"no IR dtype for numpy dtype {array.dtype}")


# ----------------------------------------------------------------------------- graph


@dataclass
class IRGraph:
    """An SSA graph under construction. Build with ``input``/``const``/``op``/``output``."""

    inputs: list[Value] = field(default_factory=list)
    nodes: list[IRNode] = field(default_factory=list)
    constants: dict[str, np.ndarray[Any, Any]] = field(default_factory=dict)
    outputs: dict[str, Value] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=lambda: Provenance((), "<skiln>"))
    _values: dict[str, Value] = field(default_factory=dict)
    _counter: int = 0

    # ------------------------------------------------------------------ building

    def _fresh(self, kind: str) -> str:
        self._counter += 1
        return f"{INTERNAL_PREFIX}{kind}{self._counter}"

    def _define(self, value: Value) -> Value:
        if value.name in self._values:
            raise IRError(f"value {value.name!r} defined twice")
        self._values[value.name] = value
        return value

    def input(self, name: str, dtype: DType, shape: tuple[Dim, ...]) -> Value:
        if name.startswith(INTERNAL_PREFIX):
            raise IRError(f"input names may not start with {INTERNAL_PREFIX!r}: {name!r}")
        value = self._define(Value(name, dtype, shape))
        self.inputs.append(value)
        return value

    def const(self, array: Any, dtype: DType | None = None) -> Value:
        arr = np.asarray(array, dtype=None if dtype is None else NP_DTYPES[dtype])
        if arr.dtype.kind in "UT":
            arr = arr.astype(object)
        value = self._define(Value(self._fresh("c"), _dtype_of(arr), arr.shape))
        self.constants[value.name] = arr
        return value

    def scalar(self, value: float | int | str | bool, dtype: DType) -> Value:
        return self.const(np.array(value, dtype=NP_DTYPES[dtype]))

    def op(self, op: str, *inputs: Value, **attrs: Any) -> Value:
        """Append a single-output high-level node; its output type is inferred."""
        for v in inputs:
            if self._values.get(v.name) is not v:
                raise IRError(f"{op}: input {v.name!r} is not defined in this graph")
        dtype, shape = infer(op, inputs, attrs)
        out = self._define(Value(self._fresh("v"), dtype, shape))
        self.nodes.append(IRNode(op, tuple(inputs), (out,), dict(attrs), self.provenance))
        return out

    @contextlib.contextmanager
    def scope(self, provenance: Provenance) -> Iterator[None]:
        """Attach ``provenance`` to every node added inside the ``with`` block."""
        previous, self.provenance = self.provenance, provenance
        try:
            yield
        finally:
            self.provenance = previous

    def output(self, name: str, value: Value) -> None:
        if name in self.outputs or name in {v.name for v in self.inputs}:
            raise IRError(f"output name {name!r} is already used")
        self.outputs[name] = value

    # ------------------------------------------------------------------ lowering support

    def add_node(self, node: IRNode) -> None:
        """Append a pre-typed node (used by the legalizer to copy and lower nodes)."""
        for v in node.inputs:
            if v.name and self._values.get(v.name) != v:  # "" is an omitted optional input
                raise IRError(f"{node.op}: input {v.name!r} is not defined in this graph")
        for v in node.outputs:
            self._define(v)
        self.nodes.append(node)

    def adopt(self, value: Value, array: np.ndarray[Any, Any] | None = None) -> Value:
        """Define an existing value (an input, or a constant with ``array``) in this graph."""
        self._define(value)
        if array is None:
            self.inputs.append(value)
        else:
            self.constants[value.name] = array
        return value

    def fresh_value(self, dtype: DType, shape: tuple[Dim, ...]) -> Value:
        return Value(self._fresh("v"), dtype, shape)

    def sync_counter(self, other: IRGraph) -> None:
        self._counter = max(self._counter, other._counter)

    # ------------------------------------------------------------------ validation

    def validate(self, allowed_ops: frozenset[str] = HIGH_LEVEL_OPS) -> None:
        """Check SSA invariants: one definition per value, defined before use, known ops."""
        defined = {v.name for v in self.inputs} | set(self.constants)
        if len(defined) != len(self.inputs) + len(self.constants):
            raise IRError("graph inputs and constants must have unique names")
        for node in self.nodes:
            if node.op not in allowed_ops:
                raise IRError(f"op {node.op!r} is not allowed here")
            missing = [v.name for v in node.inputs if v.name and v.name not in defined]
            if missing:
                raise IRError(f"{node.op} uses undefined value(s) {missing}")
            for v in node.outputs:
                if v.name in defined:
                    raise IRError(f"value {v.name!r} defined twice")
                defined.add(v.name)
        if not self.outputs:
            raise IRError("graph has no outputs")
        for name, value in self.outputs.items():
            if value.name not in defined:
                raise IRError(f"output {name!r} refers to undefined value {value.name!r}")
