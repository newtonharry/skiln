"""Lower a high-level ``IRGraph`` to ops that map one-to-one onto ``ai.onnx:21`` + ``ai.onnx.ml:5``.

The legalizer fails closed: an op or parameter it does not know becomes an ERROR
``Diagnostic`` carrying the node's provenance, never a silently different graph.

Lowerings worth knowing about:

- ``Log1p`` / ``Expm1`` have no ONNX op. ``Log(1 + x)`` loses all precision for tiny
  ``x``, so they lower to the classic correction ``log(u) * x / (u - 1)`` with ``u = 1 + x``
  (and ``(u - 1) * x / log(u)`` with ``u = exp(x)``), guarded for ``u == 1`` and infinities.
- ONNX Runtime's CPU provider has no float64 kernel for ``Erf``, ``Tan``, ``Asin``,
  ``Acos`` or ``Atan``. ``Tan`` lowers to ``Sin / Cos``; ``Asin``/``Acos``/``Atan`` (and
  ``Atan2``) lower to a float64 Remez polynomial kernel (``polyfills.py``); ``Erf`` runs
  in float32 between two casts and raises a WARNING (``SKL006``).
- Calendar fields, guarded string parsing, ``strptime`` and static table lookups lower
  to standard ops in ``polyfills.py``.
- ``BRANCH_NEQ`` ignores ``nodes_missing_value_tracks_true`` in ONNX Runtime (NaN always
  goes to the true branch). A NEQ node whose NaN must go false is rewritten as ``EQ`` with
  its branches swapped (ADR 0001).
- ``TreeEnsemble`` ``base_values`` and ``post_transform`` become a standard ``Add`` and
  ``Sigmoid``/``Softmax`` after a ``post_transform=NONE`` ensemble (opset 5 dropped
  ``base_values``). ``PROBIT`` stays native and therefore cannot take ``base_values``.
- ``BRANCH_MEMBER`` nodes keep their ``membership_values`` as is (the NEQ rewrite does not
  touch them). ONNX Runtime may match a member by truncating the input to an integer, so
  frontends feed MEMBER features whole numbers only (``trees.py``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.graph import (
    EQ,
    FLOATS,
    NEQ,
    NP_DTYPES,
    IRGraph,
    IRNode,
    TreeEnsembleSpec,
    Value,
)
from skiln.ir.types import DType, TargetTier

ML_DOMAIN = "ai.onnx.ml"
ONNX_OPS: dict[str, str] = {
    **{
        op: ""
        for op in (
            "Add", "Sub", "Mul", "Div", "Pow", "Mod", "Neg", "Abs", "Sqrt", "Exp", "Log", "Sin",
            "Cos", "Tan", "Asin", "Acos", "Atan", "Floor", "Ceil", "Round", "Sign",
            "Reciprocal", "Clip", "Sigmoid", "Tanh", "Softmax", "Erf", "Equal", "Less",
            "LessOrEqual", "Greater", "GreaterOrEqual", "IsNaN", "IsInf", "Not", "And", "Or",
            "Where", "Cast", "Concat", "Slice", "Gather", "Reshape", "Unsqueeze", "Squeeze",
            "ConstantOfShape", "ReduceSum", "ReduceMean", "ReduceMax", "ArgMax", "MatMul",
            "Gemm", "Identity", "Max", "Min", "Shape", "Expand", "GatherElements",
            "RegexFullMatch", "StringSplit", "StringConcat", "TopK",
        )
    },
    "LabelEncoder": ML_DOMAIN,
    "TreeEnsemble": ML_DOMAIN,
}  # fmt: skip
"""Legal (post-lowering) ops and their domains: the ``onnx-strict`` capability set."""

TARGET_OPS: dict[TargetTier, frozenset[str]] = {
    # Every tier emits the same standard op set. The tiers differ in what runs outside the
    # graph: onnx-boundary lifts ingress chains into boundary.json (backend/boundary.py),
    # split-auto compiles an onnx-strict suffix after a Python prefix (backend/partitioner.py).
    "onnx-strict": frozenset(ONNX_OPS),
    "onnx-boundary": frozenset(ONNX_OPS),
    "split-auto": frozenset(ONNX_OPS),
}
NO_FLOAT64_KERNEL = frozenset({"Erf"})
"""Ops ONNX Runtime (CPU, 1.32) implements for float32 only that skiln runs in float32
(``Tan``, ``Asin``, ``Acos`` and ``Atan`` are lowered exactly)."""

ONNX_DTYPE: dict[DType, int] = {
    DType.FLOAT64: 11,
    DType.FLOAT32: 1,
    DType.INT64: 7,
    DType.INT32: 6,
    DType.BOOL: 9,
    DType.STRING: 8,
}
_POST_TRANSFORM = {"NONE": 0, "SOFTMAX": 1, "LOGISTIC": 2, "SOFTMAX_ZERO": 3, "PROBIT": 4}
_AGGREGATE = {"AVERAGE": 0, "SUM": 1}


class _Unsupported(Exception):
    def __init__(self, message: str, fix_hint: str | None = None) -> None:
        super().__init__(message)
        self.fix_hint = fix_hint


class _Lowering:
    """Copies nodes of ``src`` into a legal graph, lowering each through ``_RULES``."""

    def __init__(self, src: IRGraph, target: TargetTier) -> None:
        self.src = src
        self.target = target
        self.out = IRGraph()
        self.out.sync_counter(src)
        self.diagnostics: list[Diagnostic] = []
        self.node: IRNode | None = None
        for value in src.inputs:
            self.out.adopt(value)
        for name, array in src.constants.items():
            self.out.adopt(Value(name, src_value_dtype(array), array.shape), array)

    # ---------------------------------------------------------------- node helpers

    def emit(
        self,
        op: str,
        inputs: Sequence[Value | None],
        attrs: dict[str, Any] | None = None,
        *,
        dtype: DType | None = None,
        shape: Any = None,
        out: Value | None = None,
    ) -> Value:
        """Append one legal node. ``None`` inputs become ONNX's empty optional input."""
        assert self.node is not None
        if out is None:
            ref = inputs[1] if op == "Where" else next(v for v in inputs if v is not None)
            assert ref is not None
            out = self.out.fresh_value(dtype or ref.dtype, ref.shape if shape is None else shape)
        node = IRNode(
            op,
            tuple(v if v is not None else _EMPTY for v in inputs),
            (out,),
            attrs or {},
            self.node.provenance,
            ONNX_OPS[op],
        )
        self.out.add_node(node)
        return out

    def emit_multi(
        self, op: str, inputs: Sequence[Value], attrs: dict[str, Any], outs: Sequence[Value]
    ) -> None:
        """Append one legal node with several (pre-made) outputs."""
        assert self.node is not None
        node = IRNode(op, tuple(inputs), tuple(outs), attrs, self.node.provenance, ONNX_OPS[op])
        self.out.add_node(node)

    def cast(self, x: Value, dtype: DType) -> Value:
        return self.emit("Cast", [x], {"to": ONNX_DTYPE[dtype]}, dtype=dtype)

    def const(self, array: Any, dtype: DType) -> Value:
        return self.out.const(np.asarray(array, dtype=NP_DTYPES[dtype]))

    def ints(self, values: Sequence[int]) -> Value:
        return self.const(np.asarray(values, dtype=np.int64), DType.INT64)

    def warn(self, code: DiagnosticCode, message: str, fix_hint: str | None = None) -> None:
        assert self.node is not None
        self.diagnostics.append(
            Diagnostic(code, Severity.WARNING, message, self.node.provenance, fix_hint)
        )

    # ---------------------------------------------------------------- driver

    def run(self) -> None:
        from skiln.backend.polyfills import RULES as polyfill_rules

        rules = {**_RULES, **polyfill_rules}
        for node in self.src.nodes:
            self.node = node
            rule = rules.get(node.op, _native)
            try:
                rule(self, node)
            except _Unsupported as exc:
                self.diagnostics.append(
                    Diagnostic(
                        DiagnosticCode.UNSUPPORTED_ESTIMATOR,
                        Severity.ERROR,
                        f"cannot lower {node.op} to {self.target}: {exc}",
                        node.provenance,
                        exc.fix_hint,
                    )
                )
        for name, value in self.src.outputs.items():
            self.out.outputs[name] = value
        allowed = TARGET_OPS[self.target]
        illegal = sorted({n.op for n in self.out.nodes} - allowed)
        if illegal:  # a lowering rule produced an op outside the target: a compiler bug
            raise AssertionError(f"legalizer produced ops outside {self.target}: {illegal}")


_EMPTY = Value("", DType.FLOAT64, ())
"""Placeholder for an omitted optional ONNX input (the emitter writes ``""``)."""


def src_value_dtype(array: np.ndarray[Any, Any]) -> DType:
    for dtype, np_dtype in NP_DTYPES.items():
        if array.dtype == np_dtype:
            return dtype
    raise AssertionError(f"unexpected constant dtype {array.dtype}")


# ----------------------------------------------------------------------------- rules

_NATIVE_ATTRS: dict[str, tuple[str, ...]] = {
    "Concat": ("axis",),
    "Mod": ("fmod",),
    "Max": (),
    "Min": (),
    "Gather": ("axis",),
    "Softmax": ("axis",),
    "ArgMax": ("axis", "keepdims"),
    "Gemm": ("alpha", "beta", "transA", "transB"),
}


def _native(lw: _Lowering, node: IRNode) -> None:
    if node.op not in ONNX_OPS:
        raise _Unsupported(f"no ONNX lowering for IR op {node.op!r}")
    attrs = {k: node.attrs[k] for k in _NATIVE_ATTRS.get(node.op, ()) if k in node.attrs}
    lw.emit(node.op, node.inputs, attrs, out=node.outputs[0])


def _cast(lw: _Lowering, node: IRNode) -> None:
    lw.emit("Cast", node.inputs, {"to": ONNX_DTYPE[DType(node.attrs["to"])]}, out=node.outputs[0])


def _float32_only(lw: _Lowering, node: IRNode) -> None:
    (x,), out = node.inputs, node.outputs[0]
    if x.dtype is DType.FLOAT32:
        lw.emit(node.op, [x], out=out)
        return
    lw.warn(
        DiagnosticCode.PRECISION_FAILURE,
        f"{node.op} runs in float32: ONNX Runtime has no float64 {node.op} kernel "
        "(relative error up to ~1e-7)",
    )
    narrow = lw.emit("Cast", [x], {"to": ONNX_DTYPE[DType.FLOAT32]}, dtype=DType.FLOAT32)
    y = lw.emit(node.op, [narrow])
    lw.emit("Cast", [y], {"to": ONNX_DTYPE[x.dtype]}, out=out)


def _where(lw: _Lowering, node: IRNode) -> None:
    """ONNX Runtime has no bool ``Where`` kernel: ``(c and a) or (not c and b)``."""
    cond, a, b = node.inputs
    if a.dtype is not DType.BOOL:
        lw.emit("Where", [cond, a, b], out=node.outputs[0])
        return
    shape = node.outputs[0].shape
    picked = lw.emit("And", [cond, a], shape=shape)
    other = lw.emit("And", [lw.emit("Not", [cond]), b], shape=shape)
    lw.emit("Or", [picked, other], out=node.outputs[0])


def _tan(lw: _Lowering, node: IRNode) -> None:
    (x,), out = node.inputs, node.outputs[0]
    if x.dtype is DType.FLOAT32:
        lw.emit("Tan", [x], out=out)
        return
    lw.emit("Div", [lw.emit("Sin", [x]), lw.emit("Cos", [x])], out=out)


def _log1p(lw: _Lowering, node: IRNode) -> None:
    """``log1p(x) = log(u) * x / (u - 1)``, ``u = 1 + x``; exact when ``u - 1 == 0``."""
    (x,), out = node.inputs, node.outputs[0]
    one = lw.const(1.0, x.dtype)
    u = lw.emit("Add", [x, one])
    d = lw.emit("Sub", [u, one])
    log_u = lw.emit("Log", [u])
    corrected = lw.emit("Mul", [log_u, lw.emit("Div", [x, d])])
    tiny = lw.emit("Equal", [d, lw.const(0.0, x.dtype)], dtype=DType.BOOL)  # log1p(x) == x
    infinite = lw.emit("IsInf", [x], dtype=DType.BOOL)  # x / d is inf / inf there
    lw.emit("Where", [tiny, x, lw.emit("Where", [infinite, log_u, corrected])], out=out)


def _expm1(lw: _Lowering, node: IRNode) -> None:
    """``expm1(x) = (u - 1) * x / log(u)``, ``u = exp(x)``; exact when ``u == 1`` or ``u - 1 == -1``."""  # noqa: E501
    (x,), out = node.inputs, node.outputs[0]
    one = lw.const(1.0, x.dtype)
    u = lw.emit("Exp", [x])
    d = lw.emit("Sub", [u, one])
    corrected = lw.emit("Mul", [d, lw.emit("Div", [x, lw.emit("Log", [u])])])
    is_one = lw.emit("Equal", [u, one], dtype=DType.BOOL)
    saturated = lw.emit(  # u == 0 (d == -1) or u == inf: d itself is the answer
        "Or",
        [
            lw.emit("Equal", [d, lw.const(-1.0, x.dtype)], dtype=DType.BOOL),
            lw.emit("IsInf", [u], dtype=DType.BOOL),
        ],
        dtype=DType.BOOL,
    )
    lw.emit("Where", [is_one, x, lw.emit("Where", [saturated, d, corrected])], out=out)


def _clip(lw: _Lowering, node: IRNode) -> None:
    (x,), out = node.inputs, node.outputs[0]
    lo, hi = node.attrs.get("min"), node.attrs.get("max")
    if any(b is not None and np.ndim(b) != 0 for b in (lo, hi)):
        raise _Unsupported("Clip bounds must be scalars")
    for b in (lo, hi):
        if b is None:
            continue
        number = isinstance(b, int | float | np.integer | np.floating)
        if isinstance(b, bool | np.bool_) or not number:
            raise _Unsupported(f"Clip bound {b!r} is not a number")
        try:
            value = float(b)
        except OverflowError:
            raise _Unsupported("Clip bound is too large for a float") from None
        if math.isnan(value):
            raise _Unsupported("Clip bounds must not be NaN")
    bounds = [None if b is None else lw.const(b, x.dtype) for b in (lo, hi)]
    lw.emit("Clip", [x, *bounds], out=out)


def _with_axes_input(lw: _Lowering, node: IRNode) -> None:
    attrs = {"keepdims": node.attrs.get("keepdims", 1)} if node.op.startswith("Reduce") else {}
    lw.emit(node.op, [node.inputs[0], lw.ints(node.attrs["axes"])], attrs, out=node.outputs[0])


def _slice(lw: _Lowering, node: IRNode) -> None:
    starts, ends, axes = (lw.ints(node.attrs[k]) for k in ("starts", "ends", "axes"))
    lw.emit("Slice", [node.inputs[0], starts, ends, axes], out=node.outputs[0])


def _reshape(lw: _Lowering, node: IRNode) -> None:
    lw.emit("Reshape", [node.inputs[0], lw.ints(node.attrs["shape"])], out=node.outputs[0])


def _constant_of_shape(lw: _Lowering, node: IRNode) -> None:
    dtype = DType(node.attrs["dtype"])
    value = np.asarray([node.attrs["value"]], dtype=NP_DTYPES[dtype])
    lw.emit("ConstantOfShape", node.inputs, {"value": value}, out=node.outputs[0])


def _label_encoder(lw: _Lowering, node: IRNode) -> None:
    keys, values = node.attrs["keys"], node.attrs["values"]
    arr = np.asarray(keys)
    n_unique = len(np.unique(arr)) if arr.dtype.kind == "f" else len(set(arr.tolist()))
    if n_unique != len(arr):  # np.unique treats NaN keys as equal
        raise _Unsupported("LabelEncoder keys must be unique")
    default = np.asarray([node.attrs["default"]], dtype=values.dtype)
    attrs = {"keys_tensor": keys, "values_tensor": values, "default_tensor": default}
    lw.emit("LabelEncoder", node.inputs, attrs, out=node.outputs[0])


def _tree_ensemble(lw: _Lowering, node: IRNode) -> None:
    spec: TreeEnsembleSpec = node.attrs["spec"]
    (x,), out = node.inputs, node.outputs[0]
    if spec.post_transform not in ("NONE", "PROBIT", "LOGISTIC", "SOFTMAX"):
        raise _Unsupported(f"TreeEnsemble post_transform {spec.post_transform!r} is not supported")
    if spec.post_transform == "PROBIT" and spec.base_values is not None:
        raise _Unsupported("PROBIT post_transform cannot be combined with base_values")
    spec = _rewrite_neq(spec)
    native_post = spec.post_transform if spec.post_transform == "PROBIT" else "NONE"
    attrs: dict[str, Any] = {
        "n_targets": spec.n_targets,
        "aggregate_function": _AGGREGATE[spec.aggregate],
        "post_transform": _POST_TRANSFORM[native_post],
        "tree_roots": spec.tree_roots.tolist(),
        "nodes_featureids": spec.nodes_featureids.tolist(),
        "nodes_modes": spec.nodes_modes.astype(np.uint8),
        "nodes_splits": spec.nodes_splits,
        "nodes_truenodeids": spec.nodes_truenodeids.tolist(),
        "nodes_trueleafs": spec.nodes_trueleafs.tolist(),
        "nodes_falsenodeids": spec.nodes_falsenodeids.tolist(),
        "nodes_falseleafs": spec.nodes_falseleafs.tolist(),
        "nodes_missing_value_tracks_true": spec.nodes_missing_value_tracks_true.tolist(),
        "leaf_targetids": spec.leaf_targetids.tolist(),
        "leaf_weights": spec.leaf_weights,
    }
    if spec.membership_values is not None:  # validated to share the nodes_splits dtype
        attrs["membership_values"] = spec.membership_values
    rest = spec.post_transform not in ("NONE", "PROBIT")
    has_base = spec.base_values is not None
    raw = lw.emit(
        "TreeEnsemble", [x], attrs, shape=out.shape, out=None if rest or has_base else out
    )
    if has_base:
        assert spec.base_values is not None
        base = lw.const(spec.base_values, x.dtype)
        raw = lw.emit("Add", [raw, base], out=None if rest else out)
    if spec.post_transform == "LOGISTIC":
        lw.emit("Sigmoid", [raw], out=out)
    elif spec.post_transform == "SOFTMAX":
        lw.emit("Softmax", [raw], {"axis": -1}, out=out)


def _rewrite_neq(spec: TreeEnsembleSpec) -> TreeEnsembleSpec:
    """``NEQ`` with NaN -> false becomes ``EQ`` with branches swapped and NaN -> true."""
    bad = (spec.nodes_modes == NEQ) & (spec.nodes_missing_value_tracks_true == 0)
    if not bad.any():
        return spec

    def swap(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.where(bad, b, a)

    return dataclasses.replace(
        spec,
        nodes_modes=np.where(bad, EQ, spec.nodes_modes).astype(np.uint8),
        nodes_truenodeids=swap(spec.nodes_truenodeids, spec.nodes_falsenodeids),
        nodes_falsenodeids=swap(spec.nodes_falsenodeids, spec.nodes_truenodeids),
        nodes_trueleafs=swap(spec.nodes_trueleafs, spec.nodes_falseleafs),
        nodes_falseleafs=swap(spec.nodes_falseleafs, spec.nodes_trueleafs),
        nodes_missing_value_tracks_true=np.where(bad, 1, spec.nodes_missing_value_tracks_true),
    )


_RULES: dict[str, Callable[[_Lowering, IRNode], None]] = {
    "Cast": _cast,
    "Where": _where,
    "Log1p": _log1p,
    "Expm1": _expm1,
    "Tan": _tan,
    "Clip": _clip,
    "Slice": _slice,
    "Reshape": _reshape,
    "Unsqueeze": _with_axes_input,
    "Squeeze": _with_axes_input,
    "ReduceSum": _with_axes_input,
    "ReduceMean": _with_axes_input,
    "ReduceMax": _with_axes_input,
    "ConstantOfShape": _constant_of_shape,
    "LabelEncoder": _label_encoder,
    "TreeEnsemble": _tree_ensemble,
    **dict.fromkeys(NO_FLOAT64_KERNEL, _float32_only),
}


def legalize(graph: IRGraph, target: TargetTier) -> tuple[IRGraph, list[Diagnostic]]:
    """Lower ``graph`` to legal ONNX ops for ``target``.

    Returns the lowered graph and its diagnostics; the graph is only usable when no
    diagnostic is an ERROR.
    """
    graph.validate()
    for name, value in graph.outputs.items():
        if value.dtype not in (*FLOATS, DType.INT64, DType.STRING, DType.BOOL):
            raise AssertionError(f"output {name!r} has unexpected dtype {value.dtype}")
    lowering = _Lowering(graph, target)
    lowering.run()
    if any(d.severity is Severity.ERROR for d in lowering.diagnostics):
        return lowering.out, lowering.diagnostics  # incomplete: unusable by design
    out = _prune(lowering.out)
    out.validate(TARGET_OPS[target])
    return out, lowering.diagnostics


def _prune(graph: IRGraph) -> IRGraph:
    """Drop nodes and constants no output depends on (graph inputs always stay)."""
    live = {v.name for v in graph.outputs.values()}
    kept: list[IRNode] = []
    for node in reversed(graph.nodes):
        if any(v.name in live for v in node.outputs):
            kept.append(node)
            live.update(v.name for v in node.inputs)
    graph.nodes = kept[::-1]
    graph.constants = {k: v for k, v in graph.constants.items() if k in live}
    return graph
