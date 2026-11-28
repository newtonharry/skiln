"""IR validation, legalizer lowerings and deterministic ONNX emission."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from skiln.backend.emitter import emit
from skiln.backend.legalizer import legalize
from skiln.ir.diagnostics import DiagnosticCode, Severity
from skiln.ir.graph import EQ, LEQ, NEQ, IRError, IRGraph, TreeEnsembleSpec
from skiln.ir.types import DType, Provenance


def _run(graph: IRGraph, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    legal, diagnostics = legalize(graph, "onnx-strict")
    assert not [d for d in diagnostics if d.severity is Severity.ERROR]
    onnx_bytes, _ = emit(legal)
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    return dict(zip(names, session.run(None, feeds), strict=True))


def _unary_graph(op: str, dtype: DType = DType.FLOAT64) -> IRGraph:
    g = IRGraph()
    x = g.input("x", dtype, ("N",))
    g.output("y", g.op(op, x))
    return g


# --------------------------------------------------------------------------- IR


def test_ssa_names_are_deterministic_and_typed() -> None:
    def build() -> IRGraph:
        g = IRGraph()
        x = g.input("x", DType.FLOAT64, ("N", 3))
        with g.scope(Provenance(("prep", "scale"), "StandardScaler")):
            y = g.op("Sub", x, g.const(np.array([1.0, 2.0, 3.0])))
            z = g.op("Concat", y, x, axis=1)
        g.output("out", g.op("ReduceSum", z, axes=[1], keepdims=0))
        return g

    a, b = build(), build()
    assert [v.name for n in a.nodes for v in n.outputs] == [
        v.name for n in b.nodes for v in n.outputs
    ]
    concat = a.nodes[1].outputs[0]
    assert (concat.dtype, concat.shape) == (DType.FLOAT64, ("N", 6))
    assert a.outputs["out"].shape == ("N",)
    assert a.nodes[0].provenance.step_path == ("prep", "scale")
    assert a.nodes[2].provenance.step_path == ()
    a.validate()


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda g, x: g.op("Add", x, g.const(np.array([1], dtype=np.int64))), "share one dtype"),
        (lambda g, x: g.op("Log", g.op("IsNaN", x)), "float input"),
        (
            lambda g, x: g.op("Concat", x, g.op("ReduceSum", x, axes=[1], keepdims=0), axis=0),
            "share one rank",
        ),
        (lambda g, x: g.op("MatMul", x, g.const(np.ones((4, 1)))), "do not match"),
        (lambda g, x: g.op("Frobnicate", x), "unknown IR op"),
        (lambda g, x: g.op("Add", x, IRGraph().input("y", DType.FLOAT64, ("N", 3))), "not defined"),
    ],
)
def test_ir_rejects_ill_typed_nodes(build: object, match: str) -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 3))
    with pytest.raises(IRError, match=match):
        build(g, x)  # type: ignore[operator]


def test_ir_rejects_reserved_input_names_and_missing_outputs() -> None:
    g = IRGraph()
    with pytest.raises(IRError, match=r"reserved|may not start"):
        g.input("skiln/v1", DType.FLOAT64, ("N",))
    g.input("x", DType.FLOAT64, ("N",))
    with pytest.raises(IRError, match="no outputs"):
        g.validate()


def test_tree_spec_validation_catches_bad_indices() -> None:
    spec = _stump(0.5)
    bad = TreeEnsembleSpec(**{**spec.__dict__, "nodes_truenodeids": np.array([5], np.int64)})
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    with pytest.raises(IRError, match="out of range"):
        g.op("TreeEnsemble", x, spec=bad)
    with pytest.raises(IRError, match="2-D float32"):
        g.op("TreeEnsemble", x, spec=_stump(0.5, np.float32))


# --------------------------------------------------------------------------- emission


def test_emission_is_byte_identical_across_processes() -> None:
    code = textwrap.dedent(
        """
        import hashlib, numpy as np
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler, SplineTransformer
        from sklearn.ensemble import HistGradientBoostingRegressor
        import skiln
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3)); y = X @ [1.0, 2.0, 3.0]
        pipe = make_pipeline(SplineTransformer(), StandardScaler(),
                             HistGradientBoostingRegressor(max_iter=5)).fit(X, y)
        print(hashlib.sha256(skiln.export(pipe, X).onnx_bytes).hexdigest())
        """
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(digests) == 1


def test_opsets_are_pinned_and_ml_domain_only_when_used() -> None:
    linear = _unary_graph("Sqrt")
    onnx_bytes, opsets = emit(legalize(linear, "onnx-strict")[0])
    model = onnx.load_from_string(onnx_bytes)
    assert opsets == {"ai.onnx": 21}
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 21)]
    assert model.ir_version == 10
    onnx.checker.check_model(model, full_check=True)

    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("TreeEnsemble", x, spec=_stump(0.5)))
    onnx_bytes, opsets = emit(legalize(g, "onnx-strict")[0])
    assert opsets == {"ai.onnx": 21, "ai.onnx.ml": 5}
    model = onnx.load_from_string(onnx_bytes)
    assert sorted((o.domain, o.version) for o in model.opset_import) == [
        ("", 21),
        ("ai.onnx.ml", 5),
    ]


def test_node_names_carry_provenance_and_dead_code_is_pruned() -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N",))
    with g.scope(Provenance(("prep", "log"), "FunctionTransformer")):
        y = g.op("Log", x)
        g.op("Exp", x)  # unused
    g.output("y", y)
    model = onnx.load_from_string(emit(legalize(g, "onnx-strict")[0])[0])
    assert [n.name for n in model.graph.node] == ["prep/log/Log_0"]
    assert [o.name for o in model.graph.output] == ["y"]


def test_input_passed_straight_through_gets_identity() -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 2))
    g.output("transformed", x)
    out = _run(g, {"x": np.array([[1.0, np.nan]])})
    np.testing.assert_array_equal(out["transformed"], [[1.0, np.nan]])


def test_tensor_ops_lower_to_valid_onnx() -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 3))
    gemm = g.op("Gemm", x, g.const(np.arange(6.0).reshape(2, 3)), g.const(np.ones(2)), transB=1)
    flat = g.op("Reshape", gemm, shape=[-1])
    ones = g.op(
        "ConstantOfShape", g.const(np.array([2], dtype=np.int64)), dtype="float64", value=1.5
    )
    picked = g.op("Gather", flat, g.const(np.array([0, 3], dtype=np.int64)), axis=0)
    g.output("y", g.op("Add", picked, ones))
    g.output("first", g.op("Squeeze", g.op("Slice", x, starts=[0], ends=[1], axes=[1]), axes=[1]))
    out = _run(g, {"x": np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]])})
    expected = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]]) @ np.arange(6.0).reshape(2, 3).T + 1
    np.testing.assert_array_equal(out["y"], expected.ravel()[[0, 3]] + 1.5)
    np.testing.assert_array_equal(out["first"], [1.0, 0.0])


# --------------------------------------------------------------------------- lowerings

PROBES = np.array(
    [0.0, -0.0, 1e-300, 1e-17, -1e-17, 1e-10, 3e-8, 0.5, -0.5, 1.0, -0.999999, 30.0, 700.0,
     709.7, 710.0, -40.0, -800.0, np.inf, -np.inf, np.nan, -1.0, -2.0, 1e300]
)  # fmt: skip


@pytest.mark.parametrize(("op", "ref"), [("Log1p", np.log1p), ("Expm1", np.expm1)])
def test_log1p_expm1_lowerings_are_accurate_everywhere(op: str, ref: object) -> None:
    with np.errstate(all="ignore"):
        expected = ref(PROBES)  # type: ignore[operator]
    got = _run(_unary_graph(op), {"x": PROBES})["y"]
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_allclose(got, expected, rtol=1e-15, atol=0)


def test_float64_kernel_gaps_are_lowered() -> None:
    """Tan, Asin and Atan lower exactly in float64; only Erf falls back to float32 (SKL006)."""
    x = np.array([-0.9, 0.0, 0.3, np.nan])
    for op, ref in (("Asin", np.arcsin), ("Atan", np.arctan), ("Erf", None), ("Tan", np.tan)):
        graph = _unary_graph(op)
        _, diagnostics = legalize(graph, "onnx-strict")
        codes = [d.code for d in diagnostics]
        assert codes == ([DiagnosticCode.PRECISION_FAILURE] if op == "Erf" else [])
        got = _run(_unary_graph(op), {"x": x})["y"]
        if ref is not None:
            np.testing.assert_allclose(got, ref(x), rtol=1e-15)


def test_neq_with_nan_false_is_rewritten_to_swapped_eq() -> None:
    """ORT routes NaN to the true branch of BRANCH_NEQ regardless of the flag (ADR 0001)."""
    spec = _stump(0.25, mode=NEQ, missing_true=0)  # x != 0.25 -> 1, else 0; NaN -> 0
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("TreeEnsemble", x, spec=spec))
    legal, _ = legalize(g, "onnx-strict")
    (tree,) = [n for n in legal.nodes if n.op == "TreeEnsemble"]
    assert onnx.numpy_helper.to_array(
        onnx.numpy_helper.from_array(tree.attrs["nodes_modes"])
    ).tolist() == [EQ]
    got = _run(g, {"x": np.array([[0.25], [0.3], [np.nan]])})["y"]
    np.testing.assert_array_equal(got[:, 0], [0.0, 1.0, 0.0])


def test_tree_base_values_and_post_transforms() -> None:
    x = np.array([[0.0], [1.0], [np.nan]])
    for post, ref in (
        ("NONE", lambda r: r),
        ("LOGISTIC", lambda r: 1 / (1 + np.exp(-r))),
        ("SOFTMAX", lambda r: np.exp(r) / np.exp(r).sum(axis=1, keepdims=True)),
    ):
        spec = _stump(0.5, n_targets=2, post=post, base=np.array([0.5, -1.0]))
        g = IRGraph()
        xi = g.input("x", DType.FLOAT64, ("N", 1))
        g.output("y", g.op("TreeEnsemble", xi, spec=spec))
        raw = np.array([[1.5, 1.0], [0.5, -2.0], [1.5, 1.0]])  # leaves + base; NaN -> true
        np.testing.assert_allclose(_run(g, {"x": x})["y"], ref(raw), rtol=1e-14)


def test_probit_with_base_values_fails_closed() -> None:
    spec = _stump(0.5, post="PROBIT", base=np.array([0.1]))
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("TreeEnsemble", x, spec=spec))
    _, diagnostics = legalize(g, "onnx-strict")
    (diag,) = diagnostics
    assert diag.severity is Severity.ERROR and diag.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "PROBIT" in diag.message


def _stump(
    threshold: float,
    dtype: type = np.float64,
    *,
    mode: int = LEQ,
    missing_true: int = 1,
    n_targets: int = 1,
    post: str = "NONE",
    base: np.ndarray | None = None,
) -> TreeEnsembleSpec:
    """One split per target: x0 <mode> threshold ? 1 + target : -target."""
    t = n_targets
    return TreeEnsembleSpec(
        n_targets=t,
        tree_roots=np.arange(t, dtype=np.int64),
        nodes_featureids=np.zeros(t, np.int64),
        nodes_modes=np.full(t, mode, np.uint8),
        nodes_splits=np.full(t, threshold, dtype),
        nodes_truenodeids=np.arange(0, 2 * t, 2, dtype=np.int64),
        nodes_trueleafs=np.ones(t, np.int64),
        nodes_falsenodeids=np.arange(1, 2 * t, 2, dtype=np.int64),
        nodes_falseleafs=np.ones(t, np.int64),
        nodes_missing_value_tracks_true=np.full(t, missing_true, np.int64),
        leaf_targetids=np.repeat(np.arange(t, dtype=np.int64), 2),
        leaf_weights=np.array([v for k in range(t) for v in (1.0 + k, -float(k))], dtype),
        post_transform=post,  # type: ignore[arg-type]
        base_values=base,
    )


# --------------------------------------------------------------------------- review regressions


def test_slice_of_a_symbolic_dim_has_unknown_length() -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 3))
    assert g.op("Slice", x, starts=[0], ends=[5], axes=[0]).shape == (None, 3)
    assert g.op("Slice", x, starts=[1], ends=[5], axes=[1]).shape == ("N", 2)
    out = g.op("Slice", x, starts=[0], ends=[5], axes=[0])
    g.output("y", out)
    got = _run(g, {"x": np.ones((2, 3))})["y"]  # N = 2 < 5: two rows, not five
    assert got.shape == (2, 3)


def test_unknown_tree_post_transform_fails_closed() -> None:
    spec = _stump(0.5, n_targets=2, post="SOFTMAX_ZERO")
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("TreeEnsemble", x, spec=spec))
    _, diagnostics = legalize(g, "onnx-strict")
    (diag,) = diagnostics
    assert diag.severity is Severity.ERROR and "SOFTMAX_ZERO" in diag.message


def test_clip_with_array_bounds_fails_closed() -> None:
    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 2))
    g.output("y", g.op("Clip", x, min=np.array([0.0, 1.0]), max=2.0))
    _, diagnostics = legalize(g, "onnx-strict")
    (diag,) = diagnostics
    assert diag.severity is Severity.ERROR and "scalars" in diag.message


@pytest.mark.parametrize(
    ("dtype", "keys"),
    [
        (DType.STRING, np.array(["a", "b", "a"], dtype=object)),
        (DType.INT64, np.array([1, 2, 1], dtype=np.int64)),
        (DType.FLOAT64, np.array([np.nan, 1.0, np.nan])),
    ],
)
def test_label_encoder_duplicate_keys_fail_closed(dtype: DType, keys: np.ndarray) -> None:
    g = IRGraph()
    x = g.input("x", dtype, ("N",))
    values = np.arange(3, dtype=np.int64)
    g.output("y", g.op("LabelEncoder", x, keys=keys, values=values, default=-1))
    _, diagnostics = legalize(g, "onnx-strict")
    (diag,) = diagnostics
    assert diag.severity is Severity.ERROR and "unique" in diag.message
