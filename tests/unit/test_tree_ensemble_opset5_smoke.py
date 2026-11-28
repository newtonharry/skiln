"""Smoke tests for the emitter choice (ADR 0001): raw onnx.helper, ai.onnx:21 + ai.onnx.ml:5.

1. float64 TreeEnsemble: DOUBLE splits/leaf weights, per-node modes and missing routing,
   exact routing at threshold - 1e-12, threshold, threshold + 1e-12 and NaN.
2. Opset-20 string ops: StringSplit + RegexFullMatch + guarded Cast(string -> double).
"""

from __future__ import annotations

import hashlib

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

OPSETS = [helper.make_opsetid("", 21), helper.make_opsetid("ai.onnx.ml", 5)]
LEQ, LT, GTE, GT, EQ, NEQ = 0, 1, 2, 3, 4, 5

# One single-split tree per mode, all on feature 0, summed (SUM aggregation).
# Tree k: x0 <mode_k> T ? TRUE_LEAF * 10**k : 0. Each tree's contribution is a separate
# decimal digit, so the output encodes exactly which trees took their true branch.
T = 0.1  # 0.1 is not representable in float32: float32(0.1) = 0.10000000149...
MODES = [LEQ, LT, GTE, GT, EQ, NEQ]
MISSING_TRACKS_TRUE = [1, 0, 1, 0, 1, 1]  # NEQ: see the quirk test below


def _tree_model(missing: list[int] = MISSING_TRACKS_TRUE) -> bytes:
    n = len(MODES)
    leaves = np.zeros(2 * n, dtype=np.float64)
    leaves[0::2] = [10.0**k for k in range(n)]  # true leaf of tree k
    node = helper.make_node(
        "TreeEnsemble",
        ["X"],
        ["Y"],
        domain="ai.onnx.ml",
        aggregate_function=1,  # SUM
        post_transform=0,
        n_targets=1,
        tree_roots=list(range(n)),
        nodes_featureids=[0] * n,
        nodes_modes=numpy_helper.from_array(np.array(MODES, dtype=np.uint8), "nodes_modes"),
        nodes_splits=numpy_helper.from_array(np.full(n, T, dtype=np.float64), "nodes_splits"),
        nodes_truenodeids=[2 * k for k in range(n)],
        nodes_trueleafs=[1] * n,
        nodes_falsenodeids=[2 * k + 1 for k in range(n)],
        nodes_falseleafs=[1] * n,
        nodes_missing_value_tracks_true=missing,
        leaf_targetids=[0] * (2 * n),
        leaf_weights=numpy_helper.from_array(leaves, "leaf_weights"),
    )
    graph = helper.make_graph(
        [node],
        "tree_smoke",
        [helper.make_tensor_value_info("X", TensorProto.DOUBLE, ["N", 1])],
        [helper.make_tensor_value_info("Y", TensorProto.DOUBLE, ["N", 1])],
    )
    model = helper.make_model(graph, opset_imports=OPSETS, ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _reference(x: float) -> float:
    ops = {
        LEQ: x <= T,
        LT: x < T,
        GTE: x >= T,
        GT: x > T,
        EQ: x == T,
        NEQ: x != T,
    }
    total = 0.0
    for k, (mode, nan_true) in enumerate(zip(MODES, MISSING_TRACKS_TRUE, strict=True)):
        took_true = bool(nan_true) if np.isnan(x) else ops[mode]
        total += 10.0**k if took_true else 0.0
    return total


def _session(model: bytes) -> ort.InferenceSession:
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"])


def test_tree_ensemble_float64_routes_exactly_at_threshold() -> None:
    model = _tree_model()
    proto = onnx.load_from_string(model)
    attrs = {a.name: a for a in proto.graph.node[0].attribute}
    assert attrs["nodes_splits"].t.data_type == TensorProto.DOUBLE
    assert attrs["leaf_weights"].t.data_type == TensorProto.DOUBLE
    assert {o.domain: o.version for o in proto.opset_import} == {"": 21, "ai.onnx.ml": 5}

    xs = np.array(
        [T - 1e-12, T, T + 1e-12, np.nextafter(T, -np.inf), np.nextafter(T, np.inf), np.nan]
    )
    assert np.float32(T + 1e-12) == np.float32(T)  # float32 would collapse these inputs
    (y,) = _session(model).run(None, {"X": xs.reshape(-1, 1)})
    expected = np.array([_reference(x) for x in xs])
    np.testing.assert_array_equal(y[:, 0], expected)
    # Spot-check the digit encoding: trees are LEQ, LT, GTE, GT, EQ, NEQ.
    assert expected[0] == 1 + 10 + 0 + 0 + 0 + 1e5  # below: LEQ, LT, NEQ
    assert expected[1] == 1 + 0 + 100 + 0 + 1e4 + 0  # equal: LEQ, GTE, EQ
    assert expected[2] == 0 + 0 + 100 + 1000 + 0 + 1e5  # above: GTE, GT, NEQ
    assert expected[5] == 1 + 0 + 100 + 0 + 1e4 + 1e5  # NaN: missing_tracks_true trees


def test_neq_ignores_missing_value_tracks_true_quirk() -> None:
    """ORT 1.32 (and onnx.reference) route NaN to the true branch of BRANCH_NEQ even when
    nodes_missing_value_tracks_true = 0. The compiler must not emit NEQ nodes whose NaN
    branch must be false. If this test starts failing, revisit ADR 0001."""
    missing = [1, 0, 1, 0, 1, 0]
    (y,) = _session(_tree_model(missing)).run(None, {"X": np.array([[np.nan]])})
    spec = sum(10.0**k for k, m in enumerate(missing) if m)
    assert spec == 10101.0
    assert y[0, 0] == spec + 1e5  # NEQ tree (k=5) took its true branch anyway


def test_tree_ensemble_rejects_float32_splits_for_float64_input() -> None:
    proto = onnx.load_from_string(_tree_model())
    for attr in proto.graph.node[0].attribute:
        if attr.name == "nodes_splits":
            splits = numpy_helper.to_array(attr.t).astype(np.float32)
            attr.t.CopyFrom(numpy_helper.from_array(splits, "nodes_splits"))
    with pytest.raises(onnx.shape_inference.InferenceError, match="nodes_splits"):
        onnx.checker.check_model(proto, full_check=True)


def test_tree_ensemble_serialization_is_deterministic() -> None:
    assert hashlib.sha256(_tree_model()).digest() == hashlib.sha256(_tree_model()).digest()


NUMERIC = r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?"


def _string_model() -> bytes:
    nodes = [
        helper.make_node("StringSplit", ["S"], ["tokens", "lengths"], delimiter="|"),
        helper.make_node("RegexFullMatch", ["tokens"], ["is_num"], pattern=NUMERIC),
        helper.make_node(
            "Constant",
            [],
            ["nan_str"],
            value=helper.make_tensor("nan_str", TensorProto.STRING, [], [b"NaN"]),
        ),
        # Guard: Cast only strings that fully match the numeric pattern; others -> NaN.
        helper.make_node("Where", ["is_num", "tokens", "nan_str"], ["guarded"]),
        helper.make_node("Cast", ["guarded"], ["V"], to=TensorProto.DOUBLE),
    ]
    graph = helper.make_graph(
        nodes,
        "string_smoke",
        [helper.make_tensor_value_info("S", TensorProto.STRING, ["N"])],
        [
            helper.make_tensor_value_info("V", TensorProto.DOUBLE, ["N", None]),
            helper.make_tensor_value_info("lengths", TensorProto.INT64, ["N"]),
        ],
    )
    model = helper.make_model(graph, opset_imports=OPSETS, ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def test_string_split_regex_and_guarded_cast() -> None:
    s = np.array(["1.5|abc|-2e3", "x||.25", "0.1|7", "", " 1|0x1p3|+3."], dtype=object)
    v, lengths = _session(_string_model()).run(None, {"S": s})
    nan = np.nan
    expected = np.array(
        [
            [1.5, nan, -2000.0],
            [nan, nan, 0.25],
            [0.1, 7.0, nan],  # padding beyond a row's tokens is "" -> NaN
            [nan, nan, nan],
            [nan, nan, 3.0],  # guard rejects " 1" and hex "0x1p3", which bare Cast accepts
        ]
    )
    np.testing.assert_array_equal(v, expected)
    assert v[2, 0] == float("0.1")  # parsed straight to float64, bit-exact
    assert lengths.tolist() == [3, 3, 2, 0, 3]


@pytest.mark.parametrize("token", ["1e400", "1.8e308", "1e-320", "1" + "0" * 400])
def test_guarded_cast_still_fails_out_of_float64_normal_range(token: str) -> None:
    """Cast(string -> double) uses std::stod and raises on ERANGE (overflow *and*
    subnormal underflow), even for tokens that pass the numeric regex. Python's
    float(token) succeeds. The ingress guard must also bound magnitude (Milestone 1)."""
    float(token)  # Python parses every one of these without raising
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.RuntimeException, match="stod"):
        _session(_string_model()).run(None, {"S": np.array([token], dtype=object)})
