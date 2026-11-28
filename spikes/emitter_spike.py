"""Milestone 0 emitter spike: spox vs raw onnx.helper.

Builds the same two graphs with both emitters and checks:

1. ai.onnx:21 + ai.onnx.ml:5 TreeEnsemble with DOUBLE splits/leaf weights,
   nodes_modes and nodes_missing_value_tracks_true.
2. Opset-20 string ops: StringSplit, RegexFullMatch, guarded Cast(string->double).
3. onnx.checker.check_model(full_check=True) + ORT CPU execution on float64 boundary inputs.
4. Byte-for-byte deterministic serialization across two fresh interpreter runs.

Run: uv run python spikes/emitter_spike.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

OPSETS = {"": 21, "ai.onnx.ml": 5}

# Two trees, SUM aggregation, one target.
# tree 0: n0: x0 <= T0 (BRANCH_LEQ, NaN->true) ? leaf0 : n1
#         n1: x1 <  T1 (BRANCH_LT,  NaN->false) ? leaf1 : leaf2
# tree 1: n2: x1 >  T2 (BRANCH_GT,  NaN->true) ? leaf3 : leaf4
T0 = 0.1  # not representable in float32
T1 = 2.5000000000000004  # nextafter(2.5, inf)
T2 = 1.0 / 3.0
LEAVES = np.array([1.25, -3.0, 7.5, 0.001, 1e-9], dtype=np.float64)
TREE = {
    "tree_roots": [0, 2],
    "nodes_featureids": [0, 1, 1],
    "nodes_modes": np.array([0, 1, 3], dtype=np.uint8),
    "nodes_splits": np.array([T0, T1, T2], dtype=np.float64),
    "nodes_truenodeids": [0, 1, 3],
    "nodes_trueleafs": [1, 1, 1],
    "nodes_falsenodeids": [1, 2, 4],
    "nodes_falseleafs": [0, 1, 1],
    "nodes_missing_value_tracks_true": [1, 0, 1],
    "leaf_targetids": [0, 0, 0, 0, 0],
    "leaf_weights": LEAVES,
}
NUMERIC_RE = r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?"


def tree_reference(x: np.ndarray) -> np.ndarray:
    out = np.empty(len(x), dtype=np.float64)
    for i, (a, b) in enumerate(x):
        if np.isnan(a) or a <= T0:
            t0 = LEAVES[0]
        else:
            t0 = LEAVES[1] if (not np.isnan(b) and b < T1) else LEAVES[2]
        t1 = LEAVES[3] if (np.isnan(b) or b > T2) else LEAVES[4]
        out[i] = t0 + t1
    return out


def tree_inputs() -> np.ndarray:
    rows = []
    for t in (T0,):
        for x0 in (t - 1e-12, t, t + 1e-12, np.nextafter(t, np.inf), np.nan):
            rows.append((x0, 0.0))
    for t in (T1, T2):
        for x1 in (t - 1e-12, t, t + 1e-12, np.nextafter(t, -np.inf), np.nan):
            rows.append((5.0, x1))
    return np.array(rows, dtype=np.float64)


# --------------------------------------------------------------------------- onnx.helper


def helper_tree() -> onnx.ModelProto:
    attrs = dict(TREE)
    node = helper.make_node(
        "TreeEnsemble",
        ["X"],
        ["Y"],
        domain="ai.onnx.ml",
        aggregate_function=1,
        post_transform=0,
        n_targets=1,
        tree_roots=attrs["tree_roots"],
        nodes_featureids=attrs["nodes_featureids"],
        nodes_modes=numpy_helper.from_array(attrs["nodes_modes"], "nodes_modes"),
        nodes_splits=numpy_helper.from_array(attrs["nodes_splits"], "nodes_splits"),
        nodes_truenodeids=attrs["nodes_truenodeids"],
        nodes_trueleafs=attrs["nodes_trueleafs"],
        nodes_falsenodeids=attrs["nodes_falsenodeids"],
        nodes_falseleafs=attrs["nodes_falseleafs"],
        nodes_missing_value_tracks_true=attrs["nodes_missing_value_tracks_true"],
        leaf_targetids=attrs["leaf_targetids"],
        leaf_weights=numpy_helper.from_array(attrs["leaf_weights"], "leaf_weights"),
    )
    graph = helper.make_graph(
        [node],
        "tree",
        [helper.make_tensor_value_info("X", TensorProto.DOUBLE, ["N", 2])],
        [helper.make_tensor_value_info("Y", TensorProto.DOUBLE, ["N", 1])],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid(d, v) for d, v in OPSETS.items()],
        ir_version=10,
        producer_name="skiln-spike",
    )


def helper_strings() -> onnx.ModelProto:
    nodes = [
        helper.make_node("StringSplit", ["S"], ["tokens", "lengths"], delimiter="|"),
        helper.make_node("RegexFullMatch", ["tokens"], ["is_num"], pattern=NUMERIC_RE),
        helper.make_node(
            "Constant",
            [],
            ["nan_str"],
            value=helper.make_tensor("nan_str", TensorProto.STRING, [], [b"NaN"]),
        ),
        helper.make_node("Where", ["is_num", "tokens", "nan_str"], ["guarded"]),
        helper.make_node("Cast", ["guarded"], ["V"], to=TensorProto.DOUBLE),
    ]
    graph = helper.make_graph(
        nodes,
        "strings",
        [helper.make_tensor_value_info("S", TensorProto.STRING, ["N"])],
        [
            helper.make_tensor_value_info("V", TensorProto.DOUBLE, ["N", None]),
            helper.make_tensor_value_info("lengths", TensorProto.INT64, ["N"]),
        ],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid(d, v) for d, v in OPSETS.items()],
        ir_version=10,
        producer_name="skiln-spike",
    )


# --------------------------------------------------------------------------- spox


def spox_tree() -> onnx.ModelProto:
    import spox.opset.ai.onnx.ml.v5 as ml
    from spox import Tensor, argument, build

    x = argument(Tensor(np.float64, ("N", 2)))
    y = ml.tree_ensemble(x, aggregate_function=1, post_transform=0, n_targets=1, **TREE)
    model = build({"X": x}, {"Y": y})
    return model


def spox_strings() -> onnx.ModelProto:
    import spox.opset.ai.onnx.v21 as op
    from spox import Tensor, argument, build

    s = argument(Tensor(np.str_, ("N",)))
    tokens, lengths = op.string_split(s, delimiter="|")
    is_num = op.regex_full_match(tokens, pattern=NUMERIC_RE)
    nan_str = op.constant(value=np.array("NaN", dtype=np.str_))
    v = op.cast(op.where(is_num, tokens, nan_str), to=np.float64)
    return build({"S": s}, {"V": v, "lengths": lengths})


# --------------------------------------------------------------------------- harness

BUILDERS = {
    "helper.tree": helper_tree,
    "helper.strings": helper_strings,
    "spox.tree": spox_tree,
    "spox.strings": spox_strings,
}

STRING_INPUT = np.array(["1.5|abc|-2e3", "x||.25", "NaN|7", ""], dtype=object)
STRING_EXPECTED = np.array(
    [[1.5, np.nan, -2000.0], [np.nan, np.nan, 0.25], [np.nan, 7.0, np.nan], [np.nan] * 3]
)


def run(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)


def check(name: str) -> None:
    t0 = time.perf_counter()
    model = BUILDERS[name]()
    build_ms = (time.perf_counter() - t0) * 1e3
    onnx.checker.check_model(model, full_check=True)
    opsets = {o.domain: o.version for o in model.opset_import}
    if name.endswith("tree"):
        x = tree_inputs()
        (y,) = run(model, {"X": x})
        expected = tree_reference(x)
        ok = np.array_equal(y[:, 0], expected)
        detail = f"rows={len(x)} max_abs_err={np.max(np.abs(y[:, 0] - expected)):.3e}"
    else:
        v, lengths = run(model, {"S": STRING_INPUT})
        ok = np.array_equal(v, STRING_EXPECTED, equal_nan=True) and lengths.tolist() == [
            3,
            3,
            2,
            0,
        ]
        detail = f"V={v.tolist()} lengths={lengths.tolist()}"
    digest = hashlib.sha256(model.SerializeToString()).hexdigest()[:16]
    print(
        f"{name:16s} ok={ok} opsets={opsets} ir={model.ir_version} "
        f"build_ms={build_ms:.1f} sha={digest} {detail}"
    )
    if not ok:
        raise SystemExit(f"{name} FAILED")


def digest_in_fresh_process(name: str) -> str:
    code = (
        "import hashlib, sys; sys.path.insert(0, 'spikes'); import emitter_spike as s; "
        f"print(hashlib.sha256(s.BUILDERS[{name!r}]().SerializeToString()).hexdigest())"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def main() -> None:
    print(f"onnx={onnx.__version__} onnxruntime={ort.__version__}")
    for name in BUILDERS:
        check(name)
    for name in BUILDERS:
        a, b = digest_in_fresh_process(name), digest_in_fresh_process(name)
        print(f"{name:16s} deterministic={a == b} ({a[:16]} vs {b[:16]})")


if __name__ == "__main__":
    main()
