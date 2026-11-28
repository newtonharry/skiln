"""Small hand-built ONNX graphs (ai.onnx:21 + ai.onnx.ml:5) and matching manifests."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from skiln.ir.types import ColumnSchema, DType, InputSchema, OutputSchema
from skiln.runtime.manifest import BundleManifest
from skiln.runtime.model import PortableModel

OPSETS = [helper.make_opsetid("", 21), helper.make_opsetid("ai.onnx.ml", 5)]
W = np.array([[2.0], [-0.5]])
B = np.array([0.25])


def make_model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: dict[str, np.ndarray] | None = None,
) -> bytes:
    graph = helper.make_graph(
        nodes,
        "test",
        inputs,
        outputs,
        initializer=[numpy_helper.from_array(v, k) for k, v in (initializers or {}).items()],
    )
    model = helper.make_model(graph, opset_imports=OPSETS, ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _vi(name: str, dtype: int, shape: list[int | str | None]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, shape)


def linear_reference(X: np.ndarray) -> np.ndarray:
    return (X @ W + B)[:, 0]


@pytest.fixture
def regression_model() -> PortableModel:
    """ndarray input X[N, 2] float64 -> prediction[N, 1] = X @ W + B."""
    onnx_bytes = make_model(
        [
            helper.make_node("MatMul", ["X", "W"], ["xw"]),
            helper.make_node("Add", ["xw", "B"], ["prediction"]),
        ],
        [_vi("X", TensorProto.DOUBLE, ["N", 2])],
        [_vi("prediction", TensorProto.DOUBLE, ["N", 1])],
        {"W": W, "B": B},
    )
    manifest = BundleManifest(
        input_schema=InputSchema(
            columns=(ColumnSchema("x0", DType.FLOAT64), ColumnSchema("x1", DType.FLOAT64)),
            kind="ndarray",
        ),
        output_schema=OutputSchema(names=("prediction",), dtype=DType.FLOAT64, shape=("N",)),
        task="regression",
        metadata={"source": "conftest"},
    )
    return PortableModel(onnx_bytes, manifest, parity_report={"max_abs_err": 0.0})


@pytest.fixture
def transform_model() -> PortableModel:
    """dataframe input a: float64[N], city: string[N] -> transformed[N, 2] = [2a, city~syd]."""
    onnx_bytes = make_model(
        [
            helper.make_node("Mul", ["a", "two"], ["a2"]),
            helper.make_node("RegexFullMatch", ["city"], ["is_syd"], pattern="syd.*"),
            helper.make_node("Cast", ["is_syd"], ["syd"], to=TensorProto.DOUBLE),
            helper.make_node("Unsqueeze", ["a2", "axis1"], ["a2c"]),
            helper.make_node("Unsqueeze", ["syd", "axis1"], ["sydc"]),
            helper.make_node("Concat", ["a2c", "sydc"], ["transformed"], axis=1),
        ],
        [_vi("a", TensorProto.DOUBLE, ["N"]), _vi("city", TensorProto.STRING, ["N"])],
        [_vi("transformed", TensorProto.DOUBLE, ["N", 2])],
        {"two": np.array(2.0), "axis1": np.array([1], dtype=np.int64)},
    )
    manifest = BundleManifest(
        input_schema=InputSchema(
            columns=(
                ColumnSchema("a", DType.FLOAT64),
                ColumnSchema("city", DType.STRING, nullable=False),
            ),
            kind="dataframe",
        ),
        output_schema=OutputSchema(
            names=("a_doubled", "city_is_syd"), dtype=DType.FLOAT64, shape=("N", 2)
        ),
        task="transform",
    )
    return PortableModel(onnx_bytes, manifest)


@pytest.fixture
def classifier_model() -> PortableModel:
    """ndarray X[N, 2] -> probabilities = [1 - p, p], p = sigmoid(X @ W + B); label = argmax."""
    onnx_bytes = make_model(
        [
            helper.make_node("MatMul", ["X", "W"], ["xw"]),
            helper.make_node("Add", ["xw", "B"], ["z"]),
            helper.make_node("Sigmoid", ["z"], ["p"]),
            helper.make_node("Sub", ["one", "p"], ["q"]),
            helper.make_node("Concat", ["q", "p"], ["probabilities"], axis=1),
            helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
        ],
        [_vi("X", TensorProto.DOUBLE, ["N", 2])],
        [
            _vi("label", TensorProto.INT64, ["N"]),
            _vi("probabilities", TensorProto.DOUBLE, ["N", 2]),
        ],
        {"W": W, "B": B, "one": np.array(1.0)},
    )
    manifest = BundleManifest(
        input_schema=InputSchema(
            columns=(ColumnSchema("x0", DType.FLOAT64), ColumnSchema("x1", DType.FLOAT64)),
            kind="ndarray",
        ),
        output_schema=OutputSchema(names=("label",), dtype=DType.INT64, shape=("N",)),
        task="classification",
        classes=(0, 1),
    )
    return PortableModel(onnx_bytes, manifest)


@pytest.fixture
def integer_model() -> PortableModel:
    """dataframe n: int64, k: int32, flag: bool -> transformed[N, 3] int64 (exact identity)."""
    onnx_bytes = make_model(
        [
            helper.make_node("Cast", ["k"], ["k64"], to=TensorProto.INT64),
            helper.make_node("Cast", ["flag"], ["flag64"], to=TensorProto.INT64),
            *(
                helper.make_node("Unsqueeze", [name, "axis1"], [f"{name}c"])
                for name in ("n", "k64", "flag64")
            ),
            helper.make_node("Concat", ["nc", "k64c", "flag64c"], ["transformed"], axis=1),
        ],
        [
            _vi("n", TensorProto.INT64, ["N"]),
            _vi("k", TensorProto.INT32, ["N"]),
            _vi("flag", TensorProto.BOOL, ["N"]),
        ],
        [_vi("transformed", TensorProto.INT64, ["N", 3])],
        {"axis1": np.array([1], dtype=np.int64)},
    )
    manifest = BundleManifest(
        input_schema=InputSchema(
            columns=(
                ColumnSchema("n", DType.INT64),
                ColumnSchema("k", DType.INT32),
                ColumnSchema("flag", DType.BOOL),
            ),
            kind="dataframe",
        ),
        output_schema=OutputSchema(names=("n", "k", "flag"), dtype=DType.INT64, shape=("N", 3)),
        task="transform",
    )
    return PortableModel(onnx_bytes, manifest)


@pytest.fixture
def string_label_model() -> PortableModel:
    """The classifier graph with ArgMax mapped to string labels by ai.onnx.ml LabelEncoder."""
    onnx_bytes = make_model(
        [
            helper.make_node("MatMul", ["X", "W"], ["xw"]),
            helper.make_node("Add", ["xw", "B"], ["z"]),
            helper.make_node("Sigmoid", ["z"], ["p"]),
            helper.make_node("Sub", ["one", "p"], ["q"]),
            helper.make_node("Concat", ["q", "p"], ["probabilities"], axis=1),
            helper.make_node("ArgMax", ["probabilities"], ["index"], axis=1, keepdims=0),
            helper.make_node(
                "LabelEncoder",
                ["index"],
                ["label"],
                domain="ai.onnx.ml",
                keys_int64s=[0, 1],
                values_strings=["cheap", "dear"],
                default_string="",
            ),
        ],
        [_vi("X", TensorProto.DOUBLE, ["N", 2])],
        [
            _vi("label", TensorProto.STRING, ["N"]),
            _vi("probabilities", TensorProto.DOUBLE, ["N", 2]),
        ],
        {"W": W, "B": B, "one": np.array(1.0)},
    )
    manifest = BundleManifest(
        input_schema=InputSchema(
            columns=(ColumnSchema("x0", DType.FLOAT64), ColumnSchema("x1", DType.FLOAT64)),
            kind="ndarray",
        ),
        output_schema=OutputSchema(names=("label",), dtype=DType.STRING, shape=("N",)),
        task="classification",
        classes=("cheap", "dear"),
    )
    return PortableModel(onnx_bytes, manifest)
