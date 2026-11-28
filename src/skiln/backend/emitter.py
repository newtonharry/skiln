"""Serialize a legalized ``IRGraph`` to ONNX with raw ``onnx.helper`` (ADR 0001).

Output is byte-for-byte deterministic: names come from the IR, initializers keep their
insertion order, ``ir_version`` and opset imports are explicit. Every model is checked
with strict shape inference and ``onnx.checker.check_model(full_check=True)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper

from skiln._version import __version__
from skiln.backend.legalizer import ML_DOMAIN, ONNX_DTYPE
from skiln.ir.graph import IRGraph, IRNode, Value

IR_VERSION = 10
OPSET_ONNX = 21
OPSET_ML = 5


class EmitError(RuntimeError):
    """The emitted model failed ONNX shape inference or the checker (a compiler bug)."""


def emit(graph: IRGraph) -> tuple[bytes, dict[str, int]]:
    """ONNX model bytes plus the opset imports actually used (for the manifest)."""
    renames, identities = _output_names(graph)

    def name(value: Value) -> str:
        return renames.get(value.name, value.name)

    nodes = [_node(i, node, name) for i, node in enumerate(graph.nodes)]
    nodes += [
        helper.make_node("Identity", [value.name], [out], name=f"output/{out}")
        for out, value in identities
    ]
    uses_ml = any(n.domain == ML_DOMAIN for n in graph.nodes)
    opsets = {"ai.onnx": OPSET_ONNX, **({"ai.onnx.ml": OPSET_ML} if uses_ml else {})}
    onnx_graph = helper.make_graph(
        nodes,
        "skiln",
        [_value_info(v.name, v) for v in graph.inputs],
        [_value_info(out, value) for out, value in graph.outputs.items()],
        initializer=[numpy_helper.from_array(arr, n) for n, arr in graph.constants.items()],
    )
    model = helper.make_model(
        onnx_graph,
        opset_imports=[
            helper.make_opsetid("" if domain == "ai.onnx" else domain, version)
            for domain, version in opsets.items()
        ],
        ir_version=IR_VERSION,
        producer_name="skiln",
        producer_version=__version__,
    )
    try:
        onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        raise EmitError(f"emitted ONNX model is invalid: {exc}") from exc
    return model.SerializeToString(), opsets


def _output_names(graph: IRGraph) -> tuple[dict[str, str], list[tuple[str, Value]]]:
    """Rename node outputs to graph output names; inputs/constants/shared values need Identity."""
    produced = {v.name for node in graph.nodes for v in node.outputs}
    renames: dict[str, str] = {}
    identities: list[tuple[str, Value]] = []
    for out, value in graph.outputs.items():
        if value.name in produced and value.name not in renames:
            renames[value.name] = out
        else:
            identities.append((out, value))
    # Identity nodes read the value under its (possibly renamed) name.
    identities = [
        (out, Value(renames.get(v.name, v.name), v.dtype, v.shape)) for out, v in identities
    ]
    return renames, identities


def _node(index: int, node: IRNode, name: Any) -> onnx.NodeProto:
    where = "/".join(node.provenance.step_path) or "root"
    return helper.make_node(
        node.op,
        [name(v) if v.name else "" for v in node.inputs],
        [name(v) for v in node.outputs],
        name=f"{where}/{node.op}_{index}",
        domain=node.domain,
        **{key: _attr(value) for key, value in node.attrs.items()},
    )


def _attr(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return numpy_helper.from_array(value)
    return value


def _value_info(name: str, value: Value) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, ONNX_DTYPE[value.dtype], list(value.shape))
