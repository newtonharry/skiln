"""Compile side of ``target="onnx-boundary"``: the ingress chains lifted out of the graph.

The Polars reader tracks, for every string/datetime column that is a pure function of
one raw input column, the chain of boundary ops computing it (``Ingress``). When it meets
an op ONNX cannot express (``str.slice``, ``str.replace``, ``str.len_chars``, an
arbitrary-format ``str.strptime``, a non-UTC time zone, ...), it lifts the whole chain:
``BoundaryBuilder.lift`` declares one extra graph input fed by ``boundary.json`` and the
rest of the step keeps compiling to ONNX on top of it. A later boundary op extends the
chain (the earlier input then goes dead and is dropped by ``finalize``), so each
surviving input is a maximal ingress chain.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.graph import IRGraph, Value
from skiln.ir.types import ColumnSchema, DType, Provenance, parse_temporal
from skiln.runtime.boundary import Boundary, BoundaryOutput, VType, check_op

BOUNDARY_PREFIX = "skiln:boundary/"
"""Graph input names of boundary outputs (input columns may not start with ``skiln:``)."""


@dataclass(frozen=True)
class Ingress:
    """A column computed from raw input ``source`` by boundary ``ops`` (in order)."""

    source: str
    source_type: VType
    ops: tuple[dict[str, Any], ...] = ()

    def then(self, op: dict[str, Any]) -> Ingress:
        return Ingress(self.source, self.source_type, (*self.ops, op))

    @property
    def vtype(self) -> VType:
        """The value type the chain produces (``BoundaryError`` if it does not type-check)."""
        vtype = self.source_type
        for op in self.ops:
            vtype = check_op(op, vtype)
        return vtype


def source_ingress(col: ColumnSchema) -> Ingress | None:
    """The empty chain on a raw string or datetime input column (None for other columns)."""
    if col.dtype is DType.STRING:
        return Ingress(col.name, VType("string"))
    if col.temporal == "date":
        return Ingress(col.name, VType("date"))
    if col.temporal is not None:
        unit, tz = parse_temporal(col.temporal)
        return Ingress(col.name, VType("datetime", unit, tz))
    return None


@dataclass
class BoundaryBuilder:
    """Boundary outputs declared while compiling one pipeline."""

    graph: IRGraph
    _lifted: dict[str, tuple[BoundaryOutput, Value, Provenance]] = field(default_factory=dict)

    def lift(self, ingress: Ingress, provenance: Provenance) -> tuple[Value, VType]:
        """The graph input computing ``ingress`` (shared by identical chains)."""
        vtype = ingress.vtype
        key = json.dumps([ingress.source, list(ingress.ops)], sort_keys=True)
        if key not in self._lifted:
            name = f"{BOUNDARY_PREFIX}{len(self._lifted)}"
            dtype = DType.STRING if vtype.kind == "string" else DType.INT64
            value = self.graph.input(name, dtype, ("N",))
            out = BoundaryOutput(name, ingress.source, ingress.ops, vtype)
            self._lifted[key] = (out, value, provenance)
        out, value, _ = self._lifted[key]
        return value, out.vtype

    def finalize(
        self, live_inputs: set[str], sources: dict[str, VType]
    ) -> tuple[Boundary | None, list[Diagnostic]]:
        """The boundary of the outputs the final graph still reads, and one INFO
        diagnostic per step (what ``skiln.check`` reports)."""
        kept = [(o, p) for o, _, p in self._lifted.values() if o.name in live_inputs]
        if not kept:
            return None, []
        inputs = {o.source: sources[o.source] for o, _ in kept}
        boundary = Boundary(inputs, [o for o, _ in kept])
        diagnostics = [
            Diagnostic(
                DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
                Severity.INFO,
                f"boundary step: column {o.source!r} -> "
                + " -> ".join(describe(op) for op in o.ops)
                + f" runs before the ONNX graph (boundary.json) and feeds graph input {o.name!r}",
                provenance,
            )
            for o, provenance in kept
        ]
        return boundary, diagnostics


def describe(op: dict[str, Any]) -> str:
    """``slice(offset=0, length=3)``: one op as text."""
    params = ", ".join(f"{k}={v!r}" for k, v in op.items() if k != "op")
    return f"{op['op']}({params})"


def summary(boundary: Boundary) -> dict[str, Any]:
    """The manifest's ``metadata.boundary`` (the full spec is ``boundary.json``)."""
    from skiln.runtime.boundary import BOUNDARY_VERSION

    return {
        "version": BOUNDARY_VERSION,
        "outputs": [
            {
                "name": o.name,
                "source": o.source,
                "type": o.vtype.kind,
                "ops": [str(op["op"]) for op in o.ops],
            }
            for o in boundary.outputs
        ],
    }
