"""Diagnostics and the portability report returned by ``skiln.check``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from skiln.ir.types import Precision, Provenance, TargetTier


def json_safe(x: Any) -> Any:
    """``x`` as strict JSON data: a non-finite float becomes its repr (``"nan"``, ``"inf"``,
    ``"-inf"``, as in the parity report) and any other non-JSON value its repr."""
    if isinstance(x, dict):
        return {k if isinstance(k, str) else repr(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [json_safe(v) for v in x]
    if isinstance(x, float):  # numpy float64 too
        return float(x) if math.isfinite(x) else repr(float(x))
    if x is None or isinstance(x, str | bool | int):
        return x
    return repr(x)


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class DiagnosticCode(StrEnum):
    UNSUPPORTED_ESTIMATOR = "SKL001"
    UNSUPPORTED_POLARS_OP = "SKL002"
    BATCH_OP_REJECTED = "SKL003"
    """Row output depends on other rows in the batch (e.g. a column mean at inference)."""
    UDF_REJECTED = "SKL004"
    """Opaque Python callable (``map_elements``, ``FunctionTransformer`` lambda, ...)."""
    INGRESS_REQUIRES_BOUNDARY = "SKL005"
    """Ingress op (string parsing) is only allowed with ``target="onnx-boundary"``."""
    PRECISION_FAILURE = "SKL006"
    PARITY_FAILURE = "SKL007"
    LOOKUP_TABLE_SIZE = "SKL008"
    SCHEMA_ERROR = "SKL009"
    SPLIT_PARTITION = "SKL010"
    """How ``target="split-auto"`` cut the pipeline (or why no cut is portable)."""


@dataclass(frozen=True)
class Diagnostic:
    code: DiagnosticCode
    severity: Severity
    message: str
    provenance: Provenance | None = None
    fix_hint: str | None = None
    counterexample: dict[str, Any] | None = None
    """One input row (column -> value) that reproduces the problem."""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (``skiln check --json``)."""
        return {
            "code": self.code.value,
            "severity": self.severity.value,
            "message": self.message,
            "provenance": None
            if self.provenance is None
            else {
                "step_path": list(self.provenance.step_path),
                "estimator_type": self.provenance.estimator_type,
                "expr_desc": self.provenance.expr_desc,
            },
            "fix_hint": self.fix_hint,
            "counterexample": json_safe(self.counterexample),
        }

    def format(self) -> str:
        label = self.severity.value.upper()
        lines = [f"{label:<8}{self.code.value} {self.message}"]
        indent = " " * 8
        if self.provenance is not None:
            lines.append(f"{indent}at: {self.provenance.format()}")
        if self.fix_hint:
            lines.append(f"{indent}fix: {self.fix_hint}")
        if self.counterexample is not None:
            lines += _format_counterexample(self.counterexample, indent)
        return "\n".join(lines)


def _format_counterexample(cx: dict[str, Any], indent: str) -> list[str]:
    """A flat ``column -> value`` row, or the shrinker's structured counterexample."""

    def dump(x: Any) -> str:
        return json.dumps(x, sort_keys=True, default=repr)

    if "row" not in cx:
        return [f"{indent}counterexample: {dump(cx)}"]
    lines = []
    if cx.get("first_failing_step"):
        lines.append(f"{indent}first failing step: {cx['first_failing_step']}")
    if cx.get("bisection"):
        lines.append(f"{indent}bisection: {cx['bisection']}")
    where = f" ({cx['batch']}.{cx['output']})" if "batch" in cx and "output" in cx else ""
    lines.append(f"{indent}counterexample{where}: 1 row {dump(cx['row'])}")
    if cx.get("trigger_columns") is not None:
        lines.append(f"{indent}trigger columns: {dump(cx['trigger_columns'])}")
    if "expected" in cx:
        err = cx.get("max_abs_error")
        lines.append(
            f"{indent}expected: {dump(cx['expected'])}  actual: {dump(cx['actual'])}"
            + (f"  max abs err: {err}" if err is not None else "")
        )
    if cx.get("reproduces_alone") is False:
        lines.append(f"{indent}(the row only fails inside its batch)")
    return lines


@dataclass(frozen=True)
class PortabilityReport:
    target: TargetTier
    diagnostics: tuple[Diagnostic, ...] = ()
    precision: Precision = "float64"
    details: dict[str, Any] = field(default_factory=dict, compare=False)
    """Structured results beyond diagnostics: ``"boundary"`` (the onnx-boundary steps) and
    ``"split"`` (the split-auto cut point and scorecard)."""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (``skiln check --json``)."""
        return {
            "target": self.target,
            "precision": self.precision,
            "ok": self.ok,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "details": json_safe(self.details),
        }

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity is Severity.WARNING)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise PortabilityError(self)

    def format(self) -> str:
        n_err, n_warn = len(self.errors), len(self.warnings)
        status = "OK" if self.ok else "FAILED"
        head = (
            f"skiln portability report: target={self.target} precision={self.precision}: "
            f"{status} ({n_err} error{'s' * (n_err != 1)}, "
            f"{n_warn} warning{'s' * (n_warn != 1)})"
        )
        order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
        ranked = sorted(self.diagnostics, key=lambda d: order[d.severity])
        body = ["  " + d.format().replace("\n", "\n  ") for d in ranked]
        return "\n".join([head, *body])


class PortabilityError(Exception):
    """Raised when a pipeline cannot be compiled to the requested target."""

    def __init__(self, report: PortabilityReport) -> None:
        super().__init__(report.format())
        self.report = report
