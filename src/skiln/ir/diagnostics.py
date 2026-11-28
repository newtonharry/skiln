"""Diagnostics and the portability report returned by ``skiln.check``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from skiln.ir.types import Precision, Provenance, TargetTier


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


@dataclass(frozen=True)
class Diagnostic:
    code: DiagnosticCode
    severity: Severity
    message: str
    provenance: Provenance | None = None
    fix_hint: str | None = None
    counterexample: dict[str, Any] | None = None
    """One input row (column -> value) that reproduces the problem."""

    def format(self) -> str:
        label = self.severity.value.upper()
        lines = [f"{label:<8}{self.code.value} {self.message}"]
        indent = " " * 8
        if self.provenance is not None:
            lines.append(f"{indent}at: {self.provenance.format()}")
        if self.fix_hint:
            lines.append(f"{indent}fix: {self.fix_hint}")
        if self.counterexample is not None:
            row = json.dumps(self.counterexample, sort_keys=True, default=repr)
            lines.append(f"{indent}counterexample: {row}")
        return "\n".join(lines)


@dataclass(frozen=True)
class PortabilityReport:
    target: TargetTier
    diagnostics: tuple[Diagnostic, ...] = ()
    precision: Precision = "float64"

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
