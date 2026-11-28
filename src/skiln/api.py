"""Public entry points: ``export``, ``check`` and ``load``.

Keep this module import-light: ``import skiln`` must not pull in scikit-learn, polars or
onnx, because serving code imports ``skiln`` to call ``skiln.load``. Compiler imports go
inside ``export``/``check``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Literal

from skiln.ir.diagnostics import PortabilityReport
from skiln.ir.types import Precision, TargetTier
from skiln.runtime.model import PortableModel, load_bundle

VerifyMode = Literal["adversarial", "sample", "none"]


def export(
    pipeline: Any,
    sample: Any,
    *,
    target: TargetTier = "onnx-strict",
    precision: Precision = "float64",
    verify: VerifyMode = "adversarial",
    atol: float = 1e-5,
    rtol: float = 1e-5,
    to: str | os.PathLike[str] | None = None,
) -> PortableModel:
    """Compile a fitted pipeline to a verified ``PortableModel``; save it to ``to`` if given.

    Raises ``PortabilityError`` (carrying the report) if any step cannot be compiled to
    ``target`` or fails parity within ``atol``/``rtol``.
    """
    raise NotImplementedError("Implemented in Milestone 1")


def check(
    pipeline: Any,
    sample: Any,
    *,
    target: TargetTier = "onnx-strict",
    precision: Precision = "float64",
    verify: VerifyMode = "adversarial",
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> PortabilityReport:
    """Report whether ``pipeline`` can be exported to ``target`` without exporting it."""
    raise NotImplementedError("Implemented in Milestone 1")


def load(
    path: str | os.PathLike[str], *, providers: Sequence[str] = ("CPUExecutionProvider",)
) -> PortableModel:
    """Load a saved bundle after verifying its manifest and artifact hashes.

    ``providers`` are the ONNX Runtime execution providers for the inference session.
    """
    return load_bundle(path, providers=providers)
