"""Public entry points: ``export``, ``check`` and ``load``.

Keep this module import-light: ``import skiln`` must not pull in scikit-learn, polars or
onnx, because serving code imports ``skiln`` to call ``skiln.load``. Compiler imports go
inside ``export``/``check``.
"""

from __future__ import annotations

import math
import numbers
import os
from collections.abc import Sequence
from typing import Any, Literal

from skiln.ir.diagnostics import PortabilityReport
from skiln.ir.types import PRECISIONS, TARGET_TIERS, Precision, TargetTier
from skiln.runtime.model import PortableModel, load_bundle

VerifyMode = Literal["adversarial", "sample", "none"]
VERIFY_MODES: tuple[VerifyMode, ...] = ("adversarial", "sample", "none")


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

    ``sample`` is representative input (numpy array, pandas or polars DataFrame): it fixes
    the input schema and is the parity-check data. ``verify="adversarial"`` also checks a
    single row and deterministic fuzzed probe rows derived from ``sample`` and the fitted
    pipeline; ``"sample"`` checks the sample and a single row; ``"none"`` skips parity.
    Raises ``PortabilityError`` (carrying the report) if any step cannot be compiled to
    ``target`` or the compiled model differs from ``pipeline`` beyond ``atol``/``rtol``;
    an unverified broken model is never returned (unless ``verify="none"``).
    """
    from skiln.compiler import compile_pipeline

    _check_args(target, precision, verify)
    atol, rtol = _tolerance("atol", atol), _tolerance("rtol", rtol)
    compiled = compile_pipeline(
        pipeline, sample, target=target, precision=precision, verify=verify, atol=atol, rtol=rtol
    )
    compiled.report.raise_for_errors()
    assert compiled.model is not None
    if to is not None:
        compiled.model.save(to)
    return compiled.model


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
    """Report whether ``pipeline`` can be exported to ``target`` without exporting it.

    Never raises for portability problems: each one is a ``Diagnostic`` with the step it
    came from and a fix hint. With ``verify != "none"`` the compiled graph is also
    parity-checked (see ``export``); a parity failure (``SKL007``) carries a one-row
    counterexample, its trigger columns and the first pipeline step that diverges.
    """
    from skiln.compiler import compile_pipeline

    _check_args(target, precision, verify)
    atol, rtol = _tolerance("atol", atol), _tolerance("rtol", rtol)
    return compile_pipeline(
        pipeline, sample, target=target, precision=precision, verify=verify, atol=atol, rtol=rtol
    ).report


def _check_args(target: str, precision: str, verify: str) -> None:
    if target not in TARGET_TIERS:
        raise ValueError(f"target must be one of {list(TARGET_TIERS)}, got {target!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, got {precision!r}")
    if verify not in VERIFY_MODES:
        raise ValueError(f"verify must be one of {list(VERIFY_MODES)}, got {verify!r}")


def _tolerance(name: str, value: Any) -> float:
    """``value`` as a finite float >= 0 (the parity report must stay strict JSON)."""
    real = isinstance(value, numbers.Real) and not isinstance(value, bool)
    try:
        number = float(value) if real else math.nan  # 10**400 overflows float()
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return number


def load(
    path: str | os.PathLike[str], *, providers: Sequence[str] = ("CPUExecutionProvider",)
) -> PortableModel:
    """Load a saved bundle after verifying its manifest and artifact hashes.

    ``providers`` are the ONNX Runtime execution providers for the inference session.
    """
    return load_bundle(path, providers=providers)
