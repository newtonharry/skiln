"""Parity verification: the compiled graph against the source pipeline on real rows.

Continuous outputs (regression, ``predict_proba``, continuous ``transform`` columns) must
have NaN/inf in exactly the same cells and agree elsewhere within ``atol + rtol * |ref|``.
Discrete outputs (class labels, one-hot / ordinal / missing-flag columns) must match
exactly, NaN included.

Milestone 1 checks the sample batch plus the first row on its own (``N = 1``); the
adversarial fuzzer and row shrinker extend ``verify="adversarial"`` in Milestone 2.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.schema import is_pandas, is_polars
from skiln.ir.types import Provenance
from skiln.runtime.model import PortableModel


@dataclass(frozen=True)
class Check:
    """One output compared on one batch."""

    name: str
    n_rows: int
    passed: bool
    max_abs_err: float
    max_rel_err: float
    mismatched_rows: tuple[int, ...]
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_rows": self.n_rows,
            "passed": self.passed,
            "max_abs_err": _json_float(self.max_abs_err),
            "max_rel_err": _json_float(self.max_rel_err),
            "n_mismatched_rows": len(self.mismatched_rows),
            "detail": self.detail,
        }


def _json_float(x: float) -> float | str:
    return float(x) if math.isfinite(x) else repr(float(x))


def head(sample: Any, n: int) -> Any:
    """The first ``n`` rows of a numpy array, pandas or polars DataFrame."""
    if is_pandas(sample):
        return sample.iloc[:n]
    if is_polars(sample):
        return sample.head(n)
    return sample[:n]


def _dense(x: Any) -> np.ndarray[Any, Any]:
    if hasattr(x, "toarray"):
        x = x.toarray()
    if hasattr(x, "to_numpy"):
        x = x.to_numpy()
    return np.asarray(x)


def compare(
    name: str,
    expected: Any,
    actual: Any,
    discrete: Sequence[bool] | bool,
    atol: float,
    rtol: float,
) -> Check:
    exp, act = _dense(expected), _dense(actual)
    n = int(exp.shape[0]) if exp.ndim else 1
    if exp.shape != act.shape:
        return Check(
            name, n, False, math.inf, math.inf, tuple(range(n)), f"shape {act.shape} != {exp.shape}"
        )
    if exp.ndim == 1:
        exp, act = exp[:, None], act[:, None]
    flags = np.broadcast_to(np.asarray(discrete, dtype=bool), (exp.shape[1],))
    bad = np.zeros(exp.shape, dtype=bool)
    max_abs = max_rel = 0.0
    if flags.any():
        e, a = exp[:, flags], act[:, flags]
        if e.dtype.kind == "f" and a.dtype.kind == "f":  # float64 holds every float32 exactly
            e, a = e.astype(np.float64), a.astype(np.float64)
            bad[:, flags] = ~((e == a) | (np.isnan(e) & np.isnan(a)))
        else:  # Python ==: exact for ints beyond 2**53 and mixed int/float, strings
            both_nan = _nan_mask(e) & _nan_mask(a)
            bad[:, flags] = (e.astype(object) != a.astype(object)) & ~both_nan
    cont = ~flags
    if cont.any():
        e = exp[:, cont].astype(np.float64)
        a = act[:, cont].astype(np.float64)
        same_special = (np.isnan(e) & np.isnan(a)) | (np.isinf(e) & (e == a))
        finite = np.isfinite(e) & np.isfinite(a)
        with np.errstate(invalid="ignore", over="ignore"):
            err = np.where(finite, np.abs(a - e), 0.0)
            rel = np.where(finite & (e != 0), err / np.abs(np.where(e == 0, 1, e)), 0.0)
        bad[:, cont] = ~(same_special | (finite & (err <= atol + rtol * np.abs(e))))
        max_abs = float(err.max(initial=0.0))
        max_rel = float(rel.max(initial=0.0))
        if (~finite & ~same_special).any():
            max_abs = max_rel = math.inf
    rows = tuple(int(r) for r in np.flatnonzero(bad.any(axis=1)))
    return Check(name, n, not rows, max_abs, max_rel, rows)


def _nan_mask(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if arr.dtype.kind == "f":
        return np.isnan(arr)
    if arr.dtype.kind == "O":
        flat = [isinstance(v, float | np.floating) and math.isnan(v) for v in arr.ravel()]
        return np.array(flat, dtype=bool).reshape(arr.shape)
    return np.zeros(arr.shape, dtype=bool)


def _outputs(
    task: str, hard_proba: bool
) -> list[tuple[str, Callable[[Any, Any], Any], Callable[[PortableModel, Any], Any]]]:
    if task == "transform":
        return [("transform", lambda p, x: p.transform(x), lambda m, x: m.transform(x))]
    out = [("predict", lambda p, x: p.predict(x), lambda m, x: m.predict(x))]
    if task == "classification" and not hard_proba:
        out.append(
            ("predict_proba", lambda p, x: p.predict_proba(x), lambda m, x: m.predict_proba(x))
        )
    return out


def verify(
    pipeline: Any,
    model: PortableModel,
    sample: Any,
    *,
    transform_discrete: Sequence[bool],
    hard_proba: bool,
    mode: str,
    atol: float,
    rtol: float,
) -> tuple[dict[str, Any], list[Diagnostic]]:
    """Run every parity check; returns the JSON-safe report and SKL007 diagnostics."""
    task = model.manifest.task
    schema = model.manifest.input_schema
    if schema.kind == "dataframe":  # extra / reordered columns, as infer_schema accepts them
        cols = list(schema.names)
        sample = sample[cols] if is_pandas(sample) else sample.select(cols)
    checks: list[Check] = []
    diagnostics: list[Diagnostic] = []
    batches = [("sample", sample), ("single_row", head(sample, 1))]
    for batch_name, batch in batches:
        for output, run_ref, run_model in _outputs(task, hard_proba):
            discrete: Sequence[bool] | bool = (
                transform_discrete
                if task == "transform"
                else output == "predict" and task == "classification"
            )
            name = f"{batch_name}.{output}"
            try:
                expected = run_ref(pipeline, batch)
            except Exception as exc:
                diagnostics.append(_crashed(name, "the source pipeline", exc))
                continue
            try:
                actual = run_model(model, batch)
            except Exception as exc:
                diagnostics.append(_crashed(name, "the compiled model", exc))
                continue
            check = compare(name, expected, actual, discrete, atol, rtol)
            checks.append(check)
            if not check.passed:
                diagnostics.append(_failure(check, batch, atol, rtol))
    passed = all(c.passed for c in checks) and not diagnostics
    report = {
        "mode": mode,
        "batches": {name: int(_n_rows(batch)) for name, batch in batches},
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
        "checks": [c.to_dict() for c in checks],
    }
    return report, diagnostics


def _n_rows(batch: Any) -> int:
    return int(batch.shape[0])


def _crashed(name: str, who: str, exc: Exception) -> Diagnostic:
    return Diagnostic(
        DiagnosticCode.PARITY_FAILURE,
        Severity.ERROR,
        f"{name}: {who} raised {type(exc).__name__}: {exc}",
        Provenance((), "pipeline"),
        "pass a sample the fitted pipeline accepts",
    )


def _failure(check: Check, batch: Any, atol: float, rtol: float) -> Diagnostic:
    row = check.mismatched_rows[0] if check.mismatched_rows else 0
    detail = check.detail or (
        f"{len(check.mismatched_rows)} of {check.n_rows} row(s) differ "
        f"(max abs err {check.max_abs_err:.3g}, max rel err {check.max_rel_err:.3g}; "
        f"atol={atol:g}, rtol={rtol:g})"
    )
    return Diagnostic(
        DiagnosticCode.PARITY_FAILURE,
        Severity.ERROR,
        f"{check.name} differs from the source pipeline: {detail}",
        Provenance((), "pipeline"),
        "export with precision='float64'. If a tree model follows a transcendental function "
        "(np.sin, np.log, ...) of discrete values, it may split on last-bit differences no "
        "ONNX kernel reproduces: round that feature before the model. Otherwise report a "
        "skiln bug with this counterexample.",
        counterexample=_row(batch, row),
    )


def _row(batch: Any, i: int) -> dict[str, Any]:
    if is_pandas(batch):
        return {str(k): _scalar(v) for k, v in batch.iloc[i].items()}
    if is_polars(batch):
        return {str(k): _scalar(v) for k, v in batch.row(i, named=True).items()}
    arr = np.asarray(batch)
    return {f"x{j}": _scalar(v) for j, v in enumerate(arr[i])}


def _scalar(v: Any) -> Any:
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    return v if isinstance(v, int | float | str | bool) or v is None else repr(v)
