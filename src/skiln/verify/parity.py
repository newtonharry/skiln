"""Parity verification: the compiled graph against the source pipeline on real rows.

Continuous outputs (regression, ``predict_proba``, continuous ``transform`` columns) must
have NaN/inf in exactly the same cells and agree elsewhere within ``atol + rtol * |ref|``.
Discrete outputs (class labels, one-hot / ordinal / missing-flag columns) must match
exactly, NaN included.

Batches by mode:

- ``"sample"``: the sample, then its first row alone (``N = 1``);
- ``"adversarial"`` (default): those two plus the fuzzer's probe rows (``fuzz.py``)
  restricted to rows the source pipeline accepts, and odd-sized slices of them
  (``N = 3``, ``N = 7``).

Any mismatch becomes one ``SKL007`` diagnostic whose counterexample the shrinker
(``shrink.py``) reduces to one row, the columns that trigger it and, for a ``Pipeline``,
the first step that diverges.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.schema import is_pandas, is_polars
from skiln.ir.types import InputSchema, Provenance
from skiln.runtime.model import PortableModel
from skiln.verify.batch import head, n_rows, take
from skiln.verify.fuzz import generate, in_domain, quiet

NEAR_TIE = 1e-7
"""Rows whose top-2 source probabilities are this close are reported as near ties."""
ODD_BATCHES = (3, 7)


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
    near_tie_rows: tuple[int, ...] = ()

    @property
    def exact_match(self) -> bool:
        return self.passed and self.max_abs_err == 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_rows": self.n_rows,
            "passed": self.passed,
            "exact_match": self.exact_match,
            "max_abs_error": _json_float(self.max_abs_err),
            "max_rel_error": _json_float(self.max_rel_err),
            "n_mismatched_rows": len(self.mismatched_rows),
            "near_tie_rows": len(self.near_tie_rows),
            "detail": self.detail,
        }


def nan_as_null(df: Any) -> Any:
    """A Polars frame with NaN in float columns replaced by null.

    The serving runtime cannot tell NaN from null in a float column (both arrive as NaN),
    and compiled Polars steps read a missing float as null; verification checks what
    serving will see.
    """
    import importlib

    pl = importlib.import_module("polars")
    floats = [n for n, d in df.schema.items() if d in (pl.Float64, pl.Float32)]
    return df.with_columns(pl.col(floats).fill_nan(None)) if floats else df


def _json_float(x: float) -> float | str:
    return float(x) if math.isfinite(x) else repr(float(x))


def _dense(x: Any) -> np.ndarray[Any, Any]:
    if hasattr(x, "collect") and not hasattr(x, "to_numpy"):  # a Polars LazyFrame
        x = x.collect()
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
            wrong = ~((e == a) | (np.isnan(e) & np.isnan(a)))
            bad[:, flags] = wrong
            if wrong.any():
                with np.errstate(invalid="ignore"):
                    diff = np.nan_to_num(np.abs(a - e)[wrong], nan=math.inf)
                    scale = np.abs(np.where(e[wrong] == 0, 1.0, e[wrong]))
                max_abs = float(diff.max())
                max_rel = float(np.nan_to_num(diff / scale, nan=math.inf).max())
        else:  # Python ==: exact for ints beyond 2**53 and mixed int/float, strings
            both_nan = _nan_mask(e) & _nan_mask(a)
            bad[:, flags] = (e.astype(object) != a.astype(object)) & ~both_nan
            if bad[:, flags].any():
                max_abs = max_rel = math.inf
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
        max_abs = max(max_abs, float(err.max(initial=0.0)))
        max_rel = max(max_rel, float(rel.max(initial=0.0)))
        if (~finite & ~same_special).any():
            max_abs = max_rel = math.inf
    rows = tuple(int(r) for r in np.flatnonzero(bad.any(axis=1)))
    return Check(name, n, not rows, max_abs, max_rel, rows)


def _nan_mask(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if arr.dtype.kind == "f":
        return np.isnan(arr)
    if arr.dtype.kind == "O":  # None: a Polars null in an object column
        flat = [
            v is None or (isinstance(v, float | np.floating) and math.isnan(v)) for v in arr.ravel()
        ]
        return np.array(flat, dtype=bool).reshape(arr.shape)
    return np.zeros(arr.shape, dtype=bool)


def near_ties(proba: Any) -> tuple[int, ...]:
    """Rows whose two largest probabilities are within ``NEAR_TIE`` of each other."""
    p = _dense(proba).astype(np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        return ()
    top2 = np.sort(p, axis=1)[:, -2:]
    with np.errstate(invalid="ignore"):
        gap = top2[:, 1] - top2[:, 0]
    return tuple(int(r) for r in np.flatnonzero(gap <= NEAR_TIE))


@dataclass(frozen=True)
class Output:
    """One method compared between the source pipeline and the compiled model."""

    name: str
    ref: Callable[[Any, Any], Any]
    run: Callable[[PortableModel, Any], Any]
    discrete: Sequence[bool] | bool


def outputs(task: str, hard_proba: bool, transform_discrete: Sequence[bool]) -> list[Output]:
    if task == "transform":
        return [
            Output(
                "transform", lambda p, x: p.transform(x), lambda m, x: m.transform(x),
                transform_discrete,
            )
        ]  # fmt: skip
    out = [
        Output(
            "predict", lambda p, x: p.predict(x), lambda m, x: m.predict(x),
            task == "classification",
        )
    ]  # fmt: skip
    if task == "classification" and not hard_proba:
        out.append(
            Output(
                "predict_proba", lambda p, x: p.predict_proba(x),
                lambda m, x: m.predict_proba(x), False,
            )
        )  # fmt: skip
    return out


@dataclass(frozen=True)
class Failure:
    check: Check
    batch: Any
    output: Output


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
    schema: InputSchema | None = None,
) -> tuple[dict[str, Any], list[Diagnostic]]:
    """Run every parity check; returns the JSON-safe report and SKL007 diagnostics.

    ``schema`` describes the raw input ``sample`` (default: the graph's input schema).
    A split-auto model feeds its graph the prefix's output, so its raw schema is passed
    here; with none (a raw table skiln cannot describe) only the sample and its first row
    are checked.
    """
    from skiln.verify.shrink import Explanation, crashing_row, explain

    task = model.manifest.task
    opaque = schema is None and model.prefix is not None
    schema = schema or model.manifest.input_schema
    if opaque:
        mode = "sample"
    elif schema.kind == "dataframe":  # extra / reordered columns, as infer_schema accepts them
        cols = list(schema.names)
        sample = sample[cols] if is_pandas(sample) else sample.select(cols)
    if is_polars(sample):
        sample = nan_as_null(sample)
    outs = outputs(task, hard_proba, transform_discrete)
    batches: list[tuple[str, Any]] = [("sample", sample), ("single_row", head(sample, 1))]
    fuzz_generated = fuzz_checked = 0
    fuzz_kinds: dict[str, int] = {}
    white_box_error = None
    if mode == "adversarial":
        fuzz = generate(pipeline, sample, schema, boundary=model.boundary)
        fuzz_generated = fuzz.n_rows
        white_box_error = fuzz.white_box_error

        def run_source(batch: Any) -> None:
            for out in outs:
                out.ref(pipeline, batch)

        kept = in_domain(run_source, fuzz.rows)
        fuzz_checked = len(kept)
        fuzz_kinds = dict(sorted(Counter(fuzz.kinds[i] for i in kept).items()))
        if kept:
            adversarial = take(fuzz.rows, kept)
            batches.append(("adversarial", adversarial))
            for size in ODD_BATCHES:
                if len(kept) >= size:
                    rows = np.linspace(0, len(kept) - 1, size).round().astype(int).tolist()
                    batches.append((f"odd_batch_{size}", take(adversarial, rows)))

    checks: list[Check] = []
    failures: list[Failure] = []
    diagnostics: list[Diagnostic] = []
    for batch_name, batch in batches:
        fuzzed = batch_name not in ("sample", "single_row")
        guard: Callable[[], AbstractContextManager[Any]] = quiet if fuzzed else nullcontext
        ties: tuple[int, ...] = ()
        for out in outs:
            name = f"{batch_name}.{out.name}"
            try:
                with guard():
                    expected = out.ref(pipeline, batch)
            except Exception as exc:
                diagnostics.append(_crashed(name, "the source pipeline", exc))
                continue
            try:
                with guard():
                    actual = out.run(model, batch)
            except Exception as exc:
                row = None if opaque else crashing_row(model, out, batch, schema)
                diagnostics.append(_crashed(name, "the compiled model", exc, row))
                continue
            check = compare(name, expected, actual, out.discrete, atol, rtol)
            if out.name == "predict_proba":
                ties = near_ties(expected)
            checks.append(check)
            if not check.passed:
                failures.append(Failure(check, batch, out))
        if ties:  # predict and predict_proba of a batch share the tie rows
            for i, c in enumerate(checks):
                if c.name.startswith(f"{batch_name}."):
                    checks[i] = dataclasses.replace(c, near_tie_rows=ties)
    if failures:
        explained = (
            Explanation(None, {"note": "the raw input schema is unknown: not shrunk"})
            if opaque
            else explain(failures[0], pipeline, model, sample, atol, rtol, schema)
        )
        diagnostics.append(_failure(failures, explained, atol, rtol))
    passed = all(c.passed for c in checks) and not diagnostics
    if white_box_error is not None:
        diagnostics.append(
            Diagnostic(
                DiagnosticCode.PARITY_FAILURE,
                Severity.WARNING,
                "adversarial verification ran without white-box probes (split thresholds, "
                f"bin edges, categories): harvesting the fitted pipeline failed: {white_box_error}",
                Provenance((), "pipeline"),
                "report a skiln bug with this message; the parity checks that ran still passed "
                "or failed on their own",
            )
        )
    sizes = {name: n_rows(batch) for name, batch in batches}
    report = {
        "mode": mode,
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
        "batches": sizes,
        "rows_checked": sum(sizes.values()),
        "fuzz_rows_generated": fuzz_generated,
        "fuzz_rows_checked": fuzz_checked,
        "fuzz_rows_skipped_domain": fuzz_generated - fuzz_checked,
        "fuzz_probe_kinds": fuzz_kinds,
        "fuzz_white_box_error": white_box_error,
        "near_tie_rows": sum(len(c.near_tie_rows) for c in checks if c.name.endswith("proba")),
        "checks": [c.to_dict() for c in checks],
    }
    return report, diagnostics


_FIX_HINT = (
    "export with precision='float64'. If a tree model follows a transcendental function "
    "(np.sin, np.log, ...) of discrete values, it may split on last-bit differences no "
    "ONNX kernel reproduces: round that feature before the model. Otherwise report a "
    "skiln bug with this counterexample."
)


def _crashed(name: str, who: str, exc: Exception, row: dict[str, Any] | None = None) -> Diagnostic:
    hint = (
        "pass a sample the fitted pipeline accepts"
        if row is None
        else "the compiled model rejects an input the source pipeline accepts; report a "
        "skiln bug with this counterexample"
    )
    return Diagnostic(
        DiagnosticCode.PARITY_FAILURE,
        Severity.ERROR,
        f"{name}: {who} raised {type(exc).__name__}: {exc}",
        Provenance((), "pipeline"),
        hint,
        counterexample=row,
    )


def _failure(failures: list[Failure], explained: Any, atol: float, rtol: float) -> Diagnostic:
    parts = []
    for f in failures:
        c = f.check
        parts.append(
            f"{c.name}: "
            + (
                c.detail
                or f"{len(c.mismatched_rows)} of {c.n_rows} row(s) differ (max abs err "
                f"{c.max_abs_err:.3g}, max rel err {c.max_rel_err:.3g})"
            )
        )
    return Diagnostic(
        DiagnosticCode.PARITY_FAILURE,
        Severity.ERROR,
        f"compiled model differs from the source pipeline (atol={atol:g}, rtol={rtol:g}): "
        + "; ".join(parts),
        explained.provenance or Provenance((), "pipeline"),
        _FIX_HINT,
        counterexample=explained.counterexample,
    )
