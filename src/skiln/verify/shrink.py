"""Reduce a parity failure to something a human can act on.

1. **One row.** Pick a mismatched row that still fails on its own (``N = 1``).
2. **Trigger columns.** Starting from that row, put back the values of a passing sample
   row one column at a time, keeping every replacement that still fails. The columns
   left differing are the ones that trigger the divergence.
3. **First failing step.** For a ``Pipeline`` (also inside a
   ``TransformedTargetRegressor``), bisect over prefixes ``pipe[:k]``: recompile each
   prefix without verification and compare its ``transform`` with scikit-learn's on the
   row. A prefix that cannot be compiled on its own (e.g. it outputs strings) is
   skipped; if that leaves a range of steps, each step in the range is compiled alone
   on scikit-learn's own intermediate data, and the first one that diverges is blamed.
   A step is never blamed if it matches on scikit-learn's exact input: then the
   divergence is sub-tolerance drift upstream that the step crossed or amplified.

Nothing here raises: when a stage cannot run, the counterexample keeps what is known.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skiln.ir.schema import is_pandas, is_polars
from skiln.ir.types import InputSchema, Precision, Provenance, TargetTier
from skiln.runtime.model import PortableModel
from skiln.verify.batch import (
    build,
    cells,
    json_scalar,
    json_values,
    n_rows,
    row_dict,
    take,
)
from skiln.verify.fuzz import quiet, rejects
from skiln.verify.parity import Check, Failure, Output, compare, outputs

MAX_CANDIDATE_ROWS = 5
MAX_BASELINE_ROWS = 8


@dataclass(frozen=True)
class Explanation:
    provenance: Provenance | None
    counterexample: dict[str, Any]


def crashing_row(
    model: PortableModel, output: Output, batch: Any, schema: InputSchema
) -> dict[str, Any] | None:
    """The first row on which the compiled model raises by itself, if any."""
    for i in range(n_rows(batch)):
        try:
            with quiet():
                output.run(model, take(batch, [i]))
        except Exception:
            return row_dict(batch, schema, i)
    return None


class _Judge:
    """Runs one output on one-row batches of both sides."""

    def __init__(
        self, pipeline: Any, model: PortableModel, output: Output, atol: float, rtol: float
    ):
        self.pipeline, self.model, self.output = pipeline, model, output
        self.atol, self.rtol = atol, rtol

    def check(self, row: Any) -> tuple[Check, Any, Any] | None:
        """``None`` if the source pipeline rejects ``row`` (outside its domain)."""
        try:
            with quiet():
                expected = self.output.ref(self.pipeline, row)
        except Exception as exc:
            if not rejects(exc):
                raise
            return None
        try:
            with quiet():
                actual = self.output.run(self.model, row)
        except Exception as exc:
            crashed = Check(self.output.name, 1, False, np.inf, np.inf, (0,), repr(exc))
            return crashed, expected, f"raised {type(exc).__name__}"
        out = self.output
        check = compare(out.name, expected, actual, out.discrete, self.atol, self.rtol)
        return check, expected, actual

    def fails(self, row: Any) -> bool:
        result = self.check(row)
        return result is not None and not result[0].passed


def explain(
    failure: Failure,
    pipeline: Any,
    model: PortableModel,
    sample: Any,
    atol: float,
    rtol: float,
    schema: InputSchema | None = None,
) -> Explanation:
    """The shrunk one-row counterexample and the first diverging step for ``failure``
    (``schema``: of the raw input, default the graph's)."""
    schema = schema or model.manifest.input_schema
    judge = _Judge(pipeline, model, failure.output, atol, rtol)
    batch, check = failure.batch, failure.check
    candidates = list(check.mismatched_rows[:MAX_CANDIDATE_ROWS]) or [0]
    picked = next((r for r in candidates if judge.fails(take(batch, [r]))), None)
    counterexample: dict[str, Any] = {
        "batch": check.name.split(".")[0],
        "output": failure.output.name,
    }
    if picked is None:  # the rows only fail together with the rest of the batch
        counterexample |= {
            "row": row_dict(batch, schema, candidates[0]),
            "reproduces_alone": False,
            "trigger_columns": list(schema.names),
            "first_failing_step": None,
        }
        return Explanation(None, counterexample)

    minimal, trigger = _minimize(judge, sample, schema, cells(batch, schema, picked))
    row, _ = build(sample, schema, [minimal])
    result = judge.check(row)
    assert result is not None  # _minimize only keeps rows the source accepts
    final, expected, actual = result
    provenance, step_note = _first_failing_step(pipeline, model, row, sample, atol, rtol)
    counterexample |= {
        "row": row_dict(row, schema, 0),
        "trigger_columns": trigger,
        "expected": json_values(_first(expected)),
        "actual": json_values(_first(actual)) if not isinstance(actual, str) else actual,
        "max_abs_error": json_scalar(float(final.max_abs_err)),
        "first_failing_step": None if provenance is None else provenance.format(),
        "bisection": step_note,
    }
    return Explanation(provenance, counterexample)


def _first(x: Any) -> Any:
    if hasattr(x, "toarray"):
        x = x.toarray()
    arr = np.asarray(x)
    return arr[0] if arr.ndim else arr


def _minimize(
    judge: _Judge, sample: Any, schema: InputSchema, failing: list[Any]
) -> tuple[list[Any], list[str]]:
    """Replace columns of ``failing`` with a passing row's values while it still fails."""
    baseline = None
    for i in range(min(MAX_BASELINE_ROWS, n_rows(sample))):
        result = judge.check(take(sample, [i]))
        if result is not None and result[0].passed:
            baseline = cells(sample, schema, i)
            break
    if baseline is None:
        return failing, list(schema.names)
    current = list(failing)
    for j in range(len(current)):
        if _same(current[j], baseline[j]):
            continue
        trial = [*current[:j], baseline[j], *current[j + 1 :]]
        row, kept = build(sample, schema, [trial])
        if kept and judge.fails(row):
            current = trial
    trigger = [
        name for name, v, b in zip(schema.names, current, baseline, strict=True) if not _same(v, b)
    ]
    return current, trigger


def _same(a: Any, b: Any) -> bool:
    return repr(json_scalar(a)) == repr(json_scalar(b))


# ============================================================================ bisection


def _first_failing_step(
    pipeline: Any, model: PortableModel, row: Any, sample: Any, atol: float, rtol: float
) -> tuple[Provenance | None, str | None]:
    target = model.manifest.target
    if target == "split-auto":  # bisect against the tier the suffix was compiled to
        target = "onnx-strict"
    try:
        return _Bisector(target, model.manifest.precision, atol, rtol).run(pipeline, row, sample)
    except Exception as exc:  # recompiling arbitrary prefixes must never break reporting
        return None, f"bisection stopped: {type(exc).__name__}: {exc}"


class _Bisector:
    def __init__(self, target: TargetTier, precision: Precision, atol: float, rtol: float):
        self.target, self.precision = target, precision
        self.atol, self.rtol = atol, rtol

    def run(self, pipeline: Any, row: Any, sample: Any) -> tuple[Provenance | None, str | None]:
        est = pipeline
        path: tuple[str, ...] = ()
        if type(est).__name__ == "TransformedTargetRegressor":
            est, path = est.regressor_, ("regressor",)
            reg_status = self.status(est, row, sample)
            if reg_status == "unknown":
                return (
                    None,
                    "regressor could not be compiled alone to isolate against target transform",
                )
            if reg_status == "pass":
                trans = pipeline.transformer_
                return Provenance(("transformer",), type(trans).__name__), (
                    "regressor matches; the target inverse transform diverges"
                )
            if type(est).__name__ != "Pipeline":
                return Provenance(path, type(est).__name__), "regressor diverges"
        if type(est).__name__ != "Pipeline":  # a single estimator: it is the step
            return Provenance((), type(est).__name__), "not a Pipeline: nothing to bisect"
        steps = est.steps
        known = {0: "pass", len(steps): "fail"}
        lo, hi = 0, len(steps)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            order = sorted(range(lo + 1, hi), key=lambda k: (abs(k - mid), k))
            for k in order:
                if k not in known:
                    known[k] = self.status(est[:k], row, sample)
                if known[k] != "unknown":
                    break
            else:
                break  # every prefix strictly between lo and hi is uncheckable
            if known[k] == "fail":
                hi = k
            else:
                lo = k
        note = f"pipe[:{hi}] diverges" + (f", pipe[:{lo}] matches" if lo else "")
        skipped = [k for k in range(lo + 1, hi) if known.get(k) == "unknown"]
        if skipped:
            note += f"; {', '.join(f'pipe[:{k}]' for k in skipped)} cannot be compiled alone"
        culprit = hi - 1 if hi - lo == 1 else None
        if culprit is not None and lo > 0 and self.isolated(est, culprit, row, sample) == "pass":
            name = steps[culprit][0]
            return None, (
                f"pipe[:{hi}] diverges while pipe[:{lo}] is within tolerance, and {name!r} "
                f"matches on scikit-learn's exact input (sub-tolerance drift from pipe[:{lo}] "
                f"crossed a boundary or was amplified in {name!r})"
            )
        if culprit is None:  # isolate each step of the range on scikit-learn's own inputs
            for i in range(lo, hi):
                if self.isolated(est, i, row, sample) == "fail":
                    culprit = i
                    note += f"; step {steps[i][0]!r} diverges on its own"
                    break
        if culprit is None:
            names = [n for n, _ in steps[lo:hi]]
            return None, f"{note}; could not isolate one of the steps {names}"
        name, step = steps[culprit]
        return Provenance((*path, name), type(step).__name__), note

    def status(self, est: Any, row: Any, sample: Any) -> str:
        """``pass``/``fail`` of ``est`` compiled alone, or ``unknown`` if it cannot be."""
        from skiln.compiler import build as compile_unverified

        if isinstance(est, str) or est is None:
            return "pass"
        built = compile_unverified(est, sample, target=self.target, precision=self.precision)
        if built.model is None:
            return "unknown"
        task = built.model.manifest.task
        source = _Chained(est) if type(est).__name__ == "Pipeline" else est
        for out in outputs(task, built.hard_proba, built.transform_discrete):
            try:
                with quiet():
                    expected = out.ref(source, row)
            except Exception:
                return "unknown"
            try:
                with quiet():
                    actual = out.run(built.model, row)
            except Exception:
                return "fail"
            if not compare(out.name, expected, actual, out.discrete, self.atol, self.rtol).passed:
                return "fail"
        return "pass"

    def isolated(self, pipe: Any, i: int, row: Any, sample: Any) -> str:
        """Step ``i`` compiled alone and fed scikit-learn's output of ``pipe[:i]``."""
        if i == 0:
            return self.status(pipe.steps[0][1], row, sample)
        prefix = _Chained(pipe[:i])
        with quiet():
            z_sample, z_row = (
                _as_sample(prefix.transform(sample)),
                _as_sample(prefix.transform(row)),
            )
        return self.status(pipe.steps[i][1], z_row, z_sample)


class _Chained:
    """A fitted ``Pipeline`` (prefix) run step by step.

    ``Pipeline.transform`` refuses to run when its last step has no fitted attributes,
    which is the case for stateless custom steps (a Polars feature step).
    """

    def __init__(self, pipe: Any) -> None:
        self.steps = [s for _, s in pipe.steps if s is not None and s != "passthrough"]

    def transform(self, X: Any) -> Any:
        for step in self.steps:
            X = step.transform(X)
        return X

    def _last(self, method: str, X: Any) -> Any:
        for step in self.steps[:-1]:
            X = step.transform(X)
        return getattr(self.steps[-1], method)(X)

    def predict(self, X: Any) -> Any:
        return self._last("predict", X)

    def predict_proba(self, X: Any) -> Any:
        return self._last("predict_proba", X)


def _as_sample(x: Any) -> Any:
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray())
    if is_pandas(x) or is_polars(x):
        return x
    return np.asarray(x)
