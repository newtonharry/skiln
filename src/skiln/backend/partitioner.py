"""``target="split-auto"``: the longest pure-ONNX suffix of a pipeline; the rest in Python.

For a ``Pipeline`` (also inside a ``TransformedTargetRegressor``) the cut ``k`` is the
earliest step such that ``pipe[k:]`` compiles to ``onnx-strict`` when fed
``pipe[:k].transform(sample)``: the ONNX part is as large as possible and needs nothing
beyond ONNX Runtime. ``pipe[:k]`` is pickled (``prefix.pkl``, SHA-256 pinned in the
manifest) and runs in Python at serving time; the handoff between the two (its schema,
the steps on each side, why each prefix step stayed in Python, ONNX node count and size)
is recorded in ``manifest.json`` under ``metadata.split``. ``k = 0`` is a plain ONNX
bundle. When not even the final step compiles, there is no portable cut and the report
says why.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
from typing import Any

from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, PortabilityReport, Severity
from skiln.ir.schema import infer_schema, is_pandas, is_polars
from skiln.ir.types import InputSchema, OutputSchema, Precision, Provenance, TargetTier
from skiln.runtime.manifest import SPLIT_KEY
from skiln.runtime.model import PortableModel

SUFFIX_TARGET: TargetTier = "onnx-strict"


def _steps(pipe: Any) -> list[tuple[str, Any]]:
    return list(pipe.steps)


def _unwrap(pipeline: Any) -> tuple[Any | None, tuple[str, ...]]:
    """The ``Pipeline`` whose steps can be cut, and its path in ``pipeline``."""
    name = type(pipeline).__name__
    if name == "TransformedTargetRegressor":
        inner = pipeline.regressor_
        return (inner, ("regressor",)) if type(inner).__name__ == "Pipeline" else (None, ())
    return (pipeline, ()) if name == "Pipeline" else (None, ())


def _rewrap(pipeline: Any, suffix: Any) -> Any:
    """``pipeline`` with its (inner) pipeline replaced by ``suffix``."""
    if type(pipeline).__name__ != "TransformedTargetRegressor":
        return suffix
    out = copy.copy(pipeline)
    out.regressor_ = suffix
    for attr in ("feature_names_in_", "n_features_in_"):  # describe the handoff, not raw X
        if isinstance(getattr(type(out), attr, None), property):
            continue  # derived from regressor_
        if hasattr(suffix, attr):
            out.__dict__[attr] = getattr(suffix, attr)
        else:
            out.__dict__.pop(attr, None)
    return out


def _handoff_kind(x: Any) -> str:
    if hasattr(x, "toarray"):
        return "sparse"
    if is_pandas(x):
        return "pandas"
    if is_polars(x):
        return "polars"
    return "ndarray"


def schema_dict(schema: InputSchema | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    return {
        "kind": schema.kind,
        "columns": [
            {"name": c.name, "dtype": c.dtype.value, "nullable": c.nullable}
            | ({"temporal": c.temporal} if c.temporal else {})
            for c in schema.columns
        ],
    }


def _output_dict(schema: OutputSchema) -> dict[str, Any]:
    return {"names": list(schema.names), "dtype": schema.dtype.value, "shape": list(schema.shape)}


def _reason(diagnostics: list[Diagnostic]) -> Diagnostic | None:
    return next((d for d in diagnostics if d.severity is Severity.ERROR), None)


def compile_split(
    pipeline: Any,
    sample: Any,
    *,
    precision: Precision,
    verify: str,
    atol: float,
    rtol: float,
) -> tuple[PortabilityReport, PortableModel | None]:
    """Partition, compile and (unless ``verify == "none"``) verify; never raises for
    portability issues."""
    from skiln.compiler import build
    from skiln.verify.parity import verify as run_parity

    if type(pipeline).__name__ == "TransformedTargetRegressor" and not hasattr(
        pipeline, "regressor_"
    ):
        return _failed(
            precision,
            [
                Diagnostic(
                    DiagnosticCode.UNSUPPORTED_ESTIMATOR,
                    Severity.ERROR,
                    "TransformedTargetRegressor is not fitted",
                    Provenance((), "TransformedTargetRegressor"),
                    "fit the pipeline before exporting",
                )
            ],
        )
    inner, path = _unwrap(pipeline)
    steps = _steps(inner) if inner is not None else [("", pipeline)]
    attempts: list[Diagnostic | None] = []
    chosen = None
    for k in range(len(steps)):
        if inner is None:
            suffix, handoff, raw = pipeline, sample, sample
        else:
            prefix = inner[:k]
            try:
                raw = _prefix_output(prefix, sample)
            except Exception as exc:  # the user's own prefix fails on the sample
                return _failed(
                    precision,
                    [
                        Diagnostic(
                            DiagnosticCode.SCHEMA_ERROR,
                            Severity.ERROR,
                            f"pipe[:{k}].transform(sample) raised {type(exc).__name__}: {exc}",
                            Provenance(path, type(inner).__name__),
                            "pass a sample the fitted pipeline accepts",
                        )
                    ],
                )
            handoff = raw.toarray() if hasattr(raw, "toarray") else raw
            suffix = _rewrap(pipeline, inner[k:])
        built = build(
            suffix,
            handoff,
            target=SUFFIX_TARGET,
            precision=precision,
            sparse_input=hasattr(raw, "toarray"),
        )
        if built.model is not None:
            chosen = (k, built, handoff, _handoff_kind(raw))
            break
        attempts.append(_reason(built.diagnostics))
    if chosen is None:
        return _failed(precision, _no_cut(steps, attempts, path))

    k, built, handoff, kind = chosen
    assert built.model is not None
    diagnostics = [d for d in built.diagnostics if d.severity is not Severity.INFO]
    prefix_bytes = None
    if k:
        assert inner is not None
        try:
            prefix_bytes = pickle.dumps(inner[:k], protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # lambdas, local classes, open handles
            return _failed(
                precision,
                [
                    Diagnostic(
                        DiagnosticCode.SPLIT_PARTITION,
                        Severity.ERROR,
                        f"split-auto cut the pipeline before step {steps[k][0]!r}, but the "
                        f"Python prefix pipe[:{k}] cannot be pickled ({type(exc).__name__}: "
                        f"{exc})",
                        Provenance(path, type(inner).__name__),
                        "define custom steps as module-level classes or functions (no "
                        "lambdas or local classes) so the prefix can be saved",
                    )
                ],
            )
    raw_schema, _ = infer_schema(sample, pipeline, precision)
    split = _contract(steps, attempts, k, built, kind, raw_schema, path)
    manifest = dataclasses.replace(
        built.model.manifest,
        target="split-auto",
        metadata={**built.model.manifest.metadata, SPLIT_KEY: split},
    )
    model = PortableModel(built.model.onnx_bytes, manifest, prefix=prefix_bytes)
    diagnostics += _explain(steps, attempts, k, split, path)
    if verify != "none":
        if raw_schema is None and k:
            diagnostics.append(
                Diagnostic(
                    DiagnosticCode.SPLIT_PARTITION,
                    Severity.WARNING,
                    "skiln cannot describe the raw input columns, so only the sample and its "
                    "first row are parity-checked (no adversarial probes)",
                    Provenance((), "sample"),
                    "pass a sample of numbers, strings, booleans and datetimes",
                )
            )
        parity, parity_diags = run_parity(
            pipeline,
            model,
            sample,
            transform_discrete=built.transform_discrete,
            hard_proba=built.hard_proba,
            mode=verify,
            atol=atol,
            rtol=rtol,
            schema=raw_schema if k else built.model.manifest.input_schema,
        )
        model.parity_report = parity
        diagnostics += parity_diags
    report = PortabilityReport("split-auto", tuple(diagnostics), precision, {"split": split})
    return report, model if report.ok else None


def _prefix_output(prefix: Any, sample: Any) -> Any:
    """``prefix`` applied to ``sample`` step by step, sparse output kept."""
    X = sample
    for _, step in prefix.steps:
        if step is None or (isinstance(step, str) and step == "passthrough"):
            continue
        X = step.transform(X)
    return X


def _failed(precision: Precision, diagnostics: list[Diagnostic]) -> tuple[PortabilityReport, None]:
    return PortabilityReport("split-auto", tuple(diagnostics), precision), None


def _no_cut(
    steps: list[tuple[str, Any]], attempts: list[Diagnostic | None], path: tuple[str, ...]
) -> list[Diagnostic]:
    name, last = steps[-1]
    final = attempts[-1]
    what = f"the final step {name!r} ({type(last).__name__})" if name else "the estimator"
    out = [
        Diagnostic(
            DiagnosticCode.SPLIT_PARTITION,
            Severity.ERROR,
            f"split-auto found no portable cut point: {what} cannot be compiled to "
            f"{SUFFIX_TARGET} even on its own"
            + (f": {final.message}" if final is not None else ""),
            final.provenance if final is not None else Provenance((*path, name), "estimator"),
            "replace the final estimator with one skiln compiles (see the README), or serve "
            "the pipeline with its own library",
        )
    ]
    for (step_name, step), reason in zip(steps, attempts, strict=True):
        if reason is not None and reason is not final:
            out.append(_step_info(step_name, step, reason, path, Severity.INFO))
    return out


def _step_info(
    name: str, step: Any, reason: Diagnostic, path: tuple[str, ...], severity: Severity
) -> Diagnostic:
    return Diagnostic(
        reason.code,
        severity,
        f"split-auto: pipe[{name!r}:] cannot start the ONNX graph: {reason.message}",
        reason.provenance or Provenance((*path, name), type(step).__name__),
        reason.fix_hint,
    )


def _contract(
    steps: list[tuple[str, Any]],
    attempts: list[Diagnostic | None],
    k: int,
    built: Any,
    kind: str,
    raw_schema: InputSchema | None,
    path: tuple[str, ...],
) -> dict[str, Any]:
    model = built.model
    n = len(steps)
    return {
        "cut": k,
        "path": list(path),
        "suffix_target": SUFFIX_TARGET,
        "input_schema": schema_dict(raw_schema),
        "handoff_kind": "raw" if k == 0 else kind,
        "handoff_schema": schema_dict(model.manifest.input_schema),
        "output_schema": _output_dict(model.manifest.output_schema),
        "prefix_steps": [
            {
                "name": name,
                "type": type(step).__name__,
                "reason": reason.format() if reason is not None else "",
            }
            for (name, step), reason in zip(steps[:k], attempts, strict=True)
        ],
        "suffix_steps": [{"name": name, "type": type(step).__name__} for name, step in steps[k:]],
        "onnx": {"nodes": built.onnx_nodes, "bytes": len(model.onnx_bytes)},
        "scorecard": {
            "steps_total": n,
            "steps_onnx": n - k,
            "steps_python": k,
            "onnx_fraction": round((n - k) / n, 6),
        },
    }


def _explain(
    steps: list[tuple[str, Any]],
    attempts: list[Diagnostic | None],
    k: int,
    split: dict[str, Any],
    path: tuple[str, ...],
) -> list[Diagnostic]:
    names = [n for n, _ in steps]
    handoff = split["handoff_schema"]
    summary = Diagnostic(
        DiagnosticCode.SPLIT_PARTITION,
        Severity.INFO,
        (
            f"split-auto: cut before step {names[k]!r}: "
            if k
            else "split-auto: the whole pipeline compiles to ONNX (no Python prefix): "
        )
        + f"{len(steps) - k} of {len(steps)} step(s) run in ONNX ({SUFFIX_TARGET}, "
        f"{split['onnx']['nodes']} nodes, {split['onnx']['bytes']} bytes); handoff "
        f"{split['handoff_kind']} with {len(handoff['columns'])} column(s)",
        Provenance(path, "split-auto"),
    )
    out = [summary]
    for (name, step), reason in zip(steps[:k], attempts, strict=True):
        if reason is not None:
            out.append(_step_info(name, step, reason, path, Severity.INFO))
    return out
