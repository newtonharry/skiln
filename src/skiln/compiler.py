"""The compile driver behind ``skiln.check`` and ``skiln.export``.

schema inference -> scikit-learn walk (IR) -> legalize -> emit -> parity verification.
Imported lazily by ``skiln.api`` so that serving code never loads the compiler stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from skiln.backend.emitter import emit
from skiln.backend.legalizer import legalize
from skiln.frontends.frame import (
    AlreadyReported,
    Block,
    Classification,
    Context,
    Frame,
    Regression,
    Unsupported,
)
from skiln.frontends.sklearn_walker import compile_step
from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, PortabilityReport, Severity
from skiln.ir.graph import IRGraph
from skiln.ir.schema import infer_schema
from skiln.ir.types import DType, InputSchema, OutputSchema, Precision, Provenance, TargetTier
from skiln.runtime.manifest import BundleManifest, Task
from skiln.runtime.model import (
    LABEL,
    PREDICTION,
    PROBABILITIES,
    TASK_OUTPUTS,
    TRANSFORMED,
    PortableModel,
)
from skiln.verify.parity import verify as run_parity

BATCH = "N"


@dataclass
class Compiled:
    report: PortabilityReport
    model: PortableModel | None = None
    """Set only when ``report.ok``."""


def _schema_inputs(graph: IRGraph, schema: InputSchema, ctx: Context) -> Frame:
    """Graph inputs for ``schema`` and the frame they form."""
    if schema.kind == "ndarray":
        dtype = schema.columns[0].dtype
        x = graph.input("X", dtype, (BATCH, len(schema.columns)))
        return ctx.block(x, schema.names, dtype in (DType.INT64, DType.BOOL, DType.STRING))
    blocks = []
    for col in schema.columns:
        value = graph.input(col.name, col.dtype, (BATCH,))
        with graph.scope(Provenance((), "input")):
            column = graph.op("Unsqueeze", value, axes=[1])
        discrete = col.dtype in (DType.INT64, DType.BOOL, DType.STRING)
        blocks.append(Block(column, (col.name,), (discrete,)))
    return Frame(tuple(blocks))


@dataclass
class Built:
    """An unverified compile: the model (if every step compiled) and how to compare it."""

    diagnostics: list[Diagnostic]
    model: PortableModel | None = None
    transform_discrete: tuple[bool, ...] = ()
    hard_proba: bool = False


def build(pipeline: Any, sample: Any, *, target: TargetTier, precision: Precision) -> Built:
    """Compile without parity verification; never raises for portability issues.

    ``model`` is ``None`` when any diagnostic is an error. The verifier's step bisector
    uses this to recompile pipeline prefixes.
    """
    diagnostics: list[Diagnostic] = []

    def failed() -> Built:
        return Built(diagnostics)

    schema, schema_diags = infer_schema(sample, pipeline, precision)
    diagnostics += schema_diags
    if schema is None:
        return failed()
    ftype = DType.FLOAT32 if precision == "float32" else DType.FLOAT64
    graph = IRGraph()
    ctx = Context(graph, ftype, diagnostics)
    frame = _schema_inputs(graph, schema, ctx)
    try:
        out = compile_step(pipeline, frame, ctx)
    except AlreadyReported:
        return failed()
    except Unsupported as exc:
        diagnostics.append(exc.diagnostic())
        return failed()

    task: Task = (
        "transform"
        if isinstance(out, Frame)
        else "regression"
        if isinstance(out, Regression)
        else "classification"
    )
    clash = sorted(set(schema.names) & set(TASK_OUTPUTS[task]))
    if clash:
        diagnostics.append(
            Diagnostic(
                DiagnosticCode.SCHEMA_ERROR,
                Severity.ERROR,
                f"input column(s) {clash} collide with the {task} output names",
                Provenance((), "sample"),
                "rename the column(s)",
            )
        )
        return failed()
    output_schema, classes, hard_proba, discrete = _wire_outputs(graph, out, ctx)
    if not PortabilityReport(target, tuple(diagnostics)).ok:
        return failed()
    legal, legal_diags = legalize(graph, target)
    diagnostics += legal_diags
    if not PortabilityReport(target, tuple(diagnostics)).ok:
        return failed()
    onnx_bytes, opsets = emit(legal)
    manifest = BundleManifest(
        input_schema=schema,
        output_schema=output_schema,
        task=task,
        target=target,
        precision=precision,
        opsets=opsets,
        classes=classes,
        metadata=_metadata(pipeline, hard_proba),
    )
    return Built(diagnostics, PortableModel(onnx_bytes, manifest), discrete, hard_proba)


def compile_pipeline(
    pipeline: Any,
    sample: Any,
    *,
    target: TargetTier,
    precision: Precision,
    verify: str,
    atol: float,
    rtol: float,
) -> Compiled:
    """Compile and (unless ``verify == "none"``) verify; never raises for portability issues."""
    built = build(pipeline, sample, target=target, precision=precision)
    diagnostics = built.diagnostics
    model = built.model
    if model is not None and verify != "none":
        parity, parity_diags = run_parity(
            pipeline,
            model,
            sample,
            transform_discrete=built.transform_discrete,
            hard_proba=built.hard_proba,
            mode=verify,
            atol=atol,
            rtol=rtol,
        )
        model.parity_report = parity
        diagnostics += parity_diags
    report = PortabilityReport(target, tuple(diagnostics), precision)
    return Compiled(report, model if report.ok else None)


def _wire_outputs(
    graph: IRGraph, out: Frame | Regression | Classification, ctx: Context
) -> tuple[OutputSchema, tuple[int | str, ...] | None, bool, tuple[bool, ...]]:
    g = graph
    with g.scope(Provenance((), "outputs")):
        if isinstance(out, Frame):
            if any(d is DType.STRING for d in out.dtypes):
                strings = [
                    n for n, d in zip(out.names, out.dtypes, strict=True) if d is DType.STRING
                ]
                ctx.diagnostics.append(
                    Diagnostic(
                        DiagnosticCode.SCHEMA_ERROR,
                        Severity.ERROR,
                        f"transform output has string column(s) {strings}",
                        Provenance((), "outputs"),
                        "encode string columns before the end of the exported pipeline",
                    )
                )
                return OutputSchema((TRANSFORMED,), ctx.ftype, (BATCH, 1)), None, False, ()
            if out.width == 0:
                ctx.diagnostics.append(
                    Diagnostic(
                        DiagnosticCode.SCHEMA_ERROR,
                        Severity.ERROR,
                        "transform output has no columns (every column was dropped)",
                        Provenance((), "outputs"),
                        "keep at least one output column, or export only the steps that "
                        "produce columns",
                    )
                )
                return OutputSchema((TRANSFORMED,), ctx.ftype, (BATCH, 1)), None, False, ()
            g.output(TRANSFORMED, ctx.matrix(out))
            names = tuple(n or f"f{i}" for i, n in enumerate(out.names))
            return OutputSchema(names, ctx.ftype, (BATCH, out.width)), None, False, out.discrete
        if isinstance(out, Regression):
            n_targets = out.value.shape[1]
            if out.squeeze:
                g.output(PREDICTION, g.op("Squeeze", out.value, axes=[1]))
                schema = OutputSchema((PREDICTION,), ctx.ftype, (BATCH,))
            else:
                g.output(PREDICTION, out.value)
                names = tuple(f"{PREDICTION}_{i}" for i in range(int(n_targets or 0)))
                schema = OutputSchema(names or (PREDICTION,), ctx.ftype, (BATCH, n_targets))
            return schema, None, False, ()
        g.output(LABEL, out.label)
        g.output(PROBABILITIES, out.proba)
        schema = OutputSchema((LABEL,), out.label.dtype, (BATCH,))
        return schema, out.classes, out.hard_proba, ()


def _metadata(pipeline: Any, hard_proba: bool) -> dict[str, Any]:
    import sklearn

    meta: dict[str, Any] = {
        "source": f"{type(pipeline).__module__}.{type(pipeline).__name__}",
        "sklearn_version": sklearn.__version__,
    }
    if hard_proba:
        meta["probabilities"] = "one-hot of the predicted label (no predict_proba)"
    return meta
