"""Recursive descent into fitted skrub containers (skrub 0.12).

``TableVectorizer`` keeps, per input column, the fitted chain it applied
(``all_processing_steps_[col]``): cleaning steps, one encoder, then a ``ToFloat`` per
output column. Each chain compiles step by step:

- ``CleanNullStrings``: whitespace-only strings and skrub's null strings become null
  (whitespace is Python's for pandas input, Rust's for Polars input);
- ``DropUninformative`` (dropped columns produce nothing), ``ToStr``, ``ToDatetime`` on a
  datetime column and ``PassThrough``: identity;
- ``ToFloat`` on a numeric column: float32, as skrub outputs;
- ``OneHotEncoder`` (scikit-learn, fitted on the single column): compiled as usual;
- ``DatetimeEncoder``: calendar fields and ``total_seconds`` (UTC / naive columns), as
  float32 with null rows NaN.

Text encoders (``StringEncoder``, ``GapEncoder``, ``MinHashEncoder``, ...) are learned
embeddings with no exact tabular lowering: ``SKL001`` names the column and the encoder.
``ApplyToCols`` descends into its wrapped ``ApplyToEachCol`` (one transformer per column)
or ``ApplyToSubFrame`` (one transformer on the selected columns), each compiled like any
other step, and reassembles ``all_outputs_`` in skrub's order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from skiln.frontends.frame import Block, ColMeta, Context, Frame, Unsupported, check_plain
from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.graph import TIME_UNITS, IRGraph, Value
from skiln.ir.types import STRING_NULL, DType, Provenance

SKRUB_CONTAINERS = frozenset({"TableVectorizer", "ApplyToCols"})
_TEXT_ENCODERS = frozenset(
    {"StringEncoder", "GapEncoder", "MinHashEncoder", "TextEncoder", "SimilarityEncoder"}
)
_IDENTITY = frozenset({"ToStr", "PassThrough", "CleanCategories"})
_FIELDS = {
    "year": "year", "month": "month", "day": "day", "hour": "hour", "minute": "minute",
    "second": "second", "weekday": "weekday", "day_of_year": "ordinal_day",
}  # fmt: skip
PYTHON_WHITESPACE = "".join(chr(c) for c in range(0x110000) if chr(c).isspace())
"""Python's ``\\s`` for str patterns (pandas' ``^\\s*$`` in ``CleanNullStrings``)."""


def is_skrub(est: Any) -> bool:
    return type(est).__module__.split(".")[0] == "skrub"


def compile_skrub(est: Any, frame: Frame, ctx: Context) -> Frame:
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    name = type(est).__name__
    try:
        check_is_fitted(est)
    except NotFittedError as exc:
        raise Unsupported(
            f"skrub.{name} is not fitted", "fit the pipeline before exporting"
        ) from exc
    if name == "TableVectorizer":
        return _table_vectorizer(est, frame, ctx)
    if name == "ApplyToCols":
        return _apply_to_cols(est, frame, ctx)
    raise Unsupported(
        f"skrub.{name} is not supported",
        "use skrub.TableVectorizer / skrub.ApplyToCols with supported transformers, or "
        "scikit-learn steps",
    )


def _by_name(frame: Frame, ctx: Context) -> dict[str, Frame]:
    return {n: ctx.select(frame, [i]) for i, n in enumerate(frame.names)}


# ============================================================================ TableVectorizer


def _table_vectorizer(est: Any, frame: Frame, ctx: Context) -> Frame:
    columns = _by_name(frame, ctx)
    outputs: dict[str, Frame] = {}
    for col, steps in est.all_processing_steps_.items():
        if col not in columns:
            raise Unsupported(f"TableVectorizer was fitted on column {col!r}, which is missing")
        path = (*ctx.path, col)
        with ctx.graph.scope(Provenance(path, "TableVectorizer column")):
            try:
                outputs |= _column_chain(col, columns[col], steps, ctx, path)
            except Unsupported as exc:
                if exc.provenance is None:
                    exc.provenance = Provenance(path, type(est).__name__, f"column {col!r}")
                raise
    missing = [o for o in est.all_outputs_ if o not in outputs]
    if missing:
        raise Unsupported(f"TableVectorizer outputs {missing} could not be traced to a column")
    return Frame.concat([outputs[o] for o in est.all_outputs_])


def _column_chain(
    col: str, frame: Frame, steps: list[Any], ctx: Context, path: tuple[str, ...]
) -> dict[str, Frame]:
    *transformers, finals = steps
    if not isinstance(finals, Mapping):  # the last entry maps each output to its ToFloat
        transformers, finals = steps, {}
    current = frame
    for step in transformers:
        name = type(step).__name__
        if name == "DropUninformative":
            if step.drop_:
                return {}
            continue
        if name in _TEXT_ENCODERS:
            raise Unsupported(
                f"TableVectorizer encodes column {col!r} with {name}, a learned text "
                "embedding with no exact ONNX lowering",
                "raise cardinality_threshold so the column is one-hot encoded, pass "
                "high_cardinality=OneHotEncoder(handle_unknown='ignore') or a "
                "specific_transformers entry, drop the column, or use target='split-auto'",
                DiagnosticCode.UNSUPPORTED_ESTIMATOR,
            )
        current = _single(step, col, current, ctx, path)
    out = {}
    for i, out_name in enumerate(current.names):
        piece = ctx.select(current, [i])
        final = finals.get(out_name)
        if final is not None and type(final).__name__ != "ToFloat":
            raise Unsupported(f"unexpected skrub output step {type(final).__name__}")
        out[out_name] = _to_float32(piece, ctx, out_name) if final is not None else piece
    return out


def _single(step: Any, col: str, frame: Frame, ctx: Context, path: tuple[str, ...]) -> Frame:
    """One fitted single-column skrub (or scikit-learn) transformer on ``frame``."""
    from skiln.frontends.sklearn_walker import compile_transform

    name = type(step).__name__
    meta = frame.metas[0]
    dtype = frame.dtypes[0]
    if name in _IDENTITY:
        return frame
    if name == "CleanNullStrings":
        return _clean_null_strings(step, frame, ctx) if dtype is DType.STRING else frame
    if name == "ToDatetime":
        if meta is not None and meta.temporal:
            return frame
        raise Unsupported(
            f"skrub parses column {col!r} into datetimes; only columns that already are "
            "datetimes are supported",
            "parse the column before the pipeline (e.g. Polars str.strptime)",
        )
    if name == "ToFloat":
        if dtype is DType.STRING or (meta is not None and meta.temporal):
            raise Unsupported(f"skrub ToFloat parses strings in column {col!r}")
        return _to_float32(frame, ctx, col)
    if name == "DatetimeEncoder":
        return _datetime_encoder(step, col, frame, ctx)
    if type(step).__module__.startswith("sklearn"):
        return compile_transform(step, frame, ctx, name)
    raise Unsupported(
        f"skrub step {name} on column {col!r} is not supported",
        "use supported cleaning and encoding steps (OneHotEncoder, DatetimeEncoder, ...)",
    )


def _to_float32(frame: Frame, ctx: Context, name: str) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    narrowed = g.op("Cast", x, to=DType.FLOAT32.value)
    out = narrowed if ctx.ftype is DType.FLOAT32 else g.op("Cast", narrowed, to=ctx.ftype.value)
    discrete = frame.discrete[0]
    return ctx.block(out, [name], discrete)


def _clean_null_strings(step: Any, frame: Frame, ctx: Context) -> Frame:
    """Nulls for skrub's null strings, matched on the column as skrub sees it: a Polars
    fold is materialised first (``onnx-boundary``) or rejected (``SKL005``). The output is
    no longer a pure boundary chain of a raw input, so its ``fold`` / ``ingress`` (and
    ``valid``, now stale) are dropped."""
    g = ctx.graph
    block = ctx.unfold(frame.blocks[0])
    check_plain(block)
    s = block.value
    whitespace = _whitespace(ctx)
    ws_class = "[" + "".join(f"\\x{{{ord(c):x}}}" for c in whitespace) + "]"
    literals = "|".join("".join(f"\\x{{{ord(c):x}}}" for c in v) for v in step.null_strings_ if v)
    pattern = f"{ws_class}*" + (f"|(?:{literals})" if literals else "")
    null = g.op("RegexFullMatch", s, pattern=pattern)
    out = g.op("Where", null, g.scalar(STRING_NULL, DType.STRING), s)
    meta = block.meta_of(0)
    kept = None if meta is None else ColMeta(polars_dtype=meta.polars_dtype)
    return Frame((Block(out, block.names, block.discrete, (kept,)),))


def _whitespace(ctx: Context) -> str:
    if ctx.polars_input:
        from skiln.frontends.polars_reader import UNICODE_WHITESPACE

        return UNICODE_WHITESPACE
    return PYTHON_WHITESPACE


def _datetime_encoder(step: Any, col: str, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    meta = frame.metas[0]
    if meta is None or not meta.temporal:
        raise Unsupported(f"DatetimeEncoder on column {col!r} needs a datetime column")
    if meta.tz not in (None, "UTC"):
        raise Unsupported(
            f"DatetimeEncoder on column {col!r} with time zone {meta.tz!r}: calendar fields "
            "depend on its DST rules",
            "convert the column to UTC before the pipeline",
        )
    if getattr(step, "periodic_encoding", None) is not None or getattr(step, "add_holidays", None):
        raise Unsupported(
            "DatetimeEncoder periodic_encoding / add_holidays is not supported",
            "use periodic_encoding=None and add_holidays=None",
        )
    unit = meta.temporal
    t = g.op("Squeeze", frame.blocks[0].value, axes=[1])
    valid = g.op("Not", g.op("Equal", t, g.scalar(np.iinfo(np.int64).min, DType.INT64)))
    nan = g.scalar(math.nan, ctx.ftype)
    blocks = []
    for feature in step.extracted_features_:
        value = _feature(g, t, unit, feature, ctx)
        narrowed = g.op("Cast", g.op("Cast", value, to=DType.FLOAT32.value), to=ctx.ftype.value)
        out = g.op("Where", valid, narrowed, nan)
        blocks.append(Block(g.op("Unsqueeze", out, axes=[1]), (f"{col}_{feature}",), (False,)))
    names = [f"{col}_{f}" for f in step.extracted_features_]
    if list(step.all_outputs_) != names:
        raise Unsupported(f"unexpected DatetimeEncoder outputs {step.all_outputs_}")
    return Frame(tuple(blocks))


def _feature(g: IRGraph, t: Value, unit: str, feature: str, ctx: Context) -> Value:
    per_day = TIME_UNITS[unit]
    if feature == "total_seconds":
        if unit == "d":  # a date: whole days
            days = g.op("Cast", t, to=DType.FLOAT64.value)
            return g.op("Mul", days, g.scalar(86400.0, DType.FLOAT64))
        if ctx.polars_input:  # Polars: (dt.timestamp("ms") / 1000).cast(Float32)
            factor = per_day // 86_400_000
            if factor > 1:  # floor to milliseconds
                f = g.scalar(factor, DType.INT64)
                t = g.op("Div", g.op("Sub", t, g.op("Mod", t, f, fmod=0)), f)
            per_second = 1000
        else:  # pandas: (col - epoch) / Timedelta("1s")
            per_second = per_day // 86400
        x = g.op("Cast", t, to=DType.FLOAT64.value)
        return g.op("Div", x, g.scalar(float(per_second), DType.FLOAT64))
    if feature in ("microsecond", "nanosecond", "millisecond"):
        raise Unsupported(f"DatetimeEncoder feature {feature!r} is not supported")
    field = _FIELDS.get(feature)
    if field is None:
        raise Unsupported(f"DatetimeEncoder feature {feature!r} is not supported")
    if unit == "d" and field in ("hour", "minute", "second"):
        raise Unsupported(f"DatetimeEncoder feature {feature!r} of a date")
    return g.op("Cast", g.op("CalendarField", t, unit=unit, field=field), to=DType.FLOAT64.value)


# ============================================================================ ApplyToCols


def _apply_to_cols(est: Any, frame: Frame, ctx: Context) -> Frame:
    from skiln.frontends.sklearn_walker import compile_transform

    inner = est._wrapped_transformer
    kind = type(inner).__name__
    columns = _by_name(frame, ctx)
    produced: dict[str, Frame] = {}
    if kind == "ApplyToEachCol":
        for col, trans in inner.transformers_.items():
            sub = columns[col]
            out = (
                _single(trans, col, sub, ctx, (*ctx.path, col))
                if type(trans).__module__.split(".")[0] == "skrub"
                else compile_transform(trans, sub, ctx, col)
            )
            names = inner.input_to_outputs_[col]
            if len(names) != out.width:
                raise Unsupported(f"ApplyToCols: {col!r} produced {out.width} columns, not {names}")
            for i, n in enumerate(names):
                produced[n] = _renamed(ctx.select(out, [i]), n)
    elif kind == "ApplyToSubFrame":
        sub = Frame.concat([columns[c] for c in inner.used_inputs_])
        out = compile_transform(inner.transformer_, sub, ctx, type(inner.transformer_).__name__)
        names = list(inner.created_outputs_)
        if len(names) != out.width:
            raise Unsupported(f"ApplyToCols produced {out.width} columns, not {names}")
        for i, n in enumerate(names):
            produced[n] = _renamed(ctx.select(out, [i]), n)
    else:
        raise Unsupported(f"skrub ApplyToCols wrapping {kind} is not supported")
    parts = []
    for name in est.all_outputs_:
        if name in produced:
            parts.append(produced[name])
        elif name in columns:
            parts.append(columns[name])
        else:
            raise Unsupported(f"ApplyToCols output {name!r} could not be traced")
    return Frame.concat(parts)


def _renamed(frame: Frame, name: str) -> Frame:
    block = frame.blocks[0]
    meta: tuple[ColMeta | None, ...] = block.meta
    return Frame((Block(block.value, (name,), block.discrete, meta),))
