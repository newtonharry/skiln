"""Walk a fitted scikit-learn estimator and build the IR for its ``predict``/``transform``.

Dispatch is on the exact class (``type(est) is StandardScaler``): a subclass may override
``transform``, so it is reported as unsupported rather than compiled as its parent.
Each step compiles inside ``graph.scope(provenance)``, so every IR node and diagnostic
knows which pipeline step produced it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from skiln.frontends.frame import (
    AlreadyReported,
    ColMeta,
    Context,
    Frame,
    Head,
    Regression,
    Unsupported,
    label_head,
)
from skiln.frontends.polars_reader import (
    compile_polars_step,
    fold_exceeds_onnx,
    fold_match,
    is_polars_candidate,
)
from skiln.frontends.skrub_walker import compile_skrub, is_skrub
from skiln.frontends.trees import TREE_MODELS, compile_gbdt, compile_tree_model, is_gbdt
from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.graph import NP_DTYPES, Value
from skiln.ir.types import STRING_NULL, DType, Provenance

Transformer = Callable[[Any, Frame, Context], Frame]
Estimator = Callable[[Any, Frame, Context], Head]


def compile_step(est: Any, frame: Frame, ctx: Context, name: str | None = None) -> Frame | Head:
    """Compile ``est`` applied to ``frame``: a ``Frame`` (transformer) or a ``Head`` (model)."""
    path = ctx.path if name is None else (*ctx.path, name)
    cls = type(est).__name__
    outer = ctx.path
    ctx.path = path
    try:
        with ctx.graph.scope(Provenance(path, cls)):
            out = _dispatch(est, frame, ctx, cls)
    except Unsupported as exc:
        if exc.provenance is None:
            exc.provenance = Provenance(path, cls)
        raise
    finally:
        ctx.path = outer
    if isinstance(out, Frame) and not (cls in _CONTAINERS and _is_sklearn(est)):
        out = replace(out, sparse=_sparse_output(est, frame.sparse))
    return out


def _dispatch(est: Any, frame: Frame, ctx: Context, cls: str) -> Frame | Head:
    if _is_sklearn(est):
        _check_fitted(est)
    if cls in _CONTAINERS and _is_sklearn(est):
        return _CONTAINERS[cls](est, frame, ctx)
    if cls in _TRANSFORMERS and _is_sklearn(est):
        return _TRANSFORMERS[cls](est, frame, ctx)
    if cls in _ESTIMATORS and _is_sklearn(est):
        return _ESTIMATORS[cls](est, frame, ctx)
    if cls in TREE_MODELS and _is_sklearn(est):
        return compile_tree_model(est, frame, ctx)
    if is_gbdt(est):
        return compile_gbdt(est, frame, ctx)
    if is_skrub(est):
        return compile_skrub(est, frame, ctx)
    if is_polars_candidate(est) and not _is_sklearn(est):
        if ctx.polars_input:
            return compile_polars_step(est, frame, ctx)
        raise Unsupported(
            f"custom step {type(est).__module__}.{cls} receives "
            "pandas/NumPy data; skiln only compiles custom steps written with "
            "Polars expressions",
            "rewrite the step with Polars expressions (df.with_columns(...)) and "
            "pass a Polars DataFrame sample, replace it with supported scikit-learn "
            "steps, or use target='split-auto' to run it outside the graph",
        )
    raise Unsupported(
        f"{type(est).__module__}.{cls} is not supported",
        "replace it with a supported scikit-learn step (see the skiln README)",
    )


_SPARSE_PRESERVING = frozenset(
    {"StandardScaler", "RobustScaler", "MaxAbsScaler", "Normalizer", "Binarizer",
     "SimpleImputer", "PolynomialFeatures", "FunctionTransformer"}
)  # fmt: skip
"""Return a sparse matrix exactly when given one (the others reject sparse input or
return dense arrays; checked against scikit-learn 1.9 on CSR input)."""


def _sparse_output(est: Any, sparse_in: bool) -> bool:
    """Whether scikit-learn's ``est.transform`` returns a SciPy sparse matrix."""
    if not _is_sklearn(est):  # Polars steps and skrub return DataFrames
        return False
    cls = type(est).__name__
    if cls in ("OneHotEncoder", "SplineTransformer"):
        return bool(est.sparse_output)
    if cls == "KBinsDiscretizer":
        return bool(est.encode == "onehot")
    if cls == "MissingIndicator":
        return sparse_in if est.sparse == "auto" else bool(est.sparse)
    return sparse_in and cls in _SPARSE_PRESERVING


def compile_transform(est: Any, frame: Frame, ctx: Context, name: str | None = None) -> Frame:
    out = compile_step(est, frame, ctx, name)
    if not isinstance(out, Frame):
        exc = Unsupported(f"{type(est).__name__} is a model; only its last step may predict")
        exc.provenance = Provenance((*ctx.path, name) if name else ctx.path, type(est).__name__)
        raise exc
    return out


def _is_sklearn(est: Any) -> bool:
    """Exact scikit-learn classes only: a user subclass may override ``transform``."""
    module = type(est).__module__
    if not module.startswith("sklearn."):
        return False
    import importlib

    return getattr(importlib.import_module(module), type(est).__name__, None) is type(est)


def _check_fitted(est: Any) -> None:
    """scikit-learn's own fittedness test; stateless steps (``requires_fit=False``) pass.

    A ``Pipeline`` is not checked as a whole: its steps are checked as they compile (its
    own test fails on a stateless custom last step, e.g. a Polars feature step).
    """
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    if type(est).__name__ == "Pipeline":
        return
    try:
        check_is_fitted(est)
    except NotFittedError as exc:
        raise Unsupported(
            f"{type(est).__name__} is not fitted", "fit the pipeline before exporting"
        ) from exc


def _names(est: Any, n: int, prefix: str) -> list[str]:
    try:
        names = [str(x) for x in est.get_feature_names_out()]
    except Exception:
        names = []
    return names if len(names) == n and all(names) else [f"{prefix}{i}" for i in range(n)]


def _const(ctx: Context, values: Any) -> Value:
    return ctx.graph.const(np.asarray(values, dtype=np.float64).astype(NP_DTYPES[ctx.ftype]))


def _is_nan(value: Any) -> bool:
    return isinstance(value, float | np.floating) and math.isnan(value)


def _is_null(value: Any) -> bool:
    """None, NaN or ``pandas.NA``: values scikit-learn reads as a missing value."""
    return value is None or _is_nan(value) or type(value).__name__ == "NAType"


# ============================================================================ containers


def _pipeline(est: Any, frame: Frame, ctx: Context) -> Frame | Head:
    steps = [(n, s) for n, s in est.steps if s is not None and not _is_passthrough(s)]
    out: Frame | Head = frame
    outer = ctx.polars_input
    try:
        for i, (name, step) in enumerate(steps):
            assert isinstance(out, Frame)
            polars_step = (
                ctx.polars_input
                and is_polars_candidate(step)
                and (not _is_sklearn(step) or _func_name(getattr(step, "func", None)) is None)
            )
            out = compile_step(step, out, ctx, name)
            ctx.polars_input = polars_step or _outputs_polars(step)
            if not isinstance(out, Frame) and i != len(steps) - 1:
                raise Unsupported(f"step {name!r} predicts but is not the last pipeline step")
    finally:
        ctx.polars_input = outer
    return out


def _outputs_polars(est: Any) -> bool:
    """A scikit-learn step configured with ``set_output(transform="polars")``."""
    config = getattr(est, "_sklearn_output_config", None) or {}
    return config.get("transform") == "polars"


def _is_passthrough(step: Any) -> bool:
    return isinstance(step, str) and step == "passthrough"


def _column_transformer(est: Any, frame: Frame, ctx: Context) -> Frame:
    branches = []
    for name, trans, _ in est.transformers_:
        indices = list(est._transformer_to_input_indices.get(name, []))
        if not (isinstance(trans, str) and trans == "drop") and indices:
            branches.append((name, trans, ctx.select(frame, indices)))
    out = _branches(branches, est.transformer_weights, ctx)
    # density vs sparse_threshold; unset when every transformer drops (dense, no columns)
    return replace(out, sparse=bool(getattr(est, "sparse_output_", False)))


def _feature_union(est: Any, frame: Frame, ctx: Context) -> Frame:
    branches = [
        (name, trans, frame)
        for name, trans in est.transformer_list
        if not (isinstance(trans, str) and trans == "drop")
    ]
    return _branches(branches, est.transformer_weights, ctx)


def _branches(
    branches: list[tuple[str, Any, Frame]], weights: dict[str, float] | None, ctx: Context
) -> Frame:
    """Compile parallel branches and concatenate them, reporting every failing branch."""
    parts: list[Frame] = []
    failed = False
    for name, trans, sub in branches:
        try:
            out = sub if _is_passthrough(trans) else compile_transform(trans, sub, ctx, name)
            parts.append(_weighted(out, (weights or {}).get(name), ctx))
        except Unsupported as exc:  # keep compiling siblings so check() reports them all
            if not isinstance(exc, AlreadyReported):
                ctx.diagnostics.append(exc.diagnostic())
            failed = True
    if failed:
        raise AlreadyReported()
    return Frame.concat(parts)


def _weighted(frame: Frame, weight: float | None, ctx: Context) -> Frame:
    if weight is None or frame.width == 0:
        return frame
    value = ctx.graph.op("Mul", ctx.matrix(frame), ctx.graph.scalar(float(weight), ctx.ftype))
    return replace(ctx.block(value, frame.names, False), sparse=frame.sparse)


def _transformed_target(est: Any, frame: Frame, ctx: Context) -> Head:
    head = compile_step(est.regressor_, frame, ctx, "regressor")
    if not isinstance(head, Regression):
        raise Unsupported("TransformedTargetRegressor needs a regressor")
    with ctx.graph.scope(Provenance((*ctx.path, "transformer"), type(est.transformer_).__name__)):
        value = _inverse(est.transformer_, head.value, ctx)
    return Regression(value, squeeze=est._training_dim == 1)


_CONTAINERS: dict[str, Callable[[Any, Frame, Context], Frame | Head]] = {
    "Pipeline": _pipeline,
    "ColumnTransformer": _column_transformer,
    "FeatureUnion": _feature_union,
    "TransformedTargetRegressor": _transformed_target,
}


# ============================================================================ ufuncs

_UFUNC_NAMES = {
    "log": "Log", "log1p": "Log1p", "exp": "Exp", "expm1": "Expm1", "sqrt": "Sqrt",
    "absolute": "Abs", "fabs": "Abs", "sin": "Sin", "cos": "Cos", "tan": "Tan",
    "arcsin": "Asin", "arccos": "Acos", "arctan": "Atan", "tanh": "Tanh",
    "floor": "Floor", "ceil": "Ceil", "rint": "Round", "sign": "Sign",
    "negative": "Neg", "reciprocal": "Reciprocal",
}  # fmt: skip
_UFUNC_EXTRA = ("log2", "log10", "cbrt", "square", "clip")
SUPPORTED_FUNCS = tuple(sorted({*_UFUNC_NAMES, *_UFUNC_EXTRA}))


def _func_name(func: Any) -> str | None:
    """The NumPy name of ``func`` if it is one of the supported NumPy functions."""
    name = getattr(func, "__name__", None)
    if name in SUPPORTED_FUNCS and getattr(np, name, None) is func:
        return str(name)
    if func is np.abs:
        return "absolute"
    return None


def _apply_func(func: Any, kw: dict[str, Any] | None, x: Value, ctx: Context, what: str) -> Value:
    g = ctx.graph
    if func is None:
        return x
    name = _func_name(func)
    if name is None:
        shown = getattr(func, "__qualname__", repr(func))
        raise Unsupported(
            f"{what}={shown} is an opaque Python callable",
            f"use one of the NumPy functions {', '.join('np.' + f for f in SUPPORTED_FUNCS)}, "
            "or move the logic into a Polars expression before the pipeline",
            DiagnosticCode.UDF_REJECTED,
        )
    kw = dict(kw or {})
    if name == "clip":
        lo = kw.pop("a_min", kw.pop("min", None))
        hi = kw.pop("a_max", kw.pop("max", None))
        if kw:
            raise Unsupported(f"np.clip keyword arguments {sorted(kw)} are not supported")
        return g.op("Clip", x, min=_clip_bound(lo), max=_clip_bound(hi))
    if kw:
        raise Unsupported(
            f"keyword arguments for np.{name} are not supported", code=DiagnosticCode.UDF_REJECTED
        )
    if name in _UFUNC_NAMES:
        return g.op(_UFUNC_NAMES[name], x)
    if name in ("log2", "log10"):
        return g.op(
            "Div", g.op("Log", x), g.scalar(math.log(2 if name == "log2" else 10), ctx.ftype)
        )
    if name == "square":
        return g.op("Mul", x, x)
    assert name == "cbrt"  # sign(x) * |x| ** (1/3)
    return g.op("Mul", g.op("Sign", x), g.op("Pow", g.op("Abs", x), g.scalar(1 / 3, ctx.ftype)))


def _clip_bound(bound: Any) -> float | None:
    """A scalar, non-NaN ``np.clip`` bound: ONNX ``Clip`` takes scalar ``min``/``max`` only."""
    if bound is None:
        return None
    if np.ndim(bound) != 0:
        raise Unsupported(
            f"np.clip bound {bound!r} is not a scalar",
            "clip each column with its own FunctionTransformer in a ColumnTransformer",
        )
    if isinstance(bound, str | bytes | np.str_ | np.bytes_):
        raise Unsupported(f"np.clip bound {bound!r} is not a number")
    try:
        value = float(bound)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Unsupported(f"np.clip bound {bound!r} is not a number") from exc
    if math.isnan(value):
        raise Unsupported("np.clip with a NaN bound is not supported")
    return value


# ============================================================================ preprocessors


def _function_transformer(est: Any, frame: Frame, ctx: Context) -> Frame:
    if est.func is None:
        return frame
    if ctx.polars_input and _func_name(est.func) is None:
        return compile_polars_step(est, frame, ctx)
    x = ctx.matrix(frame)
    return ctx.block(_apply_func(est.func, est.kw_args, x, ctx, "func"), frame.names, False)


def _standard_scaler(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    if est.with_mean and est.mean_ is not None:
        x = g.op("Sub", x, _const(ctx, est.mean_))
    if est.with_std and est.scale_ is not None:
        x = g.op("Div", x, _const(ctx, est.scale_))
    return ctx.block(x, frame.names, False)


def _min_max_scaler(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = g.op("Add", g.op("Mul", ctx.matrix(frame), _const(ctx, est.scale_)), _const(ctx, est.min_))
    if est.clip:
        lo, hi = est.feature_range
        x = g.op("Clip", x, min=float(lo), max=float(hi))
    return ctx.block(x, frame.names, False)


def _robust_scaler(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    if est.with_centering:
        x = g.op("Sub", x, _const(ctx, est.center_))
    if est.with_scaling:
        x = g.op("Div", x, _const(ctx, est.scale_))
    return ctx.block(x, frame.names, False)


def _max_abs_scaler(est: Any, frame: Frame, ctx: Context) -> Frame:
    x = ctx.graph.op("Div", ctx.matrix(frame), _const(ctx, est.scale_))
    return ctx.block(x, frame.names, False)


def _normalizer(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    if est.norm == "l1":
        norm = g.op("ReduceSum", g.op("Abs", x), axes=[1], keepdims=1)
    elif est.norm == "l2":
        norm = g.op("Sqrt", g.op("ReduceSum", g.op("Mul", x, x), axes=[1], keepdims=1))
    else:
        norm = g.op("ReduceMax", g.op("Abs", x), axes=[1], keepdims=1)
    eps = 10 * np.finfo(NP_DTYPES[ctx.ftype]).eps  # scikit-learn's _handle_zeros_in_scale
    one = g.scalar(1.0, ctx.ftype)
    norm = g.op("Where", g.op("Less", norm, g.scalar(eps, ctx.ftype)), one, norm)
    return ctx.block(g.op("Div", x, norm), frame.names, False)


def _binarizer(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    hit = g.op("Greater", ctx.matrix(frame), g.scalar(float(est.threshold), ctx.ftype))
    return ctx.block(g.op("Cast", hit, to=ctx.ftype.value), frame.names, True)


def _missing_mask(frame: Frame, missing_values: Any, ctx: Context) -> tuple[Value, Value]:
    """(data matrix, bool mask of missing cells) as scikit-learn's ``_get_mask``."""
    g = ctx.graph
    strings = [d is DType.STRING for d in frame.dtypes]
    if all(strings):
        x = ctx.matrix(frame, DType.STRING)
        # shortcut: None and NaN both arrive as STRING_NULL; scikit-learn only treats NaN as
        # missing for missing_values=np.nan (None == None only for missing_values=None).
        token = STRING_NULL if _is_null(missing_values) else missing_values
        if not isinstance(token, str):
            raise Unsupported(f"missing_values={missing_values!r} cannot match string columns")
        return x, g.op("Equal", x, g.scalar(token, DType.STRING))
    if any(strings):
        raise Unsupported(
            "imputing a mix of string and numeric columns is not supported",
            "impute string and numeric columns in separate ColumnTransformer branches",
        )
    x = ctx.matrix(frame)
    if _is_null(missing_values):
        return x, g.op("IsNaN", x)
    if isinstance(missing_values, str | bytes | np.str_ | np.bytes_):
        raise Unsupported(f"missing_values={missing_values!r} cannot match numeric columns")
    try:
        value = float(missing_values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Unsupported(
            f"missing_values={missing_values!r} cannot match numeric columns"
        ) from exc
    return x, g.op("Equal", x, g.scalar(value, ctx.ftype))


def _simple_imputer(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x, mask = _missing_mask(frame, est.missing_values, ctx)
    stats = np.asarray(est.statistics_)
    keep = (
        np.ones(len(stats), dtype=bool)
        if est.keep_empty_features
        else np.array([not _is_nan(s) for s in stats], dtype=bool)  # sklearn: NaN only
    )
    idx = np.flatnonzero(keep)
    names = [frame.names[i] for i in idx]
    is_string = x.dtype is DType.STRING
    parts: list[Frame] = []
    if len(idx):
        cols = idx.tolist()
        xv = x if len(idx) == len(stats) else g.op("Gather", x, g.const(cols, DType.INT64), axis=1)
        mv = (
            mask
            if len(idx) == len(stats)
            else g.op("Gather", mask, g.const(cols, DType.INT64), axis=1)
        )
        if is_string:
            if not all(isinstance(s, str) for s in stats[idx]):
                raise Unsupported(
                    f"SimpleImputer fills string columns with non-string values "
                    f"{[s for s in stats[idx] if not isinstance(s, str)]!r}",
                    "use strategy='most_frequent' or a string fill_value, and drop "
                    "all-missing string columns",
                )
            fill = g.const(np.array(list(stats[idx]), dtype=object))
        else:
            fill = _const(ctx, np.asarray(stats[idx], dtype=np.float64))
        parts.append(ctx.block(g.op("Where", mv, fill, xv), names, is_string))
    if est.add_indicator:
        parts.append(_indicator(est.indicator_, frame, mask, ctx))
    return Frame.concat(parts)


def _indicator(ind: Any, frame: Frame, mask: Value, ctx: Context) -> Frame:
    g = ctx.graph
    feats = [int(i) for i in ind.features_]
    if not feats:
        return Frame(())
    picked = (
        mask
        if feats == list(range(frame.width))
        else g.op("Gather", mask, g.const(feats, DType.INT64), axis=1)
    )
    names = [f"missingindicator_{frame.names[i]}" for i in feats]
    return ctx.block(g.op("Cast", picked, to=ctx.ftype.value), names, True)


def _missing_indicator(est: Any, frame: Frame, ctx: Context) -> Frame:
    _, mask = _missing_mask(frame, est.missing_values, ctx)
    return _indicator(est, frame, mask, ctx)


# ---------------------------------------------------------------------------- encoders


def _category_keys(cats: np.ndarray[Any, Any], dtype: DType) -> tuple[np.ndarray[Any, Any], bool]:
    """LabelEncoder keys for ``categories_[i]`` and whether the input is matched as strings."""
    if dtype is DType.STRING:
        if not all(isinstance(c, str) or _is_null(c) for c in cats):
            raise Unsupported("string column has non-string categories")
        if STRING_NULL in [c for c in cats if isinstance(c, str)]:
            raise Unsupported(
                f"category {STRING_NULL!r} is skiln's reserved null token",
                "rename that category before fitting",
                DiagnosticCode.SCHEMA_ERROR,
            )
        if sum(_is_null(c) for c in cats) > 1:  # both arrive as STRING_NULL
            raise Unsupported(
                "string column has more than one missing-value category (e.g. None and NaN)",
                "normalise missing values to one representation (e.g. np.nan) before fitting",
                DiagnosticCode.SCHEMA_ERROR,
            )
        keys = [STRING_NULL if _is_null(c) else c for c in cats]
        return np.array(keys, dtype=object), True
    if cats.dtype.kind == "O" and any(isinstance(c, str) for c in cats):
        raise Unsupported("numeric column has string categories")
    return np.asarray(cats, dtype=np.float64), False


def _encoder_tables(
    est: Any, ignore: dict[int, int] | None
) -> list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """Per feature: (code, valid) for each category index and, last, for an unknown value.

    Runs the encoder's own infrequent-category mapping on synthetic integer codes, so the
    tables follow scikit-learn's grouping exactly.
    """
    n_features = len(est.categories_)
    tables = []
    for i, cats in enumerate(est.categories_):
        n = len(cats)
        x_int = np.zeros((n + 1, n_features), dtype=int)
        x_int[:n, i] = np.arange(n)  # row n: an unknown value (scikit-learn codes it as 0)
        x_mask = np.ones((n + 1, n_features), dtype=bool)
        x_mask[n, i] = False
        est._map_infrequent_categories(x_int, x_mask, ignore)
        tables.append((x_int[:, i].copy(), x_mask[:, i].copy()))
    return tables


def _encode_lookup(
    ctx: Context,
    column: Value,
    dtype: DType,
    keys: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
    default: Any,
    meta: ColMeta | None = None,
) -> Value:
    """``values[k]`` where ``column == keys[k]`` (NaN matches a NaN key), else ``default``.

    A Polars-normalised string column (``meta.fold``) is matched with one
    ``RegexFullMatch`` per category instead (the normalised string never exists), or, with
    ``target="onnx-boundary"`` when that cannot be exact (``fold_exceeds_onnx``), computed
    at the boundary and looked up like any string column.
    """
    g = ctx.graph
    if meta is not None and meta.temporal:
        raise Unsupported(
            "a datetime column reaches an encoder",
            "extract calendar fields first (Polars .dt.hour(), ...)",
            DiagnosticCode.SCHEMA_ERROR,
        )
    if (
        meta is not None
        and meta.fold is not None
        and ctx.boundary is not None
        and meta.ingress is not None
        and fold_exceeds_onnx(meta.fold, [str(k) for k in keys])
    ):
        lifted, _ = ctx.boundary.lift(meta.ingress, g.provenance)
        column, meta = g.op("Unsqueeze", lifted, axes=[1]), None
    if meta is not None and meta.fold is not None:
        source = g.op("Squeeze", column, axes=[1])
        matches = fold_match(ctx, source, meta.fold, [str(k) for k in keys])
        out = g.op(
            "Where",
            g.op("Equal", source, source),
            g.scalar(default, _dtype(values)),
            g.scalar(default, _dtype(values)),
        )
        for k in range(len(keys) - 1, -1, -1):
            m = matches[k]
            if m is not None:
                out = g.op("Where", m, g.scalar(values[k].item(), _dtype(values)), out)
        return g.op("Unsqueeze", out, axes=[1])
    if dtype is not DType.STRING and column.dtype is not DType.FLOAT64:
        column = g.op("Cast", column, to=DType.FLOAT64.value)
    return g.op("LabelEncoder", column, keys=keys, values=values, default=default)


def _dtype(values: np.ndarray[Any, Any]) -> DType:
    return DType.INT64 if values.dtype.kind in "iu" else DType.FLOAT64


def _one_hot(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    if est.handle_unknown == "error":
        ctx.warn(
            "handle_unknown='error' raises in scikit-learn; "
            "the graph encodes unknown categories as all zeros"
        )
    drop = est._drop_idx_after_grouping
    tables = _encoder_tables(est, None)
    parts: list[Frame] = []
    names = _names(est, sum(est._n_features_outs), "onehot")
    offset = 0
    metas = frame.metas
    for i, ((column, dtype), cats) in enumerate(
        zip(ctx.columns(frame), est.categories_, strict=True)
    ):
        keys, _ = _category_keys(np.asarray(cats), dtype)
        code, valid = tables[i]
        d = None if drop is None else drop[i]
        if d is not None:
            valid = valid & (code != d)
            code = np.where(code > d, code - 1, code)
        out_col = np.where(valid, code, -1).astype(np.int64)  # -1: no output column set
        width = int(est._n_features_outs[i])
        if width == 0:  # e.g. drop="first" on a single-category column
            continue
        col_index = _encode_lookup(
            ctx, column, dtype, keys, out_col[:-1], int(out_col[-1]), metas[i]
        )
        hot = g.op("Equal", col_index, g.const(np.arange(width, dtype=np.int64)))
        parts.append(
            ctx.block(g.op("Cast", hot, to=ctx.ftype.value), names[offset : offset + width], True)
        )
        offset += width
    return Frame.concat(parts)


def _ordinal(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    missing = dict(est._missing_indices)
    tables = _encoder_tables(est, missing)
    use_unknown = est.handle_unknown == "use_encoded_value"
    if not use_unknown:
        ctx.warn(
            "handle_unknown='error' raises in scikit-learn; "
            "the graph encodes unknown categories as NaN"
        )
    unknown = float(est.unknown_value) if use_unknown else math.nan
    parts = []
    metas = frame.metas
    for i, ((column, dtype), cats) in enumerate(
        zip(ctx.columns(frame), est.categories_, strict=True)
    ):
        keys, _ = _category_keys(np.asarray(cats), dtype)
        code, valid = tables[i]
        out = code.astype(np.float64)
        if i in missing:
            out[code == missing[i]] = float(est.encoded_missing_value)
        out[~valid] = unknown
        encoded = _encode_lookup(ctx, column, dtype, keys, out[:-1], float(out[-1]), metas[i])
        if ctx.ftype is not DType.FLOAT64:
            encoded = g.op("Cast", encoded, to=ctx.ftype.value)
        parts.append(ctx.block(encoded, [frame.names[i]], True))
    return Frame.concat(parts)


def _target_encoder(est: Any, frame: Frame, ctx: Context) -> Frame:
    """``TargetEncoder.transform`` (not the cross-fitted ``fit_transform``): each category's
    full-data ``encodings_`` entry; unknown categories, and missing values unless missing
    was a fitted category, become ``target_mean_``."""
    g = ctx.graph
    if est.target_type_ not in ("continuous", "binary"):
        raise Unsupported(
            f"TargetEncoder with target_type_={est.target_type_!r} is not supported "
            "(multiclass encodes one column per class)",
            "fit a continuous or binary target, or encode the column with OneHotEncoder",
        )
    mean = float(est.target_mean_)
    parts = []
    metas = frame.metas
    for i, ((column, dtype), cats, enc) in enumerate(
        zip(ctx.columns(frame), est.categories_, est.encodings_, strict=True)
    ):
        keys, _ = _category_keys(np.asarray(cats), dtype)
        values = np.asarray(enc, dtype=np.float64)
        encoded = _encode_lookup(ctx, column, dtype, keys, values, mean, metas[i])
        if ctx.ftype is not DType.FLOAT64:
            encoded = g.op("Cast", encoded, to=ctx.ftype.value)
        parts.append(ctx.block(encoded, [frame.names[i]], False))
    return Frame.concat(parts)


# ---------------------------------------------------------------------------- numeric


def _kbins(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    inner = [np.asarray(e, dtype=np.float64)[1:-1] for e in est.bin_edges_]
    width = max(1, max(len(e) for e in inner))
    edges = np.full((len(inner), width), np.nan)  # NaN padding never satisfies x >= edge
    for j, e in enumerate(inner):
        edges[j, : len(e)] = e
    ge = g.op("GreaterOrEqual", g.op("Unsqueeze", x, axes=[2]), _const(ctx, edges))
    codes = g.op("ReduceSum", g.op("Cast", ge, to=ctx.ftype.value), axes=[2], keepdims=0)
    code_frame = ctx.block(codes, frame.names, True)
    if est.encode == "ordinal":
        return code_frame
    return _one_hot(est._encoder, code_frame, ctx)


def _polynomial(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    powers = np.asarray(est.powers_)
    slots = max(1, int(powers.sum(axis=1).max()))
    index = np.zeros((len(powers), slots), dtype=np.int64)
    used = np.zeros((len(powers), slots), dtype=bool)
    for r, row in enumerate(powers):
        feats = np.repeat(np.arange(len(row)), row)
        index[r, : len(feats)] = feats
        used[r, : len(feats)] = True
    one = g.scalar(1.0, ctx.ftype)
    out: Value | None = None
    for s in range(slots):
        factor = g.op("Gather", x, g.const(index[:, s]), axis=1)
        if not used[:, s].all():
            factor = g.op("Where", g.const(used[:, s]), factor, one)
        out = factor if out is None else g.op("Mul", out, factor)
    assert out is not None
    return ctx.block(out, _names(est, len(powers), "poly"), False)


def _power(est: Any, frame: Frame, ctx: Context) -> Frame:
    x = ctx.matrix(frame)
    lam = np.asarray(est.lambdas_, dtype=np.float64)
    y = _yeo_johnson(ctx, x, lam) if est.method == "yeo-johnson" else _box_cox(ctx, x, lam)
    out = ctx.block(y, frame.names, False)
    return _standard_scaler(est._scaler, out, ctx) if est.standardize else out


def _yeo_johnson(ctx: Context, x: Value, lam: np.ndarray[Any, Any]) -> Value:
    """scipy.stats.yeojohnson, branch for branch (eps = float64 machine epsilon)."""
    g = ctx.graph
    eps = np.finfo(np.float64).eps
    zero, two = np.abs(lam) < eps, np.abs(lam - 2) <= eps
    lam_safe, two_safe = np.where(zero, 1.0, lam), np.where(two, 1.0, 2 - lam)
    lp = g.op("Log1p", x)
    pos = g.op("Div", g.op("Expm1", g.op("Mul", lp, _const(ctx, lam_safe))), _const(ctx, lam_safe))
    if zero.any():
        pos = g.op("Where", g.const(zero), lp, pos)
    lm = g.op("Log1p", g.op("Neg", x))
    neg = g.op(
        "Neg",
        g.op("Div", g.op("Expm1", g.op("Mul", lm, _const(ctx, two_safe))), _const(ctx, two_safe)),
    )
    if two.any():
        neg = g.op("Where", g.const(two), g.op("Neg", lm), neg)
    return g.op("Where", g.op("GreaterOrEqual", x, g.scalar(0.0, ctx.ftype)), pos, neg)


def _box_cox(ctx: Context, x: Value, lam: np.ndarray[Any, Any]) -> Value:
    """scipy.special.boxcox: ``log(x)`` if ``|lambda| < 1e-19`` else ``expm1(lambda log x) / lambda``."""  # noqa: E501
    g = ctx.graph
    zero = np.abs(lam) < 1e-19
    lam_safe = np.where(zero, 1.0, lam)
    log_x = g.op("Log", x)
    out = g.op(
        "Div", g.op("Expm1", g.op("Mul", log_x, _const(ctx, lam_safe))), _const(ctx, lam_safe)
    )
    return g.op("Where", g.const(zero), log_x, out) if zero.any() else out


def _spline(est: Any, frame: Frame, ctx: Context) -> Frame:
    g = ctx.graph
    x = ctx.matrix(frame)
    if getattr(est, "sparse_output", False):
        ctx.warn("sparse_output=True: the graph produces the same values densely")
    if est.extrapolation == "error":
        ctx.warn(
            "extrapolation='error' raises in scikit-learn for values outside the training "
            "range; the graph continues the edge polynomials instead"
        )
    blocks = []
    names = _names(est, int(est.n_features_out_), "spline")
    n_out = len(names) // len(est.bsplines_)
    degree = int(est.degree)
    for j, spl in enumerate(est.bsplines_):
        col = g.op("Slice", x, starts=[j], ends=[j + 1], axes=[1])
        out, degree = _spline_feature(est, spl, col, ctx, degree)
        if not est.include_bias:
            out = g.op("Slice", out, starts=[0], ends=[n_out], axes=[1])
        blocks.append(ctx.block(out, names[j * n_out : (j + 1) * n_out], False))
    return Frame.concat(blocks)


def _spline_feature(est: Any, spl: Any, x: Value, ctx: Context, degree: int) -> tuple[Value, int]:
    """All spline outputs of one feature ``x`` ``[N, 1]``, as ``SplineTransformer.transform``.

    Bit-exact with scipy where it can be: trees fitted on spline features (the classic
    periodic-hour example) split on 1-ulp differences between symmetric basis values.

    ``degree`` is scikit-learn's loop variable, returned for the next feature:
    ``transform`` with ``extrapolation="linear"`` and ``degree <= 1`` increments it inside
    its per-feature loop, so later features take ``xmin = t[degree]`` with the bumped
    value. The graph reproduces that (scikit-learn 1.9 behaviour, pinned by a test).
    """
    g = ctx.graph
    t = np.asarray(spl.t, dtype=np.float64)
    k = int(spl.k)
    n = len(t) - k - 1
    coef = np.asarray(spl.c, dtype=np.float64)  # (n basis, n splines); folds periodic wrap
    zero = g.scalar(0.0, ctx.ftype)
    xin = x
    if est.extrapolation == "periodic":
        period = t[n] - t[k]
        if period > 0:  # t[k] + (x - t[k]) % period, with numpy's exact fmod-based %
            p = g.scalar(period, ctx.ftype)
            r = g.op("Mod", g.op("Sub", x, g.scalar(t[k], ctx.ftype)), p, fmod=1)
            r = g.op("Where", g.op("Less", r, zero), g.op("Add", r, p), g.op("Abs", r))
            xin = g.op("Add", g.scalar(t[k], ctx.ftype), r)
        else:  # a single distinct training value: scikit-learn uses x = 0
            xin = g.op("Mul", x, zero)
    basis = g.op("MatMul", _bspline_basis(ctx, xin, t, k), _const(ctx, coef))
    nan = g.op("IsNaN", x)
    if est.extrapolation in ("continue", "periodic", "error"):
        return g.op("Where", nan, zero, basis), degree
    xmin, xmax = t[degree], t[-degree - 1]
    f_min, f_max = np.asarray(spl(xmin)), np.asarray(spl(xmax))
    n_spl = coef.shape[1]
    lo_cols, hi_cols = np.zeros(n_spl, dtype=bool), np.zeros(n_spl, dtype=bool)
    if est.extrapolation == "constant":
        lo_cols[:degree], hi_cols[n_spl - degree :] = True, True
        lo: Value = _const(ctx, np.where(lo_cols, f_min, 0.0)[None, :])
        hi: Value = _const(ctx, np.where(hi_cols, f_max, 0.0)[None, :])
    else:  # linear: f + (x - edge) * f' on the first/last `m` splines, zero elsewhere
        fp_min, fp_max = np.asarray(spl(xmin, nu=1)), np.asarray(spl(xmax, nu=1))
        degree = degree + 1 if degree <= 1 else degree
        lo_cols[:degree], hi_cols[n_spl - degree :] = True, True
        lo, hi = (
            g.op(
                "Where",
                g.const(cols),
                g.op(
                    "Add",
                    _const(ctx, f),
                    g.op("Mul", g.op("Sub", x, g.scalar(edge, ctx.ftype)), _const(ctx, fp)),
                ),
                zero,
            )
            for cols, f, fp, edge in (
                (lo_cols, f_min, fp_min, xmin),
                (hi_cols, f_max, fp_max, xmax),
            )
        )
    below = g.op("Less", x, g.scalar(xmin, ctx.ftype))
    above = g.op("Greater", x, g.scalar(xmax, ctx.ftype))
    inside = g.op("Not", g.op("Or", g.op("Or", below, above), nan))
    outside = g.op("Where", below, lo, g.op("Where", above, hi, zero))
    return g.op("Where", inside, basis, outside), degree


def _bspline_basis(ctx: Context, x: Value, t: np.ndarray[Any, Any], k: int) -> Value:
    """B-spline basis ``[N, len(t) - k - 1]`` at ``x``, operation for operation as scipy.

    scipy (``_deBoor_D``) clamps the knot interval to ``[t[k], t[n-1]]`` (so values outside
    the base interval continue the edge polynomials) and builds each degree as
    ``(B_left / (t_hi - t_lo)) * (x - t_lo) + (B_right / ...) * (t_hi' - x)``. The full-width
    recursion below applies the same operations in the same order; outside scipy's
    ``k + 1``-wide window the values are exact zeros.
    """
    g = ctx.graph
    n = len(t) - k - 1
    m = len(t) - 1  # number of knot intervals
    interior = t[k + 1 : n]
    if len(interior):
        ge = g.op("GreaterOrEqual", x, _const(ctx, interior))  # [N, n - k - 1]
        cnt = g.op("ReduceSum", g.op("Cast", ge, to=DType.INT64.value), axes=[1], keepdims=1)
        interval = g.op("Add", cnt, g.scalar(k, DType.INT64))
        hot = g.op("Equal", interval, g.const(np.arange(m, dtype=np.int64)))
        basis = g.op("Cast", hot, to=ctx.ftype.value)
    else:  # a single base interval: every x uses interval k
        basis = _const(ctx, (np.arange(m) == k)[None, :].astype(np.float64))
    for d in range(1, k + 1):
        width = m - d
        terms = []
        for offset, sign in ((0, 1), (1, -1)):
            b = g.op("Slice", basis, starts=[offset], ends=[offset + width], axes=[1])
            lo, hi = t[offset : offset + width], t[offset + d : offset + d + width]
            den = hi - lo
            w = g.op("Div", b, _const(ctx, np.where(den == 0, 1.0, den)))
            dist = g.op("Sub", x, _const(ctx, lo)) if sign > 0 else g.op("Sub", _const(ctx, hi), x)
            term = g.op("Mul", w, dist)
            if (den == 0).any():  # repeated knots: scipy skips the term
                term = g.op("Where", g.const(den == 0), g.scalar(0.0, ctx.ftype), term)
            terms.append(term)
        basis = g.op("Add", *terms)
    return basis


_TRANSFORMERS: dict[str, Transformer] = {
    "FunctionTransformer": _function_transformer,
    "StandardScaler": _standard_scaler,
    "MinMaxScaler": _min_max_scaler,
    "RobustScaler": _robust_scaler,
    "MaxAbsScaler": _max_abs_scaler,
    "Normalizer": _normalizer,
    "Binarizer": _binarizer,
    "SimpleImputer": _simple_imputer,
    "MissingIndicator": _missing_indicator,
    "OneHotEncoder": _one_hot,
    "OrdinalEncoder": _ordinal,
    "TargetEncoder": _target_encoder,
    "KBinsDiscretizer": _kbins,
    "PolynomialFeatures": _polynomial,
    "PowerTransformer": _power,
    "SplineTransformer": _spline,
}


# ============================================================================ inverse


def _inverse(est: Any, y: Value, ctx: Context) -> Value:
    """``est.inverse_transform`` on ``[N, T]`` predictions (TransformedTargetRegressor)."""
    g = ctx.graph
    cls = type(est).__name__
    if cls == "FunctionTransformer" and _is_sklearn(est):
        return _apply_func(est.inverse_func, est.inv_kw_args, y, ctx, "inverse_func")
    if cls == "StandardScaler" and _is_sklearn(est):
        if est.with_std and est.scale_ is not None:
            y = g.op("Mul", y, _const(ctx, est.scale_))
        if est.with_mean and est.mean_ is not None:
            y = g.op("Add", y, _const(ctx, est.mean_))
        return y
    if cls == "MinMaxScaler" and _is_sklearn(est):
        return g.op("Div", g.op("Sub", y, _const(ctx, est.min_)), _const(ctx, est.scale_))
    if cls == "MaxAbsScaler" and _is_sklearn(est):
        return g.op("Mul", y, _const(ctx, est.scale_))
    if cls == "RobustScaler" and _is_sklearn(est):
        if est.with_scaling:
            y = g.op("Mul", y, _const(ctx, est.scale_))
        if est.with_centering:
            y = g.op("Add", y, _const(ctx, est.center_))
        return y
    if cls == "PowerTransformer" and _is_sklearn(est):
        if est.standardize:
            y = _inverse(est._scaler, y, ctx)
        lam = np.asarray(est.lambdas_, dtype=np.float64)
        return (
            _yeo_johnson_inverse(ctx, y, lam)
            if est.method == "yeo-johnson"
            else _box_cox_inverse(ctx, y, lam)
        )
    raise Unsupported(
        f"inverse_transform of {cls} is not supported",
        "use func/inverse_func NumPy functions or a scaler as the target transformer",
    )


def _yeo_johnson_inverse(ctx: Context, y: Value, lam: np.ndarray[Any, Any]) -> Value:
    g = ctx.graph
    eps = np.spacing(1.0)
    zero, two = np.abs(lam) < eps, np.abs(lam - 2) <= eps
    lam_safe, two_safe = np.where(zero, 1.0, lam), np.where(two, 1.0, 2 - lam)
    one = g.scalar(1.0, ctx.ftype)
    pos = g.op(
        "Sub",
        g.op(
            "Pow",
            g.op("Add", g.op("Mul", y, _const(ctx, lam_safe)), one),
            _const(ctx, 1 / lam_safe),
        ),
        one,
    )
    if zero.any():  # expm1: scikit-learn's exp(y) - 1, without its cancellation
        pos = g.op("Where", g.const(zero), g.op("Expm1", y), pos)
    base = g.op("Add", g.op("Mul", g.op("Neg", y), _const(ctx, two_safe)), one)
    neg = g.op("Sub", one, g.op("Pow", base, _const(ctx, 1 / two_safe)))
    if two.any():
        neg = g.op("Where", g.const(two), g.op("Neg", g.op("Expm1", g.op("Neg", y))), neg)
    return g.op("Where", g.op("GreaterOrEqual", y, g.scalar(0.0, ctx.ftype)), pos, neg)


def _box_cox_inverse(ctx: Context, y: Value, lam: np.ndarray[Any, Any]) -> Value:
    """scipy.special.inv_boxcox: ``exp(y)`` if lambda == 0 else ``(lambda y + 1) ** (1/lambda)``."""
    g = ctx.graph
    zero = lam == 0
    lam_safe = np.where(zero, 1.0, lam)
    one = g.scalar(1.0, ctx.ftype)
    out = g.op(
        "Pow", g.op("Add", g.op("Mul", y, _const(ctx, lam_safe)), one), _const(ctx, 1 / lam_safe)
    )
    return g.op("Where", g.const(zero), g.op("Exp", y), out) if zero.any() else out


# ============================================================================ linear models


def _decision(est: Any, frame: Frame, ctx: Context) -> Value:
    """``X @ coef_.T + intercept_`` as ``[N, T]``."""
    g = ctx.graph
    coef = np.atleast_2d(np.asarray(est.coef_, dtype=np.float64))
    intercept = np.broadcast_to(np.asarray(est.intercept_, dtype=np.float64), (coef.shape[0],))
    x = ctx.matrix(frame)
    return g.op("Add", g.op("MatMul", x, _const(ctx, coef.T)), _const(ctx, intercept))


def _linear_regressor(est: Any, frame: Frame, ctx: Context) -> Head:
    return Regression(_decision(est, frame, ctx), squeeze=np.ndim(est.coef_) == 1)


def _ovr_normalize(ctx: Context, p: Value, k: int) -> Value:
    """Rows divided by their sum; an all-zero row becomes uniform (``_predict_proba_lr``)."""
    g = ctx.graph
    total = g.op("ReduceSum", p, axes=[1], keepdims=1)
    zero = g.op("Equal", total, g.scalar(0.0, ctx.ftype))
    p = g.op("Where", zero, g.scalar(1.0, ctx.ftype), p)
    total = g.op("Where", zero, g.scalar(float(k), ctx.ftype), total)
    return g.op("Div", p, total)


def _linear_classifier(est: Any, frame: Frame, ctx: Context) -> Head:
    g = ctx.graph
    d = _decision(est, frame, ctx)
    k = len(est.classes_)
    binary = d.shape[1] == 1
    if binary:
        hit = g.op("Greater", d, g.scalar(0.0, ctx.ftype))
        index = g.op("Squeeze", g.op("Cast", hit, to="int64"), axes=[1])
    else:
        index = g.op("ArgMax", d, axis=1, keepdims=0)
    cls = type(est).__name__
    loss = getattr(est, "loss", "log_loss") if cls == "SGDClassifier" else "log_loss"
    one = g.scalar(1.0, ctx.ftype)
    if loss == "log_loss":
        multinomial = cls == "LogisticRegression" and not binary and not _is_ovr(est)
        if multinomial:
            proba = g.op("Softmax", d, axis=1)
        else:
            p = g.op("Sigmoid", d)
            proba = (
                g.op("Concat", g.op("Sub", one, p), p, axis=1)
                if binary
                else _ovr_normalize(ctx, p, k)
            )
    elif loss == "modified_huber":
        p = g.op(
            "Div", g.op("Add", g.op("Clip", d, min=-1.0, max=1.0), one), g.scalar(2.0, ctx.ftype)
        )
        proba = (
            g.op("Concat", g.op("Sub", one, p), p, axis=1) if binary else _ovr_normalize(ctx, p, k)
        )
    else:
        ctx.warn(
            f"{cls}(loss={loss!r}) has no predict_proba; 'probabilities' is a one-hot of the label"
        )
        hot = g.op(
            "Equal", g.op("Unsqueeze", index, axes=[1]), g.const(np.arange(k, dtype=np.int64))
        )
        return label_head(
            ctx, index, g.op("Cast", hot, to=ctx.ftype.value), est.classes_, hard_proba=True
        )
    return label_head(ctx, index, proba, est.classes_)


def _is_ovr(est: Any) -> bool:
    """One-vs-rest LogisticRegression: ``multi_class="ovr"`` (before scikit-learn 1.8) or
    liblinear, which is always one-vs-rest (``multi_class`` may be "deprecated" in 1.5-1.7)."""
    return getattr(est, "multi_class", "deprecated") == "ovr" or est.solver == "liblinear"


_ESTIMATORS: dict[str, Estimator] = {
    "LinearRegression": _linear_regressor,
    "Ridge": _linear_regressor,
    "Lasso": _linear_regressor,
    "ElasticNet": _linear_regressor,
    "SGDRegressor": _linear_regressor,
    "LogisticRegression": _linear_classifier,
    "SGDClassifier": _linear_classifier,
}
