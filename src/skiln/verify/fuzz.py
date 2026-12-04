"""Deterministic white-box adversarial rows for ``verify="adversarial"``.

Every probe row is a real sample row with one column replaced by a probe value, so a
failing row points at one column. Probes come from two places:

- **Columns** (``X_sample`` + ``InputSchema``): NaN, +-inf, -0.0/0.0, sample min/max/
  quantiles, values far outside the sample range, 1e-12 and 1e12 for floats; min/max,
  0, +-1 and int32/int64-scale values for integers; True/False for booleans; seen,
  unseen (``"__skiln_unseen__"``), empty, padded (``"  val\\t"``), re-cased and null
  strings.
- **The fitted pipeline** (white box): every tree split threshold ``t`` (scikit-learn
  trees, XGBoost and LightGBM) as ``t +- 1e-12``, ``nextafter(t, +-inf)``, ``t`` and, for
  trees that compare float32 X (scikit-learn forests, XGBoost), the float32 values on
  either side of ``t``; NaN on every split feature; XGBoost categorical split categories
  (labels, or codes with fractional, float32-rounding, negative, out-of-range and
  infinite neighbours); encoder categories
  (including infrequent ones), ``KBinsDiscretizer`` edges, ``SplineTransformer`` knots
  and out-of-range values, ``Binarizer`` thresholds, ``MinMaxScaler`` data range and
  near-zero values for ``PowerTransformer``. Thresholds are mapped back to raw input
  columns through column selection, imputers and affine scalers; a threshold behind a
  non-linear step is not probed.

Structural rows add an all-null row, all-True/all-False booleans and an exact duplicate.
The row budget is fixed (about 120 rows) and the choice of base rows uses a fixed seed,
so the same pipeline and sample always produce the same batch. Column probes are taken
round-robin, one rank at a time; each column's first ``LEAD`` probes are rotated by its
index so that a wide table still gets NaN, out-of-range, infinite and zero probes.

``in_domain`` then drops rows the fitted pipeline itself rejects (e.g. NaN without an
imputer, unknown categories with ``handle_unknown="error"``, Box-Cox on ``x <= 0``):
those are outside the model's domain, not parity failures.
"""

from __future__ import annotations

import datetime as _dt
import math
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from skiln.ir.schema import is_null, is_pandas, is_polars
from skiln.ir.types import DType, InputSchema
from skiln.verify.batch import build, cells, n_rows, take

SEED = 2026
COLUMN_BUDGET = 56
LEAD = 6
"""Each column's first ``LEAD`` probes are rotated by its index, so a wide table spreads
its column budget over NaN, out-of-range, infinite and zero probes instead of spending it
all on NaN."""
WHITE_BOX_BUDGET = 56
BOUNDARY_BUDGET = 48
MAX_BASE_ROWS = 32
EPS = 1e-12
UNSEEN = "__skiln_unseen__"
_INT32 = np.iinfo(np.int32)
_INT64 = np.iinfo(np.int64)
_FLOAT32_TREES = frozenset(
    {
        "DecisionTreeRegressor",
        "DecisionTreeClassifier",
        "ExtraTreeRegressor",
        "ExtraTreeClassifier",
        "RandomForestRegressor",
        "RandomForestClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
    }
)
_HIST_TREES = frozenset({"HistGradientBoostingRegressor", "HistGradientBoostingClassifier"})
_XGB = frozenset({"XGBRegressor", "XGBClassifier"})
"""XGBoost compares float32 X with float32 thresholds."""
_LGBM = frozenset({"LGBMRegressor", "LGBMClassifier"})


@dataclass(frozen=True)
class Probe:
    col: int
    value: Any
    kind: str


@dataclass
class FuzzBatch:
    rows: Any
    """The probe rows, in the sample's container type and column dtypes."""
    kinds: list[str]
    """The probe kind of each row (``"nan"``, ``"threshold"``, ``"unseen"``, ...)."""
    white_box_error: str | None = None
    """Why white-box probes are missing, if harvesting the fitted pipeline failed."""

    @property
    def n_rows(self) -> int:
        return len(self.kinds)


@contextmanager
def quiet() -> Iterator[None]:
    """Probe values legitimately overflow, divide by zero and trigger sklearn warnings."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yield


# ============================================================================ columns


@dataclass(frozen=True)
class _Column:
    kind: str
    """``f`` float, ``i`` integer, ``b`` boolean, ``s`` string."""
    nullable: bool
    null: Any
    lo: int
    hi: int
    """Integer bounds of the column's own dtype (``i`` only)."""
    values: np.ndarray[Any, Any]
    """The non-null sample values."""


def _native(sample: Any, name: str, j: int) -> tuple[Any, list[Any]]:
    """The column's native dtype and its values as Python objects."""
    if is_pandas(sample):
        series = sample[name]
        return series.dtype, list(series.astype(object))
    if is_polars(sample):
        series = sample[name]
        return series.dtype, series.to_list()
    arr = np.asarray(sample)
    return arr.dtype, list(arr[:, j])


def _int_bounds(dtype: Any) -> tuple[int, int]:
    name = str(getattr(dtype, "numpy_dtype", dtype))
    name = {"UInt8": "uint8", "UInt16": "uint16", "UInt32": "uint32", "UInt64": "uint64"}.get(
        name, name.lower()
    )
    try:
        info = np.iinfo(np.dtype(name))
    except TypeError:
        info = _INT64
    return max(int(info.min), int(_INT64.min)), min(int(info.max), int(_INT64.max))


def _columns(sample: Any, schema: InputSchema) -> list[_Column]:
    out = []
    for j, col in enumerate(schema.columns):
        dtype, raw = _native(sample, col.name, j)
        present = [v for v in raw if not is_null(v)]
        dname = str(dtype)
        null: Any = math.nan
        if col.temporal is not None:
            kind, nullable = "t", col.nullable
            null = None
        elif col.dtype is DType.STRING:
            kind = "s"
            nullable = col.nullable and not (isinstance(dtype, np.dtype) and dtype.kind == "U")
            nulls = [v for v in raw if is_null(v)]
            if is_polars(sample) or any(v is None for v in nulls):
                null = None  # match the null representation the pipeline was fitted on
        elif col.dtype is DType.BOOL:
            kind, nullable = "b", False
        elif col.dtype in (DType.INT64, DType.INT32):
            kind, nullable = "i", False
        elif dname.startswith(("Int", "UInt")) and not dname.startswith("Interval"):
            kind, nullable, null = "i", True, None  # nullable pandas/polars integers
        elif dname in ("boolean", "Boolean"):
            kind, nullable, null = "b", True, None
        else:
            kind, nullable = "f", True
            if is_polars(sample):  # a missing Polars float is null (NaN is a value there)
                null = None
        lo, hi = _int_bounds(dtype) if kind == "i" else (0, 0)
        values = np.empty(len(present), dtype=object)
        values[:] = present
        out.append(_Column(kind, nullable, null, lo, hi, values))
    return out


def _float_stats(values: np.ndarray[Any, Any]) -> tuple[float, float, float, float, float]:
    finite = np.array([float(v) for v in values], dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return 0.0, 1.0, 0.5, 0.25, 0.75
    q = np.quantile(finite, [0.0, 1.0, 0.5, 0.25, 0.75])
    return float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])


def _column_probes(j: int, col: _Column) -> list[Probe]:
    """Probes for column ``j``, most important first (the budget keeps a prefix; see
    ``LEAD``)."""
    vals: list[tuple[Any, str]] = []
    if col.nullable:
        vals.append((col.null, "nan" if col.kind == "f" and col.null is not None else "null"))
    if col.kind == "t":
        vals += _temporal_probes(col.values)
    if col.kind == "f":
        lo, hi, med, q1, q3 = _float_stats(col.values)
        span = max(hi - lo, 1.0)
        vals += [
            (hi + 10 * span, "above_range"), (lo - 10 * span, "below_range"),
            (math.inf, "inf"), (-math.inf, "-inf"), (-0.0, "-0.0"), (0.0, "zero"),
            (lo, "min"), (hi, "max"), (med, "median"), (EPS, "tiny"),
            (q1, "q25"), (q3, "q75"), (1e12, "huge"), (-1e12, "-huge"), (-EPS, "-tiny"),
        ]  # fmt: skip
    elif col.kind == "i":
        ints = [int(v) for v in col.values]
        lo, hi = (min(ints), max(ints)) if ints else (0, 1)
        med = int(np.median(ints)) if ints else 0
        vals += [
            (lo, "min"), (hi, "max"), (0, "zero"), (-1, "-one"), (1, "one"), (med, "median"),
            (int(_INT32.max), "int32_max"), (int(_INT32.min), "int32_min"),
            (2**53 + 1, "beyond_2_53"), (col.hi, "dtype_max"), (col.lo, "dtype_min"),
        ]  # fmt: skip
        vals = [(v, k) for v, k in vals if v is None or col.lo <= v <= col.hi]
    elif col.kind == "b":
        vals += [(True, "true"), (False, "false")]
    elif col.kind == "s":
        counts = Counter(str(v) for v in col.values)
        seen = [v for v, _ in counts.most_common(4)]
        vals += [(UNSEEN, "unseen"), ("", "empty")]
        if seen:
            top = seen[0]
            recased = top.upper() if top.upper() != top else top.lower()
            vals += [(f"  {top}\t", "whitespace"), (recased, "case")]
        vals += [(v, "seen") for v in seen]
    probes = _dedupe([Probe(j, v, k) for v, k in vals])
    lead, rest = probes[:LEAD], probes[LEAD:]
    k = j % len(lead) if lead else 0
    return lead[k:] + lead[:k] + rest


def _temporal_probes(values: np.ndarray[Any, Any]) -> list[tuple[Any, str]]:
    """Calendar edge cases (pre-1970, leap days, midnight) in the column's own type."""
    present = [v for v in values if hasattr(v, "year")]
    if not present:
        return []
    is_date = not hasattr(present[0], "hour")
    tz = getattr(present[0], "tzinfo", None)

    def make(year: int, month: int, day: int, hour: int = 0, minute: int = 0, sec: int = 0) -> Any:
        if is_date:
            return _dt.date(year, month, day)
        return _dt.datetime(year, month, day, hour, minute, sec, tzinfo=tz)  # the column's tz

    ordered = sorted(present)
    probes = [
        (make(1970, 1, 1), "epoch"),
        (make(1969, 12, 31, 23, 59, 59), "pre_epoch"),
        (make(2000, 2, 29, 12, 30, 15), "leap_day"),
        (make(2024, 2, 29, 23, 59, 59), "leap_day"),
        (make(2100, 3, 1), "century_non_leap"),
        (make(1900, 3, 1, 0, 0, 1), "pre_epoch"),
        (make(2023, 12, 31, 23, 59, 59), "year_end"),
        (ordered[0], "min"),
        (ordered[-1], "max"),
    ]
    return probes


def _dedupe(probes: list[Probe]) -> list[Probe]:
    seen: set[tuple[int, str]] = set()
    out = []
    for p in probes:
        key = (p.col, repr(p.value) if not isinstance(p.value, float) else repr(float(p.value)))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _round_robin(sources: list[list[Probe]], budget: int) -> list[Probe]:
    """Take one probe from each source in turn until ``budget`` probes are taken."""
    out: list[Probe] = []
    seen: set[tuple[int, str]] = set()
    rank = 0
    while len(out) < budget and any(rank < len(s) for s in sources):
        for source in sources:
            if rank < len(source) and len(out) < budget:
                p = source[rank]
                key = (p.col, repr(p.value))
                if key not in seen:
                    seen.add(key)
                    out.append(p)
        rank += 1
    return out


# ============================================================================ white box


@dataclass(frozen=True)
class _Affine:
    """A pipeline feature equal to ``a * raw[col] + b``."""

    col: int
    a: float = 1.0
    b: float = 0.0

    def then(self, a: float, b: float) -> _Affine | None:
        a2, b2 = a * self.a, a * self.b + b
        return _Affine(self.col, a2, b2) if math.isfinite(a2) and math.isfinite(b2) else None

    def raw(self, feature_value: float) -> float | None:
        """The raw input value that maps to ``feature_value``."""
        if self.a == 0:
            return None
        with np.errstate(all="ignore"):
            v = (float(feature_value) - self.b) / self.a
        return v if math.isfinite(v) else None


FeatureMap = list[_Affine | None] | None
"""Per pipeline feature, how it derives from a raw column; ``None`` if unknown."""


class _Harvest:
    def __init__(self, columns: list[_Column]) -> None:
        self.columns = columns
        self.sources: list[list[Probe]] = []

    def numeric(
        self, aff: _Affine | None, feature_values: Sequence[float], kind: str
    ) -> list[Probe]:
        """Probes at raw values mapping to ``feature_values`` through ``aff``."""
        if aff is None:
            return []
        col = self.columns[aff.col]
        out: list[Probe] = []
        for fv in feature_values:
            raw = aff.raw(fv)
            if raw is None:
                continue
            if col.kind == "f":
                out.append(Probe(aff.col, raw, kind))
            elif col.kind == "i":  # integer decision points either side of the value
                for v in {math.floor(raw), math.ceil(raw)}:
                    if col.lo <= v <= col.hi:
                        out.append(Probe(aff.col, int(v), kind))
        return out

    def nan(self, aff: _Affine | None) -> list[Probe]:
        if aff is None or not self.columns[aff.col].nullable:
            return []
        col = self.columns[aff.col]
        return [Probe(aff.col, col.null, "nan" if col.kind == "f" else "null")]

    def add(self, probes: list[Probe]) -> None:
        if probes:
            self.sources.append(_dedupe(probes))


def _width(est: Any) -> int | None:
    try:
        return len(est.get_feature_names_out())
    except Exception:  # not every estimator can name its outputs
        return None


def _unknown(est: Any) -> FeatureMap:
    w = _width(est)
    return None if w is None else [None] * w


def _scaled(in_map: FeatureMap, a: Any, b: Any) -> FeatureMap:
    if in_map is None:
        return None
    a = np.broadcast_to(np.asarray(a, dtype=np.float64), (len(in_map),))
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), (len(in_map),))
    return [
        None if m is None else m.then(float(ai), float(bi))
        for m, ai, bi in zip(in_map, a, b, strict=True)
    ]


def _safe_div(x: Any) -> np.ndarray[Any, Any]:
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return np.where(arr == 0, 1.0, 1.0 / np.where(arr == 0, 1.0, arr))


def _walk(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    """Harvest probes from ``est`` (fed ``in_map``) and return its output feature map."""
    if est is None or (isinstance(est, str) and est == "passthrough"):
        return in_map
    name = type(est).__name__
    walker = _WALKERS.get(name)
    if walker is not None:
        return walker(est, in_map, h)
    if name in _FLOAT32_TREES | _HIST_TREES | _XGB | _LGBM:
        _trees(est, in_map, h)
        return None
    return _unknown(est)


def _pipeline(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    out = in_map
    for _, step in est.steps:
        out = _walk(step, out, h)
    return out


def _column_transformer(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    slices = getattr(est, "output_indices_", {})
    width = max((s.stop for s in slices.values()), default=0)
    out: list[_Affine | None] = [None] * width
    weights = est.transformer_weights or {}
    for name, trans, _ in est.transformers_:
        if isinstance(trans, str) and trans == "drop":
            continue
        indices = list(est._transformer_to_input_indices.get(name, []))
        if not indices:  # never fitted: scikit-learn skips it
            continue
        sub = None if in_map is None else [in_map[i] for i in indices]
        sub_out = _walk(trans, sub, h)
        sl = slices.get(name)
        if sl is None or sub_out is None or len(sub_out) != sl.stop - sl.start:
            continue
        if name in weights:
            sub_out = _scaled(sub_out, weights[name], 0.0)
            assert sub_out is not None
        out[sl] = sub_out
    return out if in_map is not None else None


def _feature_union(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    out: list[_Affine | None] | None = []
    weights = est.transformer_weights or {}
    for name, trans in est.transformer_list:
        if isinstance(trans, str) and trans == "drop":
            continue
        sub = _walk(trans, in_map, h)  # every branch is harvested, even after an unknown one
        if sub is None or out is None:
            out = None
            continue
        if name in weights:
            sub = _scaled(sub, weights[name], 0.0)
            assert sub is not None
        out += sub
    return out


def _transformed_target(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    _walk(est.regressor_, in_map, h)
    return None


def _standard(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    n = len(in_map) if in_map is not None else 0
    mean = est.mean_ if est.with_mean and est.mean_ is not None else np.zeros(n)
    inv = _safe_div(est.scale_) if est.with_std and est.scale_ is not None else np.ones(n)
    return _scaled(in_map, inv, -np.asarray(mean) * inv)


def _min_max(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if in_map is not None:
        for aff, lo, hi in zip(in_map, est.data_min_, est.data_max_, strict=False):
            h.add(h.numeric(aff, [lo - EPS, lo, hi, hi + EPS], "minmax_range"))
    return _scaled(in_map, est.scale_, est.min_)


def _robust(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    n = len(in_map) if in_map is not None else 0
    center = est.center_ if est.with_centering else np.zeros(n)
    inv = _safe_div(est.scale_) if est.with_scaling else np.ones(n)
    return _scaled(in_map, inv, -np.asarray(center) * inv)


def _max_abs(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    return _scaled(in_map, _safe_div(est.scale_), 0.0)


def _imputer(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if in_map is None:
        return _unknown(est)
    mv = est.missing_values
    number = isinstance(mv, int | float | np.integer | np.floating)
    if number and not isinstance(mv, bool | np.bool_) and not math.isnan(mv):
        for aff in in_map:
            h.add(h.numeric(aff, [float(mv)], "missing_value"))
    stats = np.asarray(est.statistics_)
    keep = [
        est.keep_empty_features or not is_null(s) for s in stats
    ]  # dropped all-missing features
    out: list[_Affine | None] = [m for m, k in zip(in_map, keep, strict=False) if k]
    if est.add_indicator:
        out += [None] * len(est.indicator_.features_)
    return out


def _encoder(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if in_map is not None:
        infrequent = getattr(est, "infrequent_categories_", None) or [None] * len(in_map)
        for aff, cats, rare in zip(in_map, est.categories_, infrequent, strict=False):
            if aff is None:
                continue
            col = h.columns[aff.col]
            values = [c for c in cats if not is_null(c)][:6]
            values += [c for c in (rare if rare is not None else []) if not is_null(c)][:4]
            if col.kind == "s" and aff.a == 1 and aff.b == 0:
                probes = [Probe(aff.col, str(c), "category") for c in values]
                if any(is_null(c) for c in cats):
                    probes += h.nan(aff)
                h.add(probes)
            elif col.kind in "fi":
                nums = [float(c) for c in values if isinstance(c, int | float | np.number)]
                h.add(h.numeric(aff, nums, "category") + (h.nan(aff) if col.kind == "f" else []))
    return _unknown(est)


def _kbins(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if in_map is not None:
        for aff, edges in zip(in_map, est.bin_edges_, strict=False):
            vals = [
                v for e in np.asarray(edges, dtype=np.float64)[:8] for v in (e, e - EPS, e + EPS)
            ]
            h.add(h.numeric(aff, vals, "bin_edge"))
    return _unknown(est)


def _spline(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if in_map is not None:
        k = int(est.degree)
        for aff, spl in zip(in_map, est.bsplines_, strict=False):
            knots = np.asarray(spl.t, dtype=np.float64)
            base = knots[k : len(knots) - k] if len(knots) > 2 * k else knots
            lo, hi = float(base[0]), float(base[-1])
            span = max(hi - lo, EPS)
            vals = [lo - EPS, hi + EPS, lo - span, hi + span, lo - 3.5 * span, hi + 3.5 * span]
            vals += [v for t in base[:8] for v in (t, t - EPS, t + EPS)]
            h.add(h.numeric(aff, vals, "spline_knot"))
    return _unknown(est)


def _binarizer(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    t = float(est.threshold)
    for aff in in_map or []:
        h.add(h.numeric(aff, [t, t - EPS, t + EPS], "binarizer_threshold"))
    return _unknown(est)


def _power(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    if est.method == "box-cox":
        vals = [EPS, 1e-300, float(np.nextafter(0.0, 1.0)), 0.0, -EPS]
    else:
        vals = [0.0, -0.0, EPS, -EPS, 1.0, -1.0]
    for aff in in_map or []:
        h.add(h.numeric(aff, vals, "power_domain"))
    return _unknown(est)


def _function(est: Any, in_map: FeatureMap, h: _Harvest) -> FeatureMap:
    return in_map if est.func is None else _unknown(est)


_WALKERS: dict[str, Callable[[Any, FeatureMap, _Harvest], FeatureMap]] = {
    "Pipeline": _pipeline,
    "ColumnTransformer": _column_transformer,
    "FeatureUnion": _feature_union,
    "TransformedTargetRegressor": _transformed_target,
    "StandardScaler": _standard,
    "MinMaxScaler": _min_max,
    "RobustScaler": _robust,
    "MaxAbsScaler": _max_abs,
    "SimpleImputer": _imputer,
    "OneHotEncoder": _encoder,
    "OrdinalEncoder": _encoder,
    "TargetEncoder": _encoder,
    "KBinsDiscretizer": _kbins,
    "SplineTransformer": _spline,
    "Binarizer": _binarizer,
    "PowerTransformer": _power,
    "FunctionTransformer": _function,
}


def tree_splits(est: Any) -> list[tuple[float, int, float]]:
    """``(traffic share, feature, threshold)`` of every numeric split, busiest first."""
    name = type(est).__name__
    out: list[tuple[float, int, float]] = []
    if name in _XGB:
        out = _xgb_splits(est)
    elif name in _LGBM:
        out = _lgbm_splits(est)
    elif name in _HIST_TREES:
        for iteration in est._predictors:
            for predictor in iteration:
                nodes = predictor.nodes
                interior = ~nodes["is_leaf"].astype(bool)
                if "is_categorical" in nodes.dtype.names:
                    interior &= ~nodes["is_categorical"].astype(bool)
                total = max(float(nodes["count"][0]), 1.0)
                for i in np.flatnonzero(interior):
                    out.append(
                        (
                            float(nodes["count"][i]) / total,
                            int(nodes["feature_idx"][i]),
                            float(nodes["num_threshold"][i]),
                        )
                    )
    else:
        members = getattr(est, "estimators_", None)
        trees = [est] if members is None else list(np.asarray(members, dtype=object).ravel())
        for member in trees:
            tree = member.tree_
            interior = np.flatnonzero(tree.children_left != -1)
            total = max(float(tree.n_node_samples[0]), 1.0)
            for i in interior:
                out.append(
                    (
                        float(tree.n_node_samples[i]) / total,
                        int(tree.feature[i]),
                        float(tree.threshold[i]),
                    )
                )
    out.sort(key=lambda s: -s[0])
    return out


def _xgb_splits(est: Any) -> list[tuple[float, int, float]]:
    from skiln.frontends.trees import xgb_model

    out = []
    for tree in xgb_model(est)["trees"]:
        left = np.asarray(tree["left_children"])
        hess = np.asarray(tree["sum_hessian"], dtype=np.float64)
        total = max(float(hess[0]), 1e-300)
        thresholds = np.asarray(tree["split_conditions"], dtype=np.float32).astype(np.float64)
        numeric = np.asarray(tree.get("split_type", np.zeros(len(left))), dtype=np.int64) == 0
        for i in np.flatnonzero((left != -1) & numeric):
            out.append((hess[i] / total, int(tree["split_indices"][i]), float(thresholds[i])))
    return out


def _xgb_categories(est: Any, in_map: list[_Affine | None], h: _Harvest) -> None:
    """Probes for XGBoost's native categorical splits: every split category (a label of a
    string column, else the code with fractional, float32-rounding, negative, out-of-range
    and infinite neighbours) and the null that takes ``default_left``."""
    from skiln.frontends.trees import (
        XGB_MAX_CATEGORY,
        xgb_category_sets,
        xgb_model,
        xgb_vocabularies,
    )

    model = xgb_model(est)
    codes: dict[int, set[int]] = {}
    for tree in model["trees"]:
        for node, cats in xgb_category_sets(tree).items():
            codes.setdefault(int(tree["split_indices"][node]), set()).update(cats)
    vocabularies = xgb_vocabularies(model) if codes else []
    for feature, used in sorted(codes.items()):
        aff = in_map[feature] if feature < len(in_map) else None
        if aff is None:
            continue
        col = h.columns[aff.col]
        if col.kind == "s":
            vocab = vocabularies[feature] if feature < len(vocabularies) else None
            labels = [vocab[c] for c in sorted(used) if vocab is not None and c < len(vocab)]
            h.add([Probe(aff.col, v, "category") for v in labels] + h.nan(aff))
            continue
        top = max(used, default=-1)
        values = [-1.0, -0.5, float(top + 1), float(XGB_MAX_CATEGORY)]
        for c in sorted(used)[:8]:
            below = float(np.nextafter(float(c), -math.inf))  # float32 rounds it up to c
            values += [float(c), c + 0.5, below, float(np.nextafter(float(c + 1), -math.inf))]
        h.add(h.numeric(aff, values, "category") + h.nan(aff))


def _lgbm_splits(est: Any) -> list[tuple[float, int, float]]:
    from skiln.frontends.trees import LGBM_ZERO, lgbm_model, lgbm_threshold

    out: list[tuple[float, int, float]] = []
    for info in lgbm_model(est)["tree_info"]:
        root = info["tree_structure"]
        total = max(float(root.get("internal_count", 1)), 1.0)
        stack = [root]
        while stack:
            node = stack.pop()
            if "leaf_value" in node:
                continue
            if node.get("decision_type") == "<=":
                share = float(node.get("internal_count", 0)) / total
                feature = int(node["split_feature"])
                t = float(node["threshold"])
                out.append((share, feature, t))
                if node.get("missing_type") == "Zero":  # |x| <= 1e-35 counts as missing
                    out += [(share, feature, LGBM_ZERO), (share, feature, -LGBM_ZERO)]
                elif lgbm_threshold(t) != t:  # the adjusted boundary the graph compares to
                    out.append((share, feature, lgbm_threshold(t)))
            stack += [node["left_child"], node["right_child"]]
    return out


def threshold_values(t: float, float32_input: bool) -> list[float]:
    """Feature values around one split threshold ``t``."""
    vals = [t, float(np.nextafter(t, -np.inf)), float(np.nextafter(t, np.inf))]
    if float32_input:  # the float32 values either side of t: the real decision points
        with np.errstate(over="ignore"):
            t32 = np.float32(t)
        below = t32 if float(t32) <= t else np.nextafter(t32, np.float32(-np.inf))
        above = np.nextafter(below, np.float32(np.inf))
        vals += [float(np.nextafter(below, np.float32(-np.inf))), float(below), float(above)]
    return [*vals, t - EPS, t + EPS]


def _trees(est: Any, in_map: FeatureMap, h: _Harvest) -> None:
    if in_map is None:
        return
    if type(est).__name__ in _XGB:
        _xgb_categories(est, in_map, h)
    splits = tree_splits(est)
    float32_input = type(est).__name__ in _FLOAT32_TREES | _XGB
    probes: list[Probe] = []
    for feature in dict.fromkeys(f for _, f, _ in splits):  # NaN on each split feature
        if feature < len(in_map):
            probes += h.nan(in_map[feature])
    seen: set[tuple[int, float]] = set()
    for _, feature, t in splits:
        if (feature, t) in seen or feature >= len(in_map) or len(seen) >= 24:
            continue
        seen.add((feature, t))
        probes += h.numeric(in_map[feature], threshold_values(t, float32_input), "threshold")
    h.add(probes)


# ============================================================================ batch


def generate(
    pipeline: Any,
    sample: Any,
    schema: InputSchema,
    *,
    seed: int = SEED,
    boundary: Any = None,
) -> FuzzBatch:
    """The adversarial batch for ``pipeline`` (deterministic for a given ``seed``).

    ``boundary`` (a ``runtime.boundary.Boundary``) adds probes aimed at its ops."""
    n_sample = n_rows(sample)
    if n_sample == 0:  # infer_schema rejects empty samples; nothing to perturb
        return FuzzBatch(take(sample, []), [])
    columns = _columns(sample, schema)
    n_base = max(1, min(MAX_BASE_ROWS, n_sample))
    bases = [cells(sample, schema, i) for i in range(n_base)]
    rng = np.random.default_rng(seed)

    column_sources = [_column_probes(j, c) for j, c in enumerate(columns)]
    harvest = _Harvest(columns)
    white_box_error = None
    try:
        _walk(pipeline, [_Affine(j) for j in range(len(columns))], harvest)
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
        # shortcut: an unexpected fitted layout loses the white-box probes (reported in
        # parity_report["fuzz_white_box_error"]) instead of failing the export
        white_box_error = f"{type(exc).__name__}: {exc}"
    probes = _round_robin(column_sources, COLUMN_BUDGET)
    probes += _round_robin(harvest.sources, WHITE_BOX_BUDGET)
    if boundary is not None:
        probes += _round_robin(_boundary_probes(boundary, schema, columns), BOUNDARY_BUDGET)

    rows: list[list[Any]] = []
    kinds: list[str] = []
    for p in probes:
        row = list(bases[int(rng.integers(n_base))])
        row[p.col] = p.value
        rows.append(row)
        kinds.append(p.kind)
    for row, kind in _structural(bases[0], columns):
        rows.append(row)
        kinds.append(kind)
    batch, kept = build(sample, schema, rows)
    return FuzzBatch(batch, [kinds[i] for i in kept], white_box_error)


_TRICKY_STRINGS = (
    "  \u00c4\u03a3 \U0001f600 a-b  ",  # Unicode, emoji, internal and edge spaces
    "\u00a0\t \u3000",  # non-ASCII whitespace only
    "\u039f\u0394\u039f\u03a3",  # final sigma
    "a.b*c$1(x)[y]",  # regex metacharacters
    "\u0130stanbul \u00df \ufb00",  # multi-character case mappings
    " ",
)
_PROBE_DATES = (
    _dt.datetime(2020, 2, 29, 13, 5, 9),
    _dt.datetime(1969, 12, 31, 23, 59, 59),
    _dt.datetime(2000, 1, 1, 0, 0, 0),
    _dt.datetime(1999, 12, 31, 12, 0, 0),
    _dt.datetime(2021, 4, 30, 1, 30, 0),
)


def _boundary_probes(
    boundary: Any, schema: InputSchema, columns: list[_Column]
) -> list[list[Probe]]:
    """Probes for the raw columns ``boundary`` reads: tricky Unicode strings, the literal
    replace patterns, dates rendered in each strptime format (plus invalid and padded
    variants) and wall times next to each time zone's DST transitions."""
    index = {name: j for j, name in enumerate(schema.names)}
    out: list[list[Probe]] = []
    for spec in boundary.outputs:
        j = index[spec.source]
        col = columns[j]
        probes: list[Probe] = []
        if col.kind == "s":
            probes += [Probe(j, v, "boundary_unicode") for v in _TRICKY_STRINGS]
            for op in spec.ops:
                if op["op"] == "replace" and op["pattern"]:
                    pat = op["pattern"]
                    probes += [Probe(j, v, "boundary_pattern") for v in (pat, f"x{pat}{pat}y")]
                elif op["op"] == "strptime":
                    probes += [Probe(j, v, "boundary_date") for v in _date_strings(op)]
        elif col.kind == "t":
            zones = [op["time_zone"] for op in spec.ops if op.get("time_zone") not in (None, "UTC")]
            tz = getattr(
                next((v for v in col.values if hasattr(v, "tzinfo")), None), "tzinfo", None
            )
            for zone in zones:
                probes += [Probe(j, v, "boundary_dst") for v in _dst_walls(zone, tz)]
        out.append(_dedupe(probes))
    return out


def _date_strings(op: dict[str, Any]) -> list[str]:
    """Dates rendered in a strptime format: valid ones, a day past the month's end, padded
    and re-cased variants, and the DST edges of its time zone."""
    fmt = op["format"].replace("%.f", ".%f").replace("%.3f", ".%f").replace("%.6f", ".%f")
    fmt = fmt.replace("%.9f", ".%f").replace("%3f", "%f").replace("%6f", "%f").replace("%9f", "%f")
    dates = list(_PROBE_DATES)
    if op["time_zone"] not in (None, "UTC"):
        dates += _dst_walls(op["time_zone"], None)
    out: list[str] = []
    for d in dates:
        try:
            text = d.strftime(fmt)
        except ValueError:
            continue
        out += [text, f" {text}", f"{text} ", text.upper(), text.lower()]
    try:
        april = _dt.datetime(2021, 4, 30).strftime(fmt)
        out.append(april.replace("30", "31", 1))  # 31 April
        out.append(_dt.datetime(2021, 2, 28).strftime(fmt).replace("28", "29", 1))
    except ValueError:
        pass
    return out


def _dst_walls(zone: str, tz: Any) -> list[_dt.datetime]:
    """Wall-clock times inside and next to ``zone``'s 2020 DST gaps and folds (naive, or in
    the column's own ``tz``)."""
    try:
        from zoneinfo import ZoneInfo

        info = ZoneInfo(zone)
    except Exception:  # an unknown zone: the boundary spec rejects it anyway
        return []
    out: list[_dt.datetime] = []
    utc = _dt.datetime(2020, 1, 1, tzinfo=_dt.UTC)
    previous = utc.astimezone(info).utcoffset()
    for hour in range(0, 366 * 24, 1):
        t = utc + _dt.timedelta(hours=hour)
        offset = t.astimezone(info).utcoffset()
        if offset != previous:
            wall = t.astimezone(info).replace(tzinfo=None)
            for delta in (-90, -30, 0, 30, 90):
                out.append(wall + _dt.timedelta(minutes=delta))
            previous = offset
    if tz is not None:
        out = [w.replace(tzinfo=_dt.UTC).astimezone(tz) for w in out]
    return out[:20]


def _structural(base: list[Any], columns: list[_Column]) -> list[tuple[list[Any], str]]:
    out = [(list(base), "duplicate"), (list(base), "duplicate")]
    if any(c.nullable for c in columns):
        out.append(
            ([c.null if c.nullable else v for c, v in zip(columns, base, strict=True)], "all_null")
        )
    bools = [j for j, c in enumerate(columns) if c.kind == "b"]
    for value, kind in ((True, "all_true"), (False, "all_false")):
        if bools:
            row = list(base)
            for j in bools:
                row[j] = value
            out.append((row, kind))
    if len(bools) > 1:
        row = list(base)
        for k, j in enumerate(bools):
            row[j] = k % 2 == 0
        out.append((row, "mixed_bool"))
    return out


def rejects(exc: BaseException) -> bool:
    """An exception by which the source pipeline rejects an input: ``ValueError`` /
    ``TypeError`` (scikit-learn, pandas, NumPy) or a Polars error (e.g. ``str.strptime(
    strict=True)`` on an unparseable string, an ambiguous local time)."""
    if isinstance(exc, ValueError | TypeError):
        return True
    return any(c.__module__.startswith("polars") for c in type(exc).__mro__)


def in_domain(run: Callable[[Any], Any], batch: Any) -> list[int]:
    """Rows of ``batch`` the fitted pipeline accepts (``run`` raises on the others, see
    ``rejects``). Tries the whole batch first, then halves of rejected batches."""

    def accepted(rows: list[int]) -> list[int]:
        try:
            with quiet():
                run(take(batch, rows))
            return rows
        except Exception as exc:
            if not rejects(exc):
                raise
            if len(rows) == 1:
                return []
            mid = len(rows) // 2
            return accepted(rows[:mid]) + accepted(rows[mid:])

    n = n_rows(batch)
    return accepted(list(range(n))) if n else []
