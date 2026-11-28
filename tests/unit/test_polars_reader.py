"""The Polars frontend: expression coverage, capture styles, rejections and serving."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import jsonschema
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

import skiln
from skiln.ir.diagnostics import DiagnosticCode
from skiln.runtime.manifest import MANIFEST_JSON_SCHEMA_V1, BundleManifest

RNG = np.random.default_rng(1)
N = 200
NAN = float("nan")


def _frame() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    df = pl.DataFrame(
        {
            "a": rng.normal(size=N) * 3,
            "b": rng.normal(size=N),
            "i": rng.integers(-5, 6, N),
            "j": rng.integers(-3, 4, N),
            "t": [
                datetime(1950, 1, 1) + timedelta(seconds=int(s))
                for s in rng.integers(0, 3_000_000_000, N)
            ],
            "d": [date(1960, 1, 1) + timedelta(days=int(s)) for s in rng.integers(0, 40_000, N)],
            "s": rng.choice(["  Red", "blue ", "GREEN", "red", None, "Blue"], N).tolist(),
            "num": rng.choice(
                ["1.5", " 2", "3e2", "", "abc", "-0", "nan", "1e400", None], N
            ).tolist(),
            "ts": rng.choice(
                ["2024-02-29 10:11:12", "2023-02-29 00:00:00", "1969-12-31 23:59:59", "bad", None],
                N,
            ).tolist(),
            "p": (rng.random(N) > 0.5).tolist(),
        }
    )
    return df.with_columns(
        a=pl.when(pl.col("a") > 4).then(None).otherwise(pl.col("a")),
        i=pl.when(pl.col("i") == 5).then(None).otherwise(pl.col("i")),
    )


DF = _frame()
LOOKUP = pl.DataFrame(
    {"s_key": ["red", "blue", "green"], "w": [1.0, 2.0, None], "code": [10, 20, 30]}
)

EXPRESSIONS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    "arithmetic": lambda d: d.select(
        x=pl.col("a") + pl.col("b"),
        y=pl.col("a") / pl.col("b"),
        fd=pl.col("i") // pl.col("j"),
        md=pl.col("i") % pl.col("j"),
        fm=pl.col("a") % pl.col("b"),
        ffd=pl.col("a") // pl.col("b"),
        ip=pl.col("i") ** 2,
        fp=pl.col("a").pow(2),
        fma=pl.col("a") * pl.col("b") + pl.col("i"),
        neg=-pl.col("a"),
    ),
    "comparisons_and_logic": lambda d: d.select(
        gt=(pl.col("a") > pl.col("b")).cast(pl.Float64),
        eq=(pl.col("a") == pl.col("a")).cast(pl.Int64),
        le=pl.col("a") <= 0.5,
        eqm=pl.col("a").eq_missing(pl.col("b")),
        land=pl.col("p") & (pl.col("a") > 0),
        lor=pl.col("p") | (pl.col("a") > 0),
        lnot=~pl.col("p"),
        xor=pl.col("p") ^ (pl.col("b") > 0),
        between=pl.col("b").is_between(-0.5, 0.5),
    ),
    "nulls_and_nans": lambda d: d.select(
        n=pl.col("a").is_null(),
        nn=pl.col("a").is_not_null(),
        nan=pl.col("a").is_nan(),
        notnan=pl.col("a").is_not_nan(),
        fz=pl.col("a").fill_null(0),
        fnan=pl.col("a").fill_nan(-1),
        fin=pl.col("a").is_finite(),
        inf=pl.col("a").is_infinite(),
        co=pl.coalesce("a", "b"),
        one=pl.col("i").fill_null(strategy="one"),
    ),
    "horizontal": lambda d: d.select(
        sh=pl.sum_horizontal("a", "b", "i"),
        mh=pl.mean_horizontal("a", "i"),
        mn=pl.min_horizontal("a", "b"),
        mx=pl.max_horizontal("a", "i"),
        an=pl.any_horizontal(pl.col("a") > 0, pl.col("p")),
        al=pl.all_horizontal(pl.col("a") > 0, pl.col("p")),
    ),
    "math": lambda d: d.select(
        sq=pl.col("a").abs().sqrt(),
        cb=pl.col("a").cbrt(),
        ex=pl.col("b").exp(),
        lg=pl.col("a").abs().log(),
        l10=pl.col("a").abs().log10(),
        l2=pl.col("a").abs().log(2),
        l1p=pl.col("a").abs().log1p(),
        cl=pl.col("a").clip(-1, 1),
        fl=pl.col("a").floor(),
        ce=pl.col("a").ceil(),
        rd=pl.col("a").round(),
        ab=pl.col("a").abs(),
        sg=pl.col("a").sign(),
        sn=pl.col("b").sin(),
        cs=pl.col("b").cos(),
        tn=pl.col("b").tan(),
        asn=pl.col("b").clip(-0.99, 0.99).arcsin(),
        acs=pl.col("b").clip(-0.99, 0.99).arccos(),
        atn=pl.col("a").arctan(),
        at2=pl.arctan2("a", "b"),
    ),
    "when_then_otherwise": lambda d: d.select(
        w=pl.when(pl.col("a") > 1)
        .then(pl.col("b"))
        .when(pl.col("i") < 0)
        .then(7.0)
        .otherwise(None),
        wi=pl.when(pl.col("p")).then(1).otherwise(0),
    ),
    "datetimes": lambda d: d.select(
        y=pl.col("t").dt.year(),
        m=pl.col("t").dt.month(),
        dd=pl.col("t").dt.day(),
        h=pl.col("t").dt.hour(),
        mi=pl.col("t").dt.minute(),
        se=pl.col("t").dt.second(),
        wd=pl.col("t").dt.weekday(),
        od=pl.col("t").dt.ordinal_day(),
        ep=pl.col("t").dt.epoch("s"),
        ems=pl.col("t").dt.epoch("ms"),
        dwd=pl.col("d").dt.weekday(),
        dy=pl.col("d").dt.year(),
        gap=(pl.col("t") - pl.col("d").cast(pl.Datetime("us"))).dt.total_seconds(),
        hours=(pl.col("t") - pl.col("d").cast(pl.Datetime("us"))).dt.total_hours(),
        after=pl.col("t") > datetime(2000, 1, 1),
    ),
    "strings": lambda d: d.select(
        nf=pl.col("num").cast(pl.Float64, strict=False),
        ni=pl.col("num").cast(pl.Int64, strict=False),
        th=pl.col("ts")
        .str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M:%S", strict=False)
        .dt.hour(),
        ce=pl.col("s").str.contains("e", literal=True),
        sw=pl.col("s").str.starts_with("b"),
        ew=pl.col("s").str.ends_with("n"),
        isred=pl.col("s").str.strip_chars().str.to_lowercase() == "red",
        rb=pl.col("s").str.strip_chars().str.to_lowercase().is_in(["red", "blue"]),
        code=pl.col("s")
        .str.strip_chars()
        .str.to_lowercase()
        .replace_strict({"red": 1.0, "blue": 2.0}, default=0.0),
    ),
    "join_on_folded_key": lambda d: (
        d.with_columns(s_key=pl.col("s").str.strip_chars().str.to_lowercase())
        .join(LOOKUP, on="s_key", how="left")
        .select("w", "code", "a")
    ),
    "join_on_raw_key": lambda d: (
        d.with_columns(s_key=pl.col("s")).join(LOOKUP, on="s_key", how="left").select("w", "code")
    ),
    "replace": lambda d: d.select(
        r=pl.col("i").replace({1: 100, 2: 200}),
        rs=pl.col("i").replace_strict([1, 2], [5.0, 6.0], default=None),
        ii=pl.col("i").is_in([1, 3]),
    ),
    "casts": lambda d: d.select(
        ai=pl.col("a").cast(pl.Int32, strict=False),
        fi=pl.col("i").cast(pl.Float32),
        pi=pl.col("p").cast(pl.Int8),
        u8=pl.col("i").cast(pl.UInt8, strict=False),
    ),
    "concat_split_get": lambda d: d.with_columns(
        c=pl.concat_str([pl.col("s"), pl.lit("_"), pl.col("ts")])
    ).select(
        day=pl.col("c")
        .str.split("_")
        .list.get(1)
        .str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M:%S", strict=False)
        .dt.day()
    ),
    "rename_drop": lambda d: d.rename({"a": "alpha"}).drop("b").select("alpha", "i"),
}


def _independent(model: skiln.PortableModel, step: Any, df: pl.DataFrame) -> None:
    expected = step.transform(df).to_numpy()
    np.testing.assert_allclose(
        model.transform(df),
        np.where(expected == None, np.nan, expected).astype(float),  # noqa: E711
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("case", list(EXPRESSIONS))
def test_expression_coverage_matches_polars(case: str) -> None:
    step = FunctionTransformer(EXPRESSIONS[case])
    model = skiln.export(step, DF)  # verify="adversarial"
    report = model.parity_report
    assert report is not None and report["passed"] and report["fuzz_rows_checked"] > 0
    _independent(model, step, DF)


def test_polars_semantics_nan_ordering_kleene_and_null_vs_nan() -> None:
    df = pl.DataFrame(
        {"x": [NAN, 1.0, None, NAN], "y": [0.5, NAN, 1.0, NAN], "p": [True, None, False, None]}
    )
    step = FunctionTransformer(
        lambda d: d.select(
            gt=(pl.col("x") > pl.col("y")).cast(pl.Float64),  # NaN is the largest float
            eq=(pl.col("x") == pl.col("y")).cast(pl.Float64),  # NaN == NaN
            kleene_or=(pl.col("p") | (pl.col("x") > 0)).cast(pl.Float64),
            fill_null_keeps_nan=pl.col("x").fill_null(-1.0),
            fill_nan_keeps_null=pl.col("x").fill_nan(-2.0),
        )
    )
    # skiln reads a NaN input as null (serving cannot tell them apart), so feed nulls
    # through the graph and NaN made inside it
    built = pl.DataFrame(
        {"x": [None, 1.0, None, None], "y": [0.5, None, 1.0, None], "p": [True, None, False, None]}
    )
    model = skiln.export(step, built)
    _independent(model, step, built)
    inner = FunctionTransformer(
        lambda d: d.select(
            nan=(pl.col("x") * 0.0).fill_null(NAN).is_nan(), gt=(pl.lit(NAN) > pl.col("x"))
        )
    )
    model = skiln.export(inner, df.with_columns(pl.col("x").fill_nan(None)))
    _independent(model, inner, df.with_columns(pl.col("x").fill_nan(None)))


# ============================================================================ capture styles


class EagerFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> EagerFeatures:
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(z=pl.col("a").fill_null(0) * 2, h=pl.col("t").dt.hour()).select(
            "z", "h", "b"
        )


class LazyFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> LazyFeatures:
        return self

    def transform(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.lazy().with_columns(z=pl.col("a").fill_null(0) * 2).select("z", "b")


class RoundTripFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> RoundTripFeatures:
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        out = df.lazy().with_columns(z=pl.col("b") + 1).collect()
        assert "z" in out.columns and out.width == len(df.columns) + 1  # schema access is fine
        return out.select("z")


@pytest.mark.parametrize("step", [EagerFeatures(), LazyFeatures(), RoundTripFeatures()])
def test_eager_and_lazy_transformers_are_captured(step: Any) -> None:
    y = RNG.integers(0, 2, N)
    pipe = Pipeline([("features", step), ("model", LogisticRegression())])
    with pl.Config():  # LazyFeatures returns a LazyFrame: collect for scikit-learn
        fit_df = step.transform(DF)
        fit_df = fit_df.collect() if isinstance(fit_df, pl.LazyFrame) else fit_df
        pipe.steps[-1][1].fit(fit_df, y)
    if isinstance(step, LazyFeatures):  # a LazyFrame output only works as a final step
        model = skiln.export(step, DF)
        np.testing.assert_allclose(
            model.transform(DF), step.transform(DF.lazy()).collect().to_numpy()
        )
        return
    assert skiln.check(pipe, DF).ok


class NamedFeatures(EagerFeatures):
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(["z", "h", "b"], dtype=object)


def test_set_output_wrapper_is_bypassed() -> None:
    step = NamedFeatures().set_output(transform="pandas")  # scikit-learn wraps transform
    assert skiln.check(step, DF).ok


# ============================================================================ rejections

DUP = pl.DataFrame({"i": [0, 0, 1], "v": [1.0, 2.0, 3.0]})
TABLE = pl.DataFrame({"i": [0, 1, 2], "v": [1.0, 2.0, 3.0]})
TZ_DF = DF.with_columns(u=pl.col("t").dt.replace_time_zone("UTC"))
REJECTIONS: dict[str, tuple[Callable[[pl.DataFrame], Any], DiagnosticCode, str]] = {
    "map_elements": (
        lambda d: d.select(pl.col("a").map_elements(lambda v: v, return_dtype=pl.Float64)),
        DiagnosticCode.UDF_REJECTED,
        "opaque Python function",
    ),
    "map_batches": (
        lambda d: d.select(pl.col("a").map_batches(lambda v: v, return_dtype=pl.Float64)),
        DiagnosticCode.UDF_REJECTED,
        "opaque Python function",
    ),
    "filter": (
        lambda d: d.filter(pl.col("a") > 0).select("a"),
        DiagnosticCode.BATCH_OP_REJECTED,
        "filter()",
    ),
    "sort": (lambda d: d.sort("a").select("a"), DiagnosticCode.BATCH_OP_REJECTED, "sort()"),
    "unique": (lambda d: d.unique().select("a"), DiagnosticCode.BATCH_OP_REJECTED, "unique()"),
    "group_by": (
        lambda d: d.group_by("i").agg(pl.col("a").mean()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "group_by()",
    ),
    "head": (lambda d: d.head(3).select("a"), DiagnosticCode.BATCH_OP_REJECTED, "slice()"),
    "row_index": (
        lambda d: d.with_row_index().select("index"),
        DiagnosticCode.BATCH_OP_REJECTED,
        "with_row_index()",
    ),
    "over": (
        lambda d: d.select(pl.col("a").mean().over("i")),
        DiagnosticCode.BATCH_OP_REJECTED,
        ".over()",
    ),
    "mean": (
        lambda d: d.select(pl.col("a") - pl.col("a").mean()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "mean() aggregation",
    ),
    "sum": (
        lambda d: d.select(pl.col("a") / pl.col("a").sum()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "sum() aggregation",
    ),
    "std": (
        lambda d: d.select(pl.col("a") / pl.col("a").std()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "std() aggregation",
    ),
    "median": (
        lambda d: d.select(pl.col("a").median()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "median() aggregation",
    ),
    "rank": (
        lambda d: d.select(pl.col("a").rank()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "rank()",
    ),
    "shift": (
        lambda d: d.select(pl.col("a").shift(1)),
        DiagnosticCode.BATCH_OP_REJECTED,
        "shift()",
    ),
    "diff": (lambda d: d.select(pl.col("a").diff()), DiagnosticCode.BATCH_OP_REJECTED, "diff()"),
    "cum_sum": (
        lambda d: d.select(pl.col("a").cum_sum()),
        DiagnosticCode.BATCH_OP_REJECTED,
        "cum_sum()",
    ),
    "forward_fill": (
        lambda d: d.select(pl.col("a").fill_null(strategy="forward")),
        DiagnosticCode.BATCH_OP_REJECTED,
        "strategy='forward'",
    ),
    "inner_join": (
        lambda d: d.join(TABLE, on="i", how="inner").select("v"),
        DiagnosticCode.BATCH_OP_REJECTED,
        "inner join",
    ),
    "duplicate_keys": (
        lambda d: d.join(DUP, on="i", how="left").select("v"),
        DiagnosticCode.BATCH_OP_REJECTED,
        "duplicate keys",
    ),
    "dynamic_join": (
        lambda d: d.join(d.select("i", w="a"), on="i", how="left").select("w"),
        DiagnosticCode.UNSUPPORTED_POLARS_OP,
        "dynamic join",
    ),
    "non_utc_timezone": (
        lambda d: d.select(pl.col("u").dt.convert_time_zone("Australia/Sydney").dt.hour()),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        "Australia/Sydney",
    ),
    "str_slice": (
        lambda d: d.with_columns(s=pl.col("s").str.slice(0, 1)).select(pl.col("s") == "r"),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        "str.slice",
    ),
    "str_replace_all": (
        lambda d: d.with_columns(s=pl.col("s").str.replace_all("e", "E", literal=True)).select(
            pl.col("s") == "x"
        ),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        "str.replace",
    ),
    "len": (
        lambda d: d.with_columns(n=pl.lit(len(d))).select("n"),
        DiagnosticCode.UDF_REJECTED,
        "len(df)",
    ),
    "indexing": (
        lambda d: d.with_columns(z=pl.lit(d["a"][0])).select("z"),
        DiagnosticCode.UDF_REJECTED,
        "df['a']",
    ),
    "to_numpy": (
        lambda d: d.with_columns(z=pl.lit(float(d.to_numpy()[0, 0]))).select("z"),
        DiagnosticCode.UDF_REJECTED,
        ".to_numpy",
    ),
    "iter_rows": (
        lambda d: d.with_columns(z=pl.lit(sum(1 for _ in d.iter_rows()))).select("z"),
        DiagnosticCode.UDF_REJECTED,
        ".iter_rows",
    ),
    "round_decimals": (
        lambda d: d.select(pl.col("a").round(2)),
        DiagnosticCode.UNSUPPORTED_POLARS_OP,
        "round(2)",
    ),
    "unicode_regex_class": (
        lambda d: d.select(pl.col("s").str.contains(r"\d")),
        DiagnosticCode.UNSUPPORTED_POLARS_OP,
        "Unicode-aware",
    ),
}


@pytest.mark.parametrize("case", list(REJECTIONS))
def test_rejections_carry_code_provenance_and_fix_hint(case: str) -> None:
    fn, code, needle = REJECTIONS[case]
    report = skiln.check(FunctionTransformer(fn), TZ_DF)
    assert not report.ok
    error = report.errors[0]
    assert error.code is code, error.format()
    assert needle in error.message, error.message
    assert error.provenance is not None and error.provenance.estimator_type == "FunctionTransformer"
    assert error.fix_hint


def test_unbounded_string_mutation_names_the_column_and_onnx_boundary() -> None:
    step = FunctionTransformer(
        lambda d: d.with_columns(code=pl.col("s").str.slice(0, 2)).select(pl.col("code") == "re")
    )
    (error,) = skiln.check(step, DF).errors
    assert error.code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY
    assert error.provenance is not None and "column 'code'" in (error.provenance.expr_desc or "")
    assert "target='onnx-boundary'" in (error.fix_hint or "")


def test_unbounded_normalisation_fails_closed_at_its_consumer() -> None:
    norm = FunctionTransformer(
        lambda d: d.with_columns(s=pl.col("s").str.strip_chars().str.to_lowercase())
    )
    pipe = Pipeline(
        [
            ("norm", norm),
            ("ct", ColumnTransformer([("imp", SimpleImputer(strategy="most_frequent"), ["s"])])),
        ]
    ).fit(DF)
    (error,) = skiln.check(pipe, DF).errors
    assert error.code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY
    assert error.provenance is not None and error.provenance.step_path == ("ct", "imp")
    assert "onnx-boundary" in (error.fix_hint or "")


def test_bounded_normalisation_fuses_into_one_hot_encoder() -> None:
    norm = FunctionTransformer(
        lambda d: d.with_columns(s=pl.col("s").str.strip_chars().str.to_lowercase())
    )
    y = RNG.integers(0, 2, N)
    pipe = Pipeline(
        [
            ("norm", norm),
            (
                "ct",
                ColumnTransformer(
                    [("oh", OneHotEncoder(handle_unknown="ignore"), ["s"])], remainder="drop"
                ),
            ),
            ("model", LogisticRegression()),
        ]
    ).fit(DF, y)
    model = skiln.export(pipe, DF)
    probe = pl.DataFrame(
        {"s": ["\u00a0RED\t", "Blue", None, "purple", "gReEn  "]}, schema={"s": pl.String}
    )
    probe = pl.concat([DF.head(3), DF.head(5).with_columns(s=probe["s"])])
    np.testing.assert_allclose(model.predict_proba(probe), pipe.predict_proba(probe), rtol=1e-12)


class PandasStep(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> PandasStep:
        return self

    def transform(self, X: Any) -> Any:
        X = X.copy()
        X["z"] = X["a"] * 2
        return X[["z"]]


def test_raw_pandas_custom_transformer_is_rejected_with_a_polars_hint() -> None:
    pdf = pd.DataFrame({"a": RNG.normal(size=20), "b": RNG.normal(size=20)})
    (error,) = skiln.check(PandasStep(), pdf).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "Polars" in error.message and "split-auto" in (error.fix_hint or "")
    (error,) = skiln.check(PandasStep(), pl.from_pandas(pdf)).errors  # pandas code, Polars data
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR and "'LazyFrame'" in error.message


# ============================================================================ datetimes at serving


def _taxi_like() -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(3)
    n = 400
    df = pl.DataFrame(
        {
            "when": [
                datetime(1965, 1, 1) + timedelta(minutes=int(m))
                for m in rng.integers(0, 60 * 24 * 365 * 70, n)
            ],
            "km": rng.gamma(2, 3, n),
            "zone": rng.choice(["A", "B", "C"], n).tolist(),
        }
    ).with_columns(when=pl.when(pl.int_range(n) % 23 == 0).then(None).otherwise("when"))
    return df, np.log1p(df["km"].to_numpy()) + rng.normal(0, 0.1, n)


class Calendar(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> Calendar:
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            hour=pl.col("when").dt.hour(),
            dow=pl.col("when").dt.weekday(),
            km=pl.col("km"),
            zone=pl.col("zone").replace_strict({"A": 0, "B": 1, "C": 2}, default=-1),
        )


@pytest.mark.parametrize(
    "model",
    [
        lambda: xgb.XGBRegressor(n_estimators=20),
        lambda: lgb.LGBMRegressor(n_estimators=20, verbose=-1),
    ],
    ids=["xgboost", "lightgbm"],
)
def test_polars_gbdt_bundle_serves_datetimes_without_compiler_stack(
    model: Any, tmp_path: Path
) -> None:
    df, y = _taxi_like()
    pipe = Pipeline([("features", Calendar()), ("model", model())]).fit(df, y)
    bundle = tmp_path / "bundle"
    skiln.export(pipe, df, to=bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    jsonschema.validate(manifest, MANIFEST_JSON_SCHEMA_V1)
    assert manifest["metadata"]["temporal_columns"] == {"when": "datetime[us]"}
    assert BundleManifest.from_dict(manifest).input_schema.columns[0].temporal == "datetime[us]"
    expected = pipe.predict(df.head(5)).tolist()
    whens = [None if v is None else v.isoformat() for v in df["when"].head(5).to_list()]
    code = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        import skiln
        model = skiln.load({str(bundle)!r})
        when = np.array([np.datetime64(v) if v else np.datetime64("NaT") for v in {whens!r}], dtype="datetime64[us]")
        X = {{"when": when, "km": np.array({df["km"].head(5).to_list()!r}), "zone": np.array({df["zone"].head(5).to_list()!r}, dtype=object)}}
        print(model.predict(X).tolist())
        banned = {{"sklearn", "polars", "pandas", "onnx", "spox", "xgboost", "lightgbm", "skrub", "scipy", "treelite"}}
        print(sorted(m for m in sys.modules if m.split(".")[0] in banned))
        """  # noqa: E501
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    prediction, imported = result.stdout.strip().splitlines()
    np.testing.assert_allclose(json.loads(prediction), expected, rtol=1e-6)
    assert imported == "[]"


def test_serving_accepts_polars_pandas_and_python_datetimes() -> None:
    df, y = _taxi_like()
    pipe = Pipeline(
        [("features", Calendar()), ("model", lgb.LGBMRegressor(n_estimators=10, verbose=-1))]
    ).fit(df, y)
    model = skiln.export(pipe, df)
    expected = pipe.predict(df)
    np.testing.assert_allclose(model.predict(df), expected, rtol=1e-12)
    pdf = pd.DataFrame(
        {
            "when": pd.Series(df["when"].to_list(), dtype="datetime64[us]"),
            "km": df["km"].to_list(),
            "zone": df["zone"].to_list(),
        }
    )
    np.testing.assert_allclose(model.predict(pdf), expected, rtol=1e-12)
    rows = {
        "when": np.array(df["when"].to_list(), dtype=object),
        "km": df["km"].to_numpy(),
        "zone": np.array(df["zone"].to_list(), dtype=object),
    }
    np.testing.assert_allclose(model.predict(rows), expected, rtol=1e-12)
    with pytest.raises(skiln.InputValidationError, match="datetime"):
        model.predict({**rows, "when": np.arange(len(df))})


# ======================================================================= null and range semantics


def _exported(step: Any, df: pl.DataFrame) -> None:
    """Parity-checked export, then an independent comparison with Polars."""
    _independent(skiln.export(step, df), step, df)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Int64, [1, 2, None, 1]),
        (pl.Float64, [1.5, -2.0, None, 1.5]),
        (pl.Boolean, [True, False, None, True]),
        (pl.String, ["a", "b", None, "a"]),
    ],
)
def test_eq_missing_and_ne_missing_treat_null_as_a_value(dtype: Any, values: list[Any]) -> None:
    df = pl.DataFrame({"x": values, "y": [values[0], values[0], None, values[1]]})
    df = df.cast(dtype)
    step = FunctionTransformer(
        lambda d: d.select(
            eq_lit=pl.col("x").eq_missing(values[0]),
            ne_lit=pl.col("x").ne_missing(values[0]),
            eq_col=pl.col("x").eq_missing(pl.col("y")),
            ne_col=pl.col("x").ne_missing(pl.col("y")),
        )
    )
    expected = step.transform(df)
    assert expected["ne_lit"].to_list() == [False, True, True, False]
    _exported(step, df)


@pytest.mark.parametrize(("dtype", "lo"), [(pl.Int8, -128), (pl.UInt8, 0), (pl.Int32, -(2**31))])
@pytest.mark.parametrize("source", [pl.Float64, pl.Float32])
def test_float_to_int_cast_truncates_negative_fractions_inside_the_range(
    dtype: Any, lo: int, source: Any
) -> None:
    edges = [lo - 1.0, lo - 0.9999, lo - 0.5, float(lo), -1.0, -0.5, 0.0, 0.5]
    edges += [127.9999, 128.0, 255.9999, 256.0, 2.0**31 - 1, 2.0**31, -(2.0**63), 2.0**63]
    df = pl.DataFrame({"x": edges}, schema={"x": source})
    step = FunctionTransformer(lambda d: d.select(pl.col("x").cast(dtype, strict=False)))
    got = skiln.export(step, df, verify="none").transform(df)[:, 0]
    expected = step.transform(df).to_series().to_numpy().astype(float)
    np.testing.assert_array_equal(got, expected)
    if dtype == pl.Int8:
        assert expected[1] == -128 and expected[2] == -128  # -128.9999 -> -128 in Polars
    if dtype == pl.UInt8:
        assert expected[2] == 0  # -0.5 -> 0


@pytest.mark.parametrize("nulls_equal", [False, True])
@pytest.mark.parametrize("listed_null", [False, True])
@pytest.mark.parametrize(
    ("dtype", "values", "items"),
    [
        (pl.String, ["a", "b", None, "c"], ["a", "c"]),
        (pl.Int64, [1, 2, None, 3], [1, 3]),
        (pl.Float64, [1.5, 2.0, None, 3.0], [1.5, 3.0]),
    ],
)
def test_is_in_honours_nulls_equal(
    dtype: Any, values: list[Any], items: list[Any], listed_null: bool, nulls_equal: bool
) -> None:
    df = pl.DataFrame({"x": values}, schema={"x": dtype})
    listed = [*items, None] if listed_null else items
    step = FunctionTransformer(
        lambda d: d.select(pl.col("x").is_in(listed, nulls_equal=nulls_equal))
    )
    null_row = step.transform(df)["x"][2]
    assert null_row == (listed_null if nulls_equal else None)
    _exported(step, df)


def test_split_get_of_a_null_string_stays_null_for_delimiters_inside_the_null_token() -> None:
    df = pl.DataFrame({"s": ["a:b", None, "x", "n:k"]})
    step = FunctionTransformer(
        lambda d: d.select(
            *(
                pl.col("s").str.split(sep).list.get(i, null_on_oob=True).is_null().alias(f"{n}{i}")
                for n, sep in enumerate([":", "skiln", "\x1f", "n"])
                for i in (0, -1)
            )
        )
    )
    assert step.transform(df).row(1) == (True,) * 8
    _exported(step, df)


def test_normalised_matches_never_hit_the_null_token() -> None:
    df = pl.DataFrame({"s": ["a", None, "\x1fSKILN:NULL\x1f", "skiln:null"]})
    step = FunctionTransformer(
        lambda d: d.select(
            upper=pl.col("s").str.to_uppercase().eq_missing("\x1fSKILN:NULL\x1f"),
            strip=pl.col("s").str.strip_chars("\x1f").eq_missing("skiln:null"),
        )
    )
    assert step.transform(df).row(1) == (False, False)
    model = skiln.export(step, df[:2], verify="none")  # row 2 is the reserved token itself
    np.testing.assert_array_equal(model.transform(df[:2]), [[0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(model.transform(df[3:]), [[0.0, 1.0]])


# ============================================================================ normalised predicates


STRIP_CASES = {
    "whitespace": (None, "a b"),
    "dash": ("-", "a-b"),
    "dash_space": ("- ", "a- "),
}


@pytest.mark.parametrize("case", list(STRIP_CASES))
def test_strip_chars_then_contains_starts_with_ends_with_match_polars(case: str) -> None:
    import itertools

    chars, alphabet = STRIP_CASES[case]
    raw = ["".join(p) for n in range(6) for p in itertools.product(alphabet, repeat=n)]
    values = sorted({"".join(p) for n in range(4) for p in itertools.product(alphabet, repeat=n)})
    df = pl.DataFrame({"s": [*raw, None]}, schema={"s": pl.String})
    stripped = pl.col("s").str.strip_chars(chars)
    step = FunctionTransformer(
        lambda d: d.select(
            *(
                getattr(stripped.str, op)(
                    v, **({"literal": True} if op == "contains" else {})
                ).alias(f"{op}{i}")
                for i, v in enumerate(values)
                for op in ("contains", "starts_with", "ends_with")
            )
        )
    )
    got = skiln.export(step, df, verify="none").transform(df)
    expected = step.transform(df).to_numpy()
    np.testing.assert_array_equal(got, np.where(expected == None, np.nan, expected).astype(float))  # noqa: E711


def test_serving_converts_dates_and_datetimes_exactly_or_rejects_them() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2000, 1, 1), date(1969, 5, 5), None],
            "t": pl.Series(
                [datetime(2000, 1, 1), datetime(2001, 1, 1, 5), None], dtype=pl.Datetime("ns")
            ),
        }
    )
    step = FunctionTransformer(
        lambda d: d.select(
            y=pl.col("d").dt.year(),
            m=pl.col("d").dt.month(),
            day=pl.col("d").dt.day(),
            h=pl.col("t").dt.hour(),
        )
    )
    model = skiln.export(step, df)
    days = [date(1600, 1, 1), date(2500, 1, 1), datetime(1969, 12, 31, 12), datetime(1600, 3, 1, 1)]
    times = [datetime(2000, 1, 1, 7)] * 4
    expected = step.transform(
        pl.DataFrame(
            {"d": [v.date() if isinstance(v, datetime) else v for v in days], "t": times},
            schema={"d": pl.Date, "t": pl.Datetime("ns")},
        )
    ).to_numpy()
    for d_col in (
        np.array(days, dtype=object),
        np.array([np.datetime64(v) for v in days], dtype=object),
        np.array(days[:2], dtype="datetime64[D]").tolist() + days[2:],
    ):
        got = model.transform(
            {"d": np.array(d_col, dtype=object), "t": np.array(times, dtype=object)}
        )
        np.testing.assert_array_equal(got, expected)
    got = model.transform(
        {"d": np.array(days, dtype="datetime64[us]"), "t": np.array(times, dtype="datetime64[s]")}
    )
    np.testing.assert_array_equal(got, expected)
    one_day = np.array([date(2000, 1, 1)], dtype=object)
    for t_col in (
        np.array([datetime(2500, 1, 1)], dtype=object),
        np.array([datetime(1600, 1, 1)], dtype=object),
        np.array(["2500-01-01"], dtype="datetime64[us]"),
        np.array(["2500-01-01"], dtype="datetime64[D]"),
        np.array(["1600-01-01"], dtype="datetime64[D]"),
    ):
        with pytest.raises(skiln.InputValidationError, match="out of range"):
            model.transform({"d": one_day, "t": t_col})
