"""OOD Pool 3: modern tabular stacks (Polars-native features, skrub, gradient boosting).

1. Polars features with a static many-to-1 left join, ``when/then/otherwise``,
   ``.dt.hour()`` and ``replace`` feeding LightGBM (classifier and regressor), probed with
   join keys the lookup table has never seen.
2. skrub's documented ``TableVectorizer`` + ``HistGradientBoostingRegressor`` recipe on
   numeric, low-cardinality categorical and datetime columns.
3. A sweep of five deterministic mixed-type pipelines across scikit-learn, Polars,
   XGBoost and LightGBM, classification and regression.

Parity is checked on ``pipe[:-1].transform`` and on the full pipeline under
``verify="adversarial"`` in ``onnx-strict`` (``tests/ood/harness.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from tests.ood.harness import Builder, OodCase, print_result, run_case

pytestmark = pytest.mark.ood


class PolarsStep(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> PolarsStep:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True


# --------------------------------------------------------------------------- 1. join + LightGBM

ZONES = pl.DataFrame(
    {
        "zone": ["CBD", "NORTH", "SOUTH", "EAST", "WEST", "PORT"],
        "zone_density": [9.5, 4.2, 3.1, 5.0, 2.7, 1.2],
        "zone_kind": ["urban", "suburban", "suburban", "urban", "rural", "industrial"],
        "zone_floor": [3, 1, 1, 2, None, 0],
    }
)


class DeliveryFeatures(PolarsStep):
    """Fitted once with the static ``ZONES`` table; no statistics of the batch."""

    def __init__(self, zones: pl.DataFrame = ZONES) -> None:
        self.zones = zones

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        hour = pl.col("ordered_at").dt.hour()
        return (
            df.join(self.zones, on="zone", how="left")
            .with_columns(
                hour=hour,
                rush=pl.when(hour.is_between(7, 9))
                .then(2)
                .when(hour.is_between(16, 18))
                .then(1)
                .otherwise(0),
                kind_code=pl.col("zone_kind").replace_strict(
                    {"urban": 0, "suburban": 1, "rural": 2, "industrial": 3}, default=-1
                ),
                vehicle=pl.col("vehicle").replace({"ute": "van", "bike": "scooter"}),
                heavy=(pl.col("weight_kg") > 25).cast(pl.Int8),
                density=pl.col("zone_density").fill_null(0.0),
                km_per_density=pl.col("distance_km") / (pl.col("zone_density") + 1),
            )
            .select(
                "distance_km",
                "weight_kg",
                "hour",
                "rush",
                "kind_code",
                "heavy",
                "density",
                "km_per_density",
                "zone_floor",
                is_van=(pl.col("vehicle") == "van").cast(pl.Int8),
            )
        )


def _deliveries(n: int, rng: np.random.Generator) -> pl.DataFrame:
    start = datetime(2025, 1, 1)
    return pl.DataFrame(
        {
            "zone": rng.choice(ZONES["zone"].to_list(), n).tolist(),
            "ordered_at": [
                start + timedelta(minutes=int(m)) for m in rng.integers(0, 60 * 24 * 90, n)
            ],
            "distance_km": rng.gamma(2.0, 3.0, n),
            "weight_kg": rng.exponential(8.0, n),
            "vehicle": rng.choice(["van", "ute", "bike", "scooter", "truck"], n).tolist(),
        }
    )


def _delivery_probe() -> pl.DataFrame:
    df = _deliveries(40, np.random.default_rng(11))
    extra = pl.DataFrame(
        {
            "zone": ["MOON", None, "cbd", "", "PORT", "CBD "],  # unseen / null / near-miss keys
            "ordered_at": [
                datetime(1969, 12, 31, 23, 59),
                None,
                datetime(2024, 2, 29, 7),
                datetime(2100, 3, 1, 16, 30),
                datetime(1900, 1, 1, 8),
                datetime(2025, 6, 1, 18),
            ],
            "distance_km": [0.0, None, 500.0, -1.0, 3.0, 1e6],
            "weight_kg": [None, 0.0, 1000.0, 25.0, 25.000001, 5.0],
            "vehicle": ["hovercraft", None, "ute", "bike", "", "van"],
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


def delivery_join(task: str) -> OodCase:
    rng = np.random.default_rng(4)
    df = _deliveries(2000, rng)
    f = DeliveryFeatures().transform(df)
    minutes = (
        15
        + 4 * f["distance_km"].to_numpy()
        + 6 * f["rush"].to_numpy()
        + 3 * f["kind_code"].to_numpy()
        + rng.normal(0, 3, len(df))
    )
    if task == "classifier":
        model: Any = lgb.LGBMClassifier(n_estimators=40, num_leaves=15, verbose=-1)
        y: Any = (minutes > np.median(minutes)).astype(int)
    else:
        model = lgb.LGBMRegressor(n_estimators=40, num_leaves=15, verbose=-1)
        y = minutes
    pipe = Pipeline([("features", DeliveryFeatures()), ("model", model)]).fit(df, y)
    label = f"join + when/then + dt.hour + replace -> LGBM {task}"
    return OodCase(3, label, pipe, _delivery_probe())


# --------------------------------------------------------------------------- 2. skrub


def _employees(n: int, rng: np.random.Generator) -> pd.DataFrame:
    hired = (
        pd.to_datetime("1970-01-01")
        + pd.to_timedelta(rng.integers(0, 50 * 365, n), unit="D")
        + pd.to_timedelta(rng.integers(0, 24, n), unit="h")
    )
    df = pd.DataFrame(
        {
            "gender": rng.choice(["F", "M"], n),
            "department": rng.choice(["POL", "FRS", "HHS", "DOT", "LIB", "COR"], n),
            "assignment_category": rng.choice(["Fulltime-Regular", "Parttime-Regular"], n),
            "date_first_hired": hired,
            "year_first_hired": hired.year.astype("int64"),
            "overtime_hours": np.where(rng.random(n) < 0.1, np.nan, rng.exponential(50, n)),
        }
    ).astype({"gender": object, "department": object, "assignment_category": object})
    df.loc[rng.random(n) < 0.05, "department"] = None
    return df


def _employees_probe() -> pd.DataFrame:
    df = _employees(40, np.random.default_rng(12))
    extra = pd.DataFrame(
        {
            "gender": ["X", None, " ", "F"],
            "department": ["ZZZ", None, "N/A", "POL"],
            "assignment_category": ["Contractor", "Fulltime-Regular", None, ""],
            "date_first_hired": pd.to_datetime(
                [datetime(1969, 12, 31, 23), None, datetime(2024, 2, 29), datetime(2100, 3, 1)]
            ),
            "year_first_hired": [1969, 2030, 2024, 2100],
            "overtime_hours": [np.nan, 1e6, 0.0, -5.0],
        }
    ).astype({"gender": object, "department": object, "assignment_category": object})
    return pd.concat([df, extra], ignore_index=True)


def skrub_table_vectorizer() -> OodCase:
    rng = np.random.default_rng(5)
    df = _employees(1500, rng)
    y = (
        60_000
        + 15_000 * (df["assignment_category"] == "Fulltime-Regular")
        + 400 * (2020 - df["year_first_hired"])
        + 50 * df["overtime_hours"].fillna(0)
        + rng.normal(0, 3000, len(df))
    )
    pipe = make_pipeline(skrub.TableVectorizer(), HistGradientBoostingRegressor(max_iter=40))
    pipe.fit(df, y)
    label = "skrub TableVectorizer -> HistGradientBoostingRegressor"
    return OodCase(3, label, pipe, _employees_probe())


# --------------------------------------------------------------------------- 3. mixed sweep


def _shop(n: int, rng: np.random.Generator) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "channel": rng.choice([" Web", "store", "APP ", "web", "Store"], n).tolist(),
            "basket": rng.lognormal(3, 1, n),
            "items": rng.integers(1, 12, n),
            "member_since": rng.choice(
                ["2019-03-01", "2021-11-15", "2024-02-29", "bad", ""], n
            ).tolist(),
            "region": rng.choice(["N", "S", "E", "W"], n).tolist(),
        }
    )


def _shop_probe() -> pl.DataFrame:
    df = _shop(40, np.random.default_rng(13))
    extra = pl.DataFrame(
        {
            "channel": ["\u00a0web\t", None, "PHONE", ""],
            "basket": [None, 0.0, 1e9, -3.0],
            "items": [0, 1000, 1, 3],
            "member_since": ["1969-12-31", "2023-02-29", None, "2100-02-28"],
            "region": ["X", None, "N", ""],
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


class ShopFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        since = pl.col("member_since").str.strptime(pl.Date, "%Y-%m-%d", strict=False)
        return df.with_columns(
            channel=pl.col("channel").str.strip_chars().str.to_lowercase(),
            per_item=pl.col("basket") / pl.col("items"),
            member_year=since.dt.year(),
            member_weekday=since.dt.weekday(),
            region_code=pl.col("region").replace_strict(
                {"N": 0, "S": 1, "E": 2, "W": 3}, default=None
            ),
        ).drop("member_since")


def _sweep_shop_logreg(rng: np.random.Generator) -> OodCase:
    df = _shop(1200, rng)
    y = rng.integers(0, 3, len(df))
    pre = ColumnTransformer(
        [
            ("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"]),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                ["basket", "items", "per_item", "member_year", "member_weekday", "region_code"],
            ),
        ]
    )
    pipe = Pipeline(
        [("features", ShopFeatures()), ("pre", pre), ("model", LogisticRegression(max_iter=500))]
    )
    label = (
        "Polars (strip/lower fused into OneHotEncoder, strptime) -> LogisticRegression multiclass"
    )
    return OodCase(3, label, pipe.fit(df, y), _shop_probe())


def _sweep_pandas_xgb_multiclass(rng: np.random.Generator) -> OodCase:
    n = 1200
    df = pd.DataFrame(
        {
            "size": rng.choice(["S", "M", "L", "XL"], n).astype(object),
            "color": rng.choice(["red", "green", "blue"], n).astype(object),
            "price": np.where(rng.random(n) < 0.1, np.nan, rng.normal(50, 15, n)),
            "rating": rng.integers(1, 6, n).astype(float),
        }
    )
    y = (df["price"].fillna(50) > 55).astype(int) + (df["size"] == "XL").astype(int)
    pre = ColumnTransformer(
        [
            (
                "ord",
                OrdinalEncoder(
                    categories=[["S", "M", "L", "XL"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["size"],
            ),
            ("ohe", OneHotEncoder(handle_unknown="ignore"), ["color"]),
            ("num", SimpleImputer(strategy="mean"), ["price", "rating"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", xgb.XGBClassifier(n_estimators=30, max_depth=4))])
    probe = pd.concat(
        [
            df.head(40),
            pd.DataFrame(
                {
                    "size": ["XXL", None, "S"],
                    "color": ["pink", "red", None],
                    "price": [np.nan, 1e5, -10.0],
                    "rating": [0.0, 6.0, np.nan],
                }
            ).astype({"size": object, "color": object}),
        ],
        ignore_index=True,
    )
    label = "pandas -> ColumnTransformer -> XGBClassifier multi:softprob"
    return OodCase(3, label, pipe.fit(df, y), probe)


class VisitFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        ts = pl.col("visit").str.strptime(pl.Datetime("us"), "%Y-%m-%dT%H:%M:%SZ", strict=False)
        return df.select(
            hour=ts.dt.hour(),
            dow=ts.dt.weekday(),
            weekend=(ts.dt.weekday() >= 6).cast(pl.Int8),
            pages=pl.col("pages").clip(0, 200),
            dwell=pl.col("dwell_s").log1p(),
            ratio=pl.col("dwell_s") / pl.col("pages").cast(pl.Float64),
            source=pl.col("source").replace_strict({"ads": 1, "organic": 2, "email": 3}, default=0),
        )


def _visits(n: int, rng: np.random.Generator) -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    stamps = [
        (start + timedelta(seconds=int(s))).strftime("%Y-%m-%dT%H:%M:%SZ")
        for s in rng.integers(0, 120 * 86400, n)
    ]
    return pl.DataFrame(
        {
            "visit": stamps,
            "pages": rng.integers(1, 30, n),
            "dwell_s": rng.exponential(120, n),
            "source": rng.choice(["ads", "organic", "email", "social"], n).tolist(),
        }
    )


def _sweep_visits_lgbm_poisson(rng: np.random.Generator) -> OodCase:
    df = _visits(1500, rng)
    f = VisitFeatures().transform(df)
    y = rng.poisson(np.exp(0.5 + 0.05 * f["pages"].to_numpy() + 0.3 * f["weekend"].to_numpy()))
    pipe = Pipeline(
        [
            ("features", VisitFeatures()),
            ("model", lgb.LGBMRegressor(objective="poisson", n_estimators=40, verbose=-1)),
        ]
    )
    probe = pl.concat(
        [
            df.head(40),
            pl.DataFrame(
                {
                    "visit": [
                        "2024-02-29T23:59:60Z",
                        "2023-02-29T10:00:00Z",
                        "1969-12-31T23:59:59Z",
                        "garbage",
                        None,
                    ],
                    "pages": [0, 500, 1, 2, 3],
                    "dwell_s": [None, 0.0, 1e7, 5.0, 60.0],
                    "source": ["tv", None, "ads", "", "email"],
                },
                schema=df.schema,
            ),
        ]
    )
    label = "Polars (ISO strptime with Z, clip, log1p, replace_strict) -> LGBMRegressor poisson"
    return OodCase(3, label, pipe.fit(df, y), probe)


def _sweep_numpy_xgb_gamma(rng: np.random.Generator) -> OodCase:
    X = rng.normal(size=(1200, 5)) * [1, 10, 0.1, 100, 3]
    X[rng.random(X.shape) < 0.05] = np.nan
    y = np.exp(0.3 * np.nan_to_num(X[:, 0]) + 0.01 * np.nan_to_num(X[:, 1])) + 0.1
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", xgb.XGBRegressor(objective="reg:gamma", n_estimators=40)),
        ]
    )
    probe = np.vstack(
        [X[:40], [[np.nan] * 5, [1e6, -1e6, 0, 0, 0], [0, 0, 1e-300, -1e-300, np.inf]]]
    )
    probe = probe[~np.isinf(probe).any(axis=1)]  # StandardScaler rejects inf
    label = "numpy -> StandardScaler -> XGBRegressor reg:gamma"
    return OodCase(3, label, pipe.fit(X, y), probe)


class CreditFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            utilisation=pl.col("balance") / pl.col("limit"),
            late_any=pl.any_horizontal(pl.col("late_30") > 0, pl.col("late_60") > 0),
            late_total=pl.sum_horizontal("late_30", "late_60"),
            employment=pl.col("employment").str.strip_chars().str.to_uppercase(),
            income=pl.col("income").fill_null(pl.col("balance") * 2),
            band=pl.when(pl.col("age") < 25).then(0).when(pl.col("age") < 60).then(1).otherwise(2),
        ).with_columns(late_any=pl.col("late_any").cast(pl.Int8))


def _credit(n: int, rng: np.random.Generator) -> pl.DataFrame:
    df = pl.DataFrame(
        {
            "balance": rng.gamma(2, 2000, n),
            "limit": rng.choice([1000.0, 5000.0, 10000.0, 20000.0], n),
            "late_30": rng.poisson(0.3, n),
            "late_60": rng.poisson(0.1, n),
            "employment": rng.choice(
                ["salaried", " Self-Employed", "student ", "RETIRED"], n
            ).tolist(),
            "income": rng.lognormal(10.5, 0.5, n),
            "age": rng.integers(18, 90, n),
        }
    )
    return df.with_columns(income=pl.when(pl.int_range(n) % 11 == 0).then(None).otherwise("income"))


def _sweep_credit_lgbm_binary(rng: np.random.Generator) -> OodCase:
    df = _credit(1500, rng)
    f = CreditFeatures().transform(df)
    y = (
        f["utilisation"].to_numpy() + 0.5 * f["late_any"].to_numpy() + rng.normal(0, 0.3, len(df))
        > 0.6
    ).astype(int)
    pre = ColumnTransformer(
        [
            ("emp", OneHotEncoder(handle_unknown="ignore"), ["employment"]),
            (
                "num",
                "passthrough",
                ["utilisation", "late_any", "late_total", "income", "band", "age"],
            ),
        ]
    )
    model = lgb.LGBMClassifier(n_estimators=40, num_leaves=15, verbose=-1)
    pipe = Pipeline([("features", CreditFeatures()), ("pre", pre), ("model", model)])
    probe = pl.concat(
        [
            df.head(40),
            pl.DataFrame(
                {
                    "balance": [0.0, 1e7, None, 50.0],
                    "limit": [0.001, 1000.0, 5000.0, 1e9],
                    "late_30": [0, 99, 1, 0],
                    "late_60": [0, 0, 99, 1],
                    "employment": ["  STRASSE", "stra\u00dfe", None, "Unemployed"],
                    "income": [None, 0.0, 1e9, None],
                    "age": [0, 150, 25, 60],
                },
                schema=df.schema,
            ),
        ]
    )
    label = "Polars (horizontal ops, fill_null(expr), strip/upper fused into OHE) -> LGBMClassifier"
    return OodCase(3, label, pipe.fit(df, y), probe)


def polars_lambda() -> OodCase:
    """A FunctionTransformer wrapping a Polars lambda is a Polars step, not an opaque UDF."""
    rng = np.random.default_rng(6)
    df = _visits(800, rng)
    y = rng.normal(size=len(df))
    step = FunctionTransformer(
        lambda d: d.select(pages=pl.col("pages") * 2, dwell=pl.col("dwell_s").sqrt())
    )
    pipe = Pipeline([("features", step), ("model", lgb.LGBMRegressor(n_estimators=10, verbose=-1))])
    label = "FunctionTransformer(polars lambda) -> LGBMRegressor"
    return OodCase(3, label, pipe.fit(df, y), df.head(40))


SWEEP: dict[str, Callable[[np.random.Generator], OodCase]] = {
    "shop_logreg": _sweep_shop_logreg,
    "pandas_xgb_multiclass": _sweep_pandas_xgb_multiclass,
    "visits_lgbm_poisson": _sweep_visits_lgbm_poisson,
    "numpy_xgb_gamma": _sweep_numpy_xgb_gamma,
    "credit_lgbm_binary": _sweep_credit_lgbm_binary,
}


def _seeded(seed: int, sweep: Callable[[np.random.Generator], OodCase]) -> Builder:
    return lambda: sweep(np.random.default_rng(seed))


CASES: dict[str, Builder] = {
    "delivery_join_classifier": lambda: delivery_join("classifier"),
    "delivery_join_regressor": lambda: delivery_join("regressor"),
    "skrub_table_vectorizer": skrub_table_vectorizer,
    **{name: _seeded(100 + i, sweep) for i, (name, sweep) in enumerate(SWEEP.items())},
    "polars_lambda": polars_lambda,
}


@pytest.mark.parametrize("name", list(CASES))
def test_case(name: str) -> None:
    print_result(run_case(CASES[name]()))
