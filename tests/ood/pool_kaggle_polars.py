"""OOD Pool 2: Kaggle-style pipelines whose feature engineering is a Polars step.

Four classic competitions on deterministic synthetic data (no network): NYC Taxi Trip
Duration, Ames Housing, Telco Customer Churn and Spaceship Titanic. Each pipeline starts
with an ordinary scikit-learn transformer whose ``transform`` is written in Polars (eager
``DataFrame`` style), so users never import skiln in their feature code. Probe rows leave
the training distribution: nulls in every column, unseen categories, malformed strings,
pre-1970 timestamps, coordinates and amounts far outside the training range.

Both ``pipe[:-1].transform`` and the full pipeline must match under
``verify="adversarial"`` in ``onnx-strict`` (see ``tests/ood/conftest.py``).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

pytestmark = pytest.mark.ood


def _report(name: str, results: list[Any]) -> None:
    print(f"\n[OOD pool 2] {name}")
    for r in results:
        print(f"  {r}")


class PolarsStep(BaseEstimator, TransformerMixin):
    """Base for the feature steps below: stateless, fitted by construction."""

    def fit(self, X: Any, y: Any = None) -> PolarsStep:
        return self

    def __sklearn_is_fitted__(self) -> bool:  # stateless: Pipeline(...)[:k] may end here
        return True


# --------------------------------------------------------------------------- NYC Taxi

EARTH_KM = 6371.0


class TaxiFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        rad = np.pi / 180
        lat1, lon1 = pl.col("pickup_latitude") * rad, pl.col("pickup_longitude") * rad
        lat2, lon2 = pl.col("dropoff_latitude") * rad, pl.col("dropoff_longitude") * rad
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = (dlat / 2).sin() ** 2 + lat1.cos() * lat2.cos() * (dlon / 2).sin() ** 2
        bearing = pl.arctan2(
            dlon.sin() * lat2.cos(), lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos()
        )
        return df.select(
            haversine_km=2 * EARTH_KM * a.sqrt().arcsin(),
            manhattan_km=EARTH_KM * (dlat.abs() + dlon.abs()),
            bearing_deg=bearing * (180 / np.pi),
            hour=pl.col("pickup_datetime").dt.hour(),
            weekday=pl.col("pickup_datetime").dt.weekday(),
            passengers=pl.col("passenger_count").fill_null(1),
            vendor=pl.col("vendor_id"),
            stored=(pl.col("store_and_fwd_flag") == "Y").cast(pl.Int8),
        )


def _taxi(n: int, rng: np.random.Generator) -> pl.DataFrame:
    start = datetime(2016, 1, 1)
    return pl.DataFrame(
        {
            "vendor_id": rng.choice([1, 2], n),
            "pickup_datetime": [
                start + timedelta(seconds=int(s)) for s in rng.integers(0, 182 * 86400, n)
            ],
            "passenger_count": rng.choice([1, 1, 1, 2, 3, 5], n),
            "pickup_longitude": rng.normal(-73.97, 0.03, n),
            "pickup_latitude": rng.normal(40.75, 0.025, n),
            "dropoff_longitude": rng.normal(-73.97, 0.035, n),
            "dropoff_latitude": rng.normal(40.75, 0.03, n),
            "store_and_fwd_flag": rng.choice(["N", "Y"], n, p=[0.99, 0.01]).tolist(),
        }
    )


def _taxi_probe() -> pl.DataFrame:
    df = _taxi(40, np.random.default_rng(7))
    return pl.concat(
        [
            df,
            pl.DataFrame(
                {
                    "vendor_id": [1, 2, 1, 2, 1, 2],
                    "pickup_datetime": [
                        datetime(1969, 12, 31, 23, 59, 59),
                        datetime(1900, 3, 1, 4),
                        datetime(2024, 2, 29, 18),
                        None,
                        datetime(2100, 3, 1),
                        datetime(2016, 6, 30),
                    ],
                    "passenger_count": [None, 9, 0, 1, None, 2],
                    # not exactly antipodal: atan2's +-180 degree branch cut turns a last-bit
                    # sin() difference into a 360 degree jump (README: known limitations)
                    "pickup_longitude": [-74.0, None, -121.9, -73.9, 0.0, -179.5],
                    "pickup_latitude": [40.7, 40.7, 37.3, None, 0.0, 89.9],
                    "dropoff_longitude": [-73.9, -73.9, -73.9, -73.9, 179.9, 179.25],
                    "dropoff_latitude": [40.8, 40.8, 40.8, 40.8, -89.9, -89.9],
                    "store_and_fwd_flag": ["Y", None, "?", "N", "y", ""],
                },
                schema=df.schema,
            ),
        ]
    )


@pytest.fixture(scope="module")
def taxi() -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    df = _taxi(1500, rng)
    feats = TaxiFeatures().transform(df)
    y = np.log1p(
        120 + 150 * feats["haversine_km"].to_numpy() + 30 * np.isin(feats["hour"], [8, 17])
    ) + rng.normal(0, 0.1, len(df))
    return df, y


@pytest.mark.parametrize(
    "model",
    [
        lambda: xgb.XGBRegressor(n_estimators=40, max_depth=5, learning_rate=0.2),
        lambda: lgb.LGBMRegressor(n_estimators=40, num_leaves=15, verbose=-1),
    ],
    ids=["xgboost", "lightgbm"],
)
def test_nyc_taxi_trip_duration(model: Any, taxi: Any, ood_parity: Any) -> None:
    df, y = taxi
    pipe = Pipeline([("features", TaxiFeatures()), ("model", model())]).fit(df, y)
    _report(f"NYC Taxi ({type(pipe[-1]).__name__})", ood_parity(pipe, _taxi_probe()))


# --------------------------------------------------------------------------- Ames Housing

QUALITY = ["Po", "Fa", "TA", "Gd", "Ex"]
AMES_NUMERIC = ["log_lot", "log_living", "total_sf", "age", "living_ratio", "OverallQual"]


class AmesFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            log_lot=pl.col("LotArea").log1p(),
            log_living=pl.col("GrLivArea").log1p(),
            total_sf=pl.sum_horizontal("GrLivArea", "TotalBsmtSF", "GarageArea"),
            age=pl.col("YrSold") - pl.col("YearBuilt"),
            living_ratio=pl.col("GrLivArea") / pl.col("LotArea"),
            KitchenQual=pl.col("KitchenQual").fill_null("TA"),
        )


def _ames(n: int, rng: np.random.Generator) -> pl.DataFrame:
    df = pl.DataFrame(
        {
            "LotArea": rng.lognormal(9.1, 0.4, n).round(),
            "GrLivArea": rng.lognormal(7.3, 0.3, n).round(),
            "TotalBsmtSF": rng.lognormal(6.9, 0.4, n).round(),
            "GarageArea": rng.normal(470, 200, n).clip(0).round(),
            "YearBuilt": rng.integers(1880, 2010, n),
            "YrSold": rng.integers(2006, 2011, n),
            "OverallQual": rng.integers(1, 11, n),
            "KitchenQual": rng.choice(QUALITY, n, p=[0.02, 0.05, 0.5, 0.35, 0.08]).tolist(),
            "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown", "Edwards"], n).tolist(),
        }
    )
    return df.with_columns(
        TotalBsmtSF=pl.when(pl.int_range(n) % 13 == 0).then(None).otherwise("TotalBsmtSF"),
        KitchenQual=pl.when(pl.int_range(n) % 29 == 0).then(None).otherwise("KitchenQual"),
    )


def _ames_probe() -> pl.DataFrame:
    df = _ames(40, np.random.default_rng(8))
    extra = pl.DataFrame(
        {
            "LotArea": [1.0, 2e6, None, 9000.0, 1e-3],
            "GrLivArea": [None, 9e5, 1500.0, 1500.0, 800.0],
            "TotalBsmtSF": [None, None, 0.0, 1e7, 600.0],
            "GarageArea": [None, 0.0, 400.0, None, 300.0],
            "YearBuilt": [1700, 2030, 1999, 1950, 2000],
            "YrSold": [2006, 2010, 2025, 1990, 2008],
            "OverallQual": [0, 15, 5, 5, 10],
            "KitchenQual": [None, "Ex", "Unseen", "", "Gd"],
            "Neighborhood": ["Blueste", None, "NAmes", "OldTown", "Edwards"],
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


def _ames_pre() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "quality",
                OrdinalEncoder(
                    categories=[QUALITY], handle_unknown="use_encoded_value", unknown_value=-1
                ),
                ["KitchenQual"],
            ),
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                AMES_NUMERIC,
            ),
            ("hood", OneHotEncoder(handle_unknown="ignore"), ["Neighborhood"]),
        ]
    )


@pytest.mark.parametrize(
    "model",
    [lambda: Ridge(alpha=1.0), lambda: xgb.XGBRegressor(n_estimators=40, max_depth=4)],
    ids=["ridge", "xgboost"],
)
def test_ames_housing(model: Any, ood_parity: Any) -> None:
    rng = np.random.default_rng(1)
    df = _ames(1200, rng)
    f = AmesFeatures().transform(df)
    y = (
        11.0
        + 0.08 * f["OverallQual"].to_numpy()
        + 0.4 * f["log_living"].to_numpy()
        - 0.003 * f["age"].to_numpy()
        + rng.normal(0, 0.1, len(df))
    )
    pipe = Pipeline([("features", AmesFeatures()), ("pre", _ames_pre()), ("model", model())])
    pipe.fit(df, y)
    _report(f"Ames Housing ({type(pipe[-1]).__name__})", ood_parity(pipe, _ames_probe()))


# --------------------------------------------------------------------------- Telco Churn

TELCO_CATS = ["Contract", "PaymentMethod", "InternetService"]


class TelcoFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        total = pl.col("TotalCharges").cast(pl.Float64, strict=False)  # " " -> null
        return df.with_columns(
            TotalCharges=total,
            tenure_ratio=pl.when(pl.col("tenure") > 0)
            .then(total / pl.col("tenure"))
            .otherwise(None),
            charge_gap=pl.col("MonthlyCharges") - total / (pl.col("tenure") + 1),
        )


def _telco(n: int, rng: np.random.Generator) -> pl.DataFrame:
    tenure = rng.integers(0, 73, n)
    monthly = rng.uniform(18, 120, n).round(2)
    total = [
        " " if t == 0 else f"{m * t * rng.uniform(0.9, 1.1):.2f}"
        for t, m in zip(tenure, monthly, strict=True)
    ]
    return pl.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n).tolist(),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
            ).tolist(),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n).tolist(),
        }
    )


def _telco_probe() -> pl.DataFrame:
    df = _telco(40, np.random.default_rng(9))
    extra = pl.DataFrame(
        {
            "tenure": [0, 100, 5, 12, 1, 3],
            "MonthlyCharges": [None, 500.0, 20.0, 70.0, 0.0, 65.5],
            "TotalCharges": ["", "1e300", "abc", "  42.5  ", "-0", "0x1p3"],
            "SeniorCitizen": [1, 0, 1, 0, 0, 1],
            "Contract": ["Three year", None, "One year", "Two year", "", "Month-to-month"],
            "PaymentMethod": [None, "Bitcoin", "Mailed check", "Credit card", "Bank transfer", ""],
            "InternetService": ["Satellite", "DSL", None, "No", "Fiber optic", "DSL"],
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


def test_telco_customer_churn(ood_parity: Any) -> None:
    rng = np.random.default_rng(2)
    df = _telco(1500, rng)
    f = TelcoFeatures().transform(df)
    logit = (
        -1.0
        + 1.5 * (f["Contract"] == "Month-to-month").to_numpy()
        - 0.04 * f["tenure"].to_numpy()
        + 0.01 * f["MonthlyCharges"].to_numpy()
    )
    y = (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)
    numeric = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "tenure_ratio",
        "charge_gap",
        "SeniorCitizen",
    ]
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), TELCO_CATS),
        ]
    )
    model = xgb.XGBClassifier(n_estimators=40, max_depth=4)
    pipe = Pipeline([("features", TelcoFeatures()), ("pre", pre), ("model", model)]).fit(df, y)
    _report("Telco Customer Churn (XGBClassifier)", ood_parity(pipe, _telco_probe()))


# --------------------------------------------------------------------------- Spaceship Titanic

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


class SpaceshipFeatures(PolarsStep):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        cabin = pl.col("Cabin").str.split("/")
        missing = (pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_missing") for c in SPEND)
        return df.with_columns(
            *missing,
            deck=cabin.list.get(0, null_on_oob=True),
            cabin_num=cabin.list.get(1, null_on_oob=True).cast(pl.Int64, strict=False),
            side=cabin.list.get(2, null_on_oob=True),
            total_spend=pl.sum_horizontal(SPEND),
            no_spend=pl.all_horizontal(pl.col(c).fill_null(0) == 0 for c in SPEND).cast(pl.Int8),
            cryo=pl.col("CryoSleep").cast(pl.Float64),
        )


def _spaceship(n: int, rng: np.random.Generator) -> pl.DataFrame:
    decks = rng.choice(list("ABCDEFGT"), n, p=[0.03, 0.09, 0.09, 0.06, 0.1, 0.33, 0.29, 0.01])
    cabins = [f"{d}/{rng.integers(0, 1900)}/{rng.choice(['P', 'S'])}" for d in decks]
    data: dict[str, Any] = {
        "Cabin": cabins,
        "HomePlanet": rng.choice(["Earth", "Europa", "Mars"], n).tolist(),
        "CryoSleep": (rng.random(n) < 0.35).tolist(),
        "Age": rng.normal(29, 14, n).clip(0, 79).round(),
    }
    for c in SPEND:
        data[c] = np.where(rng.random(n) < 0.6, 0.0, rng.lognormal(5, 1.5, n).round())
    df = pl.DataFrame(data)
    i = pl.int_range(n)
    return df.with_columns(
        Cabin=pl.when(i % 41 == 0).then(None).otherwise("Cabin"),
        CryoSleep=pl.when(i % 37 == 0).then(None).otherwise("CryoSleep"),
        **{c: pl.when(i % (19 + k) == 3).then(None).otherwise(c) for k, c in enumerate(SPEND)},
    )


def _spaceship_probe() -> pl.DataFrame:
    df = _spaceship(40, np.random.default_rng(10))
    extra = pl.DataFrame(
        {
            "Cabin": ["Z/9999/X", "B/0", "", None, "F/abc/S", "A//P", "C/12/P/extra"],
            "HomePlanet": ["Pluto", None, "Earth", "Mars", "", "Europa", "Earth"],
            "CryoSleep": [None, True, False, None, True, False, True],
            "Age": [None, 120.0, 0.0, 30.0, -1.0, 45.0, 22.0],
            **{c: [None, 1e6, 0.0, None, 5.0, 0.0, 1.0] for c in SPEND},
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


def test_spaceship_titanic(ood_parity: Any) -> None:
    rng = np.random.default_rng(3)
    df = _spaceship(1500, rng)
    f = SpaceshipFeatures().transform(df)
    logit = 1.2 * f["cryo"].fill_null(0).to_numpy() - 0.0004 * f["total_spend"].to_numpy() + 0.3
    y = (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)
    numeric = [
        "Age",
        "cabin_num",
        "total_spend",
        "no_spend",
        "cryo",
        *SPEND,
        *(f"{c}_missing" for c in SPEND),
    ]
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["deck", "side", "HomePlanet"]),
        ]
    )
    model = lgb.LGBMClassifier(n_estimators=40, num_leaves=15, verbose=-1)
    pipe = Pipeline([("features", SpaceshipFeatures()), ("pre", pre), ("model", model)])
    pipe.fit(df, y)
    _report("Spaceship Titanic (LGBMClassifier)", ood_parity(pipe, _spaceship_probe()))
