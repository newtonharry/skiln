"""OOD Pool 1: scikit-learn gallery-style pipelines on deterministic synthetic data.

Each dataset mimics a classic scikit-learn example (Titanic, Bike Sharing, California
Housing) without network access. Probe rows deliberately leave the training
distribution: unseen and infrequent categories, NaN in every column type, values far
beyond the training range, and periodic features outside their period.

Bike Sharing applies ``np.sin``/``np.cos`` to a continuous angle. On a handful of discrete
angles (e.g. ``2*pi*weekday/7``) NumPy's SIMD ``cos`` returns symmetric pairs one ulp
apart, a histogram GBM may split between them, and no ONNX Runtime kernel reproduces
NumPy's last bit; skiln then refuses the export with SKL007 (pinned in
``tests/unit/test_sklearn_estimators.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    SplineTransformer,
    StandardScaler,
)

from tests.ood.harness import Builder, OodCase, print_result, run_case

pytestmark = pytest.mark.ood


# --------------------------------------------------------------------------- Titanic


def _titanic(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "pclass": rng.choice([1, 2, 3], n, p=[0.25, 0.2, 0.55]),
            "sex": rng.choice(["male", "female"], n, p=[0.64, 0.36]),
            "age": rng.normal(30, 14, n).clip(0.4, 80).round(1),
            "sibsp": rng.choice([0, 1, 2, 3, 4], n, p=[0.68, 0.23, 0.05, 0.02, 0.02]),
            "fare": rng.lognormal(2.9, 1.0, n).round(2),
            "embarked": rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09]),
            "deck": rng.choice(
                list("CBDEAFGT"), n, p=[0.3, 0.25, 0.15, 0.13, 0.08, 0.05, 0.03, 0.01]
            ),
        }
    ).astype({"sex": object, "embarked": object, "deck": object})
    df.loc[rng.random(n) < 0.2, "age"] = np.nan
    df.loc[rng.random(n) < 0.02, "embarked"] = np.nan
    df.loc[rng.random(n) < 0.3, "deck"] = np.nan
    return df


def titanic() -> OodCase:
    rng = np.random.default_rng(1912)
    X = _titanic(900, rng)
    logit = (
        1.2 * (X["sex"] == "female")
        - 0.8 * (X["pclass"] - 2)
        - 0.03 * (X["age"].fillna(30) - 30)
        + 0.004 * X["fare"]
    )
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logit))).astype(int)
    numeric = ["age", "fare", "sibsp", "pclass"]
    categorical = ["sex", "embarked", "deck"]
    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                            numeric,
                        ),
                        (
                            "cat",
                            make_pipeline(
                                SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(
                                    handle_unknown="infrequent_if_exist",
                                    min_frequency=20,
                                    sparse_output=False,
                                ),
                            ),
                            categorical,
                        ),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=500)),
        ]
    ).fit(X, y)
    ohe = pipe.named_steps["prep"].named_transformers_["cat"][-1]
    assert any(c is not None for c in ohe.infrequent_categories_)  # the probe below hits them

    probe = pd.concat(
        [
            _titanic(300, np.random.default_rng(7)),
            pd.DataFrame(
                {
                    "pclass": [1, 3, 2, 3, 1],
                    "sex": ["female", "male", "unknown", np.nan, "male"],
                    "age": [np.nan, 150.0, -1.0, 0.0, 35.0],
                    "sibsp": [0, 8, 0, 1, 0],
                    "fare": [0.0, 1e4, np.nan, 7.25, 512.33],
                    "embarked": [np.nan, "Z", "S", "C", "Q"],
                    "deck": ["T", "G", "Z", np.nan, "A"],  # T, G infrequent; Z unseen
                }
            ).astype({"sex": object, "embarked": object, "deck": object}),
        ],
        ignore_index=True,
    )
    return OodCase(1, "Titanic mixed-type -> LogisticRegression", pipe, probe)


# --------------------------------------------------------------------------- Bike Sharing


def _bikes(n: int, rng: np.random.Generator) -> pd.DataFrame:
    hour = rng.integers(0, 24, n).astype(float)
    df = pd.DataFrame(
        {
            "hour": hour,
            "wind_dir": rng.uniform(0, 2 * np.pi, n),  # radians, continuous
            "weather": rng.choice(
                ["clear", "misty", "rain", "heavy_rain"], n, p=[0.66, 0.26, 0.075, 0.005]
            ),
            "temp": rng.normal(20, 8, n).round(1),
            "humidity": rng.uniform(0.2, 1.0, n).round(2),
            "windspeed": rng.gamma(2.0, 6.0, n).round(1),
        }
    ).astype({"weather": object})
    df.loc[rng.random(n) < 0.05, "temp"] = np.nan
    df.loc[rng.random(n) < 0.05, "windspeed"] = np.nan
    return df


def bike_sharing() -> OodCase:
    rng = np.random.default_rng(2011)
    X = _bikes(1500, rng)
    rush = np.exp(-((X["hour"] - 8) ** 2) / 4) + np.exp(-((X["hour"] - 17.5) ** 2) / 6)
    y = (
        50
        + 300 * rush
        + 4 * X["temp"].fillna(20)
        - 80 * (X["weather"] == "rain")
        + rng.normal(0, 10, len(X))
    )
    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "hour_spline",
                            SplineTransformer(n_knots=7, degree=3, extrapolation="periodic"),
                            ["hour"],
                        ),
                        ("wind_sin", FunctionTransformer(np.sin), ["wind_dir"]),
                        ("wind_cos", FunctionTransformer(np.cos), ["wind_dir"]),
                        (
                            "weather",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ["weather"],
                        ),
                        ("scale", StandardScaler(), ["temp", "humidity", "windspeed"]),
                    ]
                ),
            ),
            ("model", HistGradientBoostingRegressor(max_iter=80, random_state=0)),
        ]
    ).fit(X, y)

    probe = pd.concat(
        [
            _bikes(400, np.random.default_rng(3)),
            pd.DataFrame(
                {
                    "hour": [24.0, 25.5, -3.0, 47.0, 23.999, 0.0, 12.0, -0.5],  # beyond the period
                    "wind_dir": [0.0, 7.0, -1.0, 100.0, 3.0, np.nan, 1.0, 0.5],
                    "weather": [
                        "snow",
                        "clear",
                        "heavy_rain",
                        "misty",
                        "clear",
                        "",
                        "rain",
                        "clear",
                    ],
                    "temp": [np.nan, 60.0, -40.0, 20.0, np.nan, 25.0, 15.0, 1e6],
                    "humidity": [0.5, 0.0, 1.5, np.nan, 0.5, 0.5, 0.5, 0.5],
                    "windspeed": [np.nan, 200.0, 0.0, 5.0, 3.0, np.nan, 2.0, 1.0],
                }
            ).astype({"weather": object}),
        ],
        ignore_index=True,
    )
    label = "Bike Sharing cyclical -> HistGradientBoostingRegressor"
    return OodCase(1, label, pipe, probe)


# --------------------------------------------------------------------------- California


def _housing(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "MedInc": rng.lognormal(1.3, 0.45, n),
            "HouseAge": rng.integers(1, 53, n).astype(float),
            "AveRooms": rng.lognormal(1.6, 0.25, n),
            "AveBedrms": rng.lognormal(0.05, 0.12, n),
            "Population": rng.lognormal(7.0, 0.75, n),
            "AveOccup": rng.lognormal(1.05, 0.3, n),
            "Latitude": rng.uniform(32.5, 42.0, n),
            "Longitude": rng.uniform(-124.3, -114.3, n),
        }
    )
    for col in ("MedInc", "AveRooms", "Population"):
        df.loc[rng.random(n) < 0.04, col] = np.nan
    return df


def california_housing() -> OodCase:
    rng = np.random.default_rng(1990)
    X = _housing(1200, rng)
    price = 0.4 * X["MedInc"].fillna(3.5) + 0.01 * X["HouseAge"] - 0.05 * (X["Latitude"] - 35)
    y = np.exp(price + rng.normal(0, 0.15, len(X)))
    skewed = ["AveRooms", "AveBedrms", "Population", "AveOccup"]
    rest = ["MedInc", "HouseAge", "Latitude", "Longitude"]
    pipe = TransformedTargetRegressor(
        regressor=Pipeline(
            [
                (
                    "prep",
                    ColumnTransformer(
                        [
                            (
                                "skewed",
                                make_pipeline(SimpleImputer(strategy="median"), PowerTransformer()),
                                skewed,
                            ),
                            (
                                "rest",
                                make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()),
                                rest,
                            ),
                        ]
                    ),
                ),
                ("rf", RandomForestRegressor(n_estimators=40, max_depth=10, random_state=0)),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    ).fit(X, y)

    probe = pd.concat(
        [
            _housing(300, np.random.default_rng(11)),
            pd.DataFrame(
                {
                    "MedInc": [np.nan, 50.0, 0.0, 1e-9],
                    "HouseAge": [0.0, 200.0, np.nan, 52.0],
                    "AveRooms": [1e4, np.nan, 0.0, 2.5],
                    "AveBedrms": [0.0, 30.0, 1.0, np.nan],
                    "Population": [1.0, 1e7, np.nan, 3.0],
                    "AveOccup": [1e3, 0.5, 2.0, 2.0],
                    "Latitude": [90.0, -10.0, 37.0, np.nan],
                    "Longitude": [0.0, -180.0, np.nan, -120.0],
                }
            ),
        ],
        ignore_index=True,
    )
    label = "California Housing TransformedTargetRegressor(RF)"
    return OodCase(1, label, pipe, probe)


CASES: dict[str, Builder] = {
    "titanic": titanic,
    "bike_sharing": bike_sharing,
    "california_housing": california_housing,
}


@pytest.mark.parametrize("name", list(CASES))
def test_case(name: str) -> None:
    print_result(run_case(CASES[name]()))
