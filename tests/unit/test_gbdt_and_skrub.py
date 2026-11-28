"""Direct XGBoost / LightGBM extraction and skrub container descent."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import skiln
from skiln.ir.diagnostics import DiagnosticCode


def exports(est: Any, sample: Any, *, exact: bool = False, xgboost: bool = False) -> Any:
    """Export (adversarial parity) and compare again independently.

    XGBoost accumulates float32 leaf values, so its outputs agree to ~1e-7 relative.
    """
    model = skiln.export(est, sample)
    assert model.parity_report is not None and model.parity_report["fuzz_white_box_error"] is None
    tol = {"rtol": 1e-5, "atol": 1e-6} if xgboost else {"rtol": 1e-12, "atol": 1e-12}
    if model.manifest.task == "transform":
        expected = est.transform(sample)
        expected = expected.to_numpy() if hasattr(expected, "to_numpy") else expected
        if exact:
            np.testing.assert_array_equal(model.transform(sample), expected)
        np.testing.assert_allclose(model.transform(sample), expected, **tol)
    elif model.manifest.task == "classification":
        assert (model.predict(sample) == est.predict(sample)).all()
        np.testing.assert_allclose(model.predict_proba(sample), est.predict_proba(sample), **tol)
    else:
        np.testing.assert_allclose(model.predict(sample), est.predict(sample), **tol)
    return model


RNG = np.random.default_rng(0)
X = RNG.normal(size=(600, 4)) * [1.0, 3.0, 0.5, 10.0]
X[::7, 0] = np.nan  # NaN routing (default_left / missing_type)
X[::5, 2] = 0.0  # LightGBM zero handling
SIGNAL = 2 * np.nan_to_num(X[:, 0]) + np.sin(X[:, 1]) - 0.3 * X[:, 2] + 0.05 * X[:, 3]
Y_BIN = (SIGNAL > 0).astype(int)
Y_MULTI = np.digitize(SIGNAL, [-1.0, 1.0])
Y_POS = np.exp(SIGNAL / 4)

XGB_CASES: dict[str, tuple[Callable[[], Any], np.ndarray]] = {
    "reg:squarederror": (lambda: xgb.XGBRegressor(n_estimators=25, max_depth=4), SIGNAL),
    "reg:absoluteerror": (
        lambda: xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=25),
        SIGNAL,
    ),
    "reg:pseudohubererror": (
        lambda: xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=25),
        SIGNAL,
    ),
    "reg:logistic": (
        lambda: xgb.XGBRegressor(objective="reg:logistic", n_estimators=25),
        Y_BIN.astype(float),
    ),
    "reg:gamma": (lambda: xgb.XGBRegressor(objective="reg:gamma", n_estimators=25), Y_POS),
    "reg:tweedie": (lambda: xgb.XGBRegressor(objective="reg:tweedie", n_estimators=25), Y_POS),
    "count:poisson": (
        lambda: xgb.XGBRegressor(objective="count:poisson", n_estimators=25),
        np.round(Y_POS * 3),
    ),
    "reg:quantileerror": (
        lambda: xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=[0.1, 0.5, 0.9], n_estimators=25
        ),
        SIGNAL,
    ),
    "binary:logistic": (lambda: xgb.XGBClassifier(n_estimators=25, max_depth=4), Y_BIN),
    "multi:softprob": (
        lambda: xgb.XGBClassifier(objective="multi:softprob", n_estimators=25),
        Y_MULTI,
    ),
    "multi:softmax": (
        lambda: xgb.XGBClassifier(objective="multi:softmax", n_estimators=25),
        Y_MULTI,
    ),
    "random_forest_mode": (
        lambda: xgb.XGBRegressor(
            n_estimators=5, num_parallel_tree=4, subsample=0.8, colsample_bynode=0.8
        ),
        SIGNAL,
    ),
}


@pytest.mark.parametrize("case", list(XGB_CASES))
def test_xgboost_objectives_and_links(case: str) -> None:
    make, y = XGB_CASES[case]
    est = make().fit(X, y)
    model = exports(est, X[:200], xgboost=True)
    rows = np.vstack([X[200:], np.full((1, 4), np.nan)])
    if hasattr(est, "classes_"):
        assert (model.predict(rows) == est.predict(rows)).all()
        np.testing.assert_allclose(
            model.predict_proba(rows), est.predict_proba(rows), rtol=1e-5, atol=1e-6
        )
    else:
        np.testing.assert_allclose(model.predict(rows), est.predict(rows), rtol=1e-5, atol=1e-6)


def test_xgboost_routes_nan_by_default_left_and_compares_float32_strictly() -> None:
    est = xgb.XGBRegressor(n_estimators=10, max_depth=3).fit(X, SIGNAL)
    model = skiln.export(est, X[:100])
    from skiln.verify.fuzz import threshold_values, tree_splits

    rows = []
    for _, feature, t in tree_splits(est)[:30]:
        for v in threshold_values(t, float32_input=True):
            row = X[3].copy()
            row[feature] = v
            rows.append(row)
    rows.append(np.full(4, np.nan))
    probe = np.array(rows)
    np.testing.assert_allclose(model.predict(probe), est.predict(probe), rtol=1e-6, atol=1e-6)


def test_xgboost_early_stopping_uses_best_iteration() -> None:
    est = xgb.XGBRegressor(n_estimators=200, early_stopping_rounds=3, learning_rate=0.5)
    est.fit(X[:400], SIGNAL[:400], eval_set=[(X[400:], SIGNAL[400:])], verbose=False)
    assert est.best_iteration < 199
    exports(est, X[:200], xgboost=True)


def test_xgboost_accepts_a_numpy_nan_missing_marker() -> None:
    est = xgb.XGBRegressor(n_estimators=10, missing=np.float32(np.nan)).fit(X, SIGNAL)
    exports(est, X[:200], xgboost=True)


@pytest.mark.parametrize(
    ("make", "y"),
    [
        (lambda: xgb.XGBRegressor(n_estimators=5), -5.0 - np.abs(SIGNAL)),  # log(base) invalid
        (lambda: xgb.XGBClassifier(n_estimators=5), Y_BIN),
        (lambda: xgb.XGBRegressor(objective="reg:gamma", n_estimators=5), Y_POS),
    ],
    ids=["identity", "logit", "log"],
)
def test_xgboost_base_margin_is_computed_for_its_link_only(
    make: Callable[[], Any], y: np.ndarray
) -> None:
    est = make().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        exports(est, X[:200], xgboost=True)


def test_xgboost_rejections() -> None:
    cat = pd.DataFrame(
        {"c": pd.Categorical(RNG.choice(list("abc"), 300)), "x": RNG.normal(size=300)}
    )
    est = xgb.XGBRegressor(n_estimators=5, enable_categorical=True, tree_method="hist")
    est.fit(cat, RNG.normal(size=300))
    (error,) = skiln.check(est, cat).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR and "categorical" in error.message
    for booster in ("dart", "gblinear"):  # the JSON model stores dart as plain gbtree
        est = xgb.XGBRegressor(booster=booster, n_estimators=5, rate_drop=0.5).fit(X, SIGNAL)
        assert booster in skiln.check(est, X[:50]).errors[0].message
    for dropout in ({"rate_drop": 0.3}, {"skip_drop": 0.5}, {"one_drop": 1}):
        est = xgb.XGBRegressor(n_estimators=15, booster="gbtree", **dropout).fit(X, SIGNAL)
        (error,) = skiln.check(est, X[:50]).errors
        assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
        assert "dropout" in error.message and next(iter(dropout)) in error.message
    zero_missing = xgb.XGBRegressor(missing=0.0, n_estimators=5).fit(X, SIGNAL)
    assert "missing=0.0" in skiln.check(zero_missing, X[:50]).errors[0].message
    hinge = xgb.XGBClassifier(objective="binary:hinge", n_estimators=5).fit(X, Y_BIN)
    assert "binary:hinge" in skiln.check(hinge, X[:50]).errors[0].message


LGBM_CASES: dict[str, tuple[Callable[[], Any], np.ndarray]] = {
    "regression": (lambda: lgb.LGBMRegressor(n_estimators=25, verbose=-1), SIGNAL),
    "regression_l1": (
        lambda: lgb.LGBMRegressor(objective="regression_l1", n_estimators=25, verbose=-1),
        SIGNAL,
    ),
    "huber": (lambda: lgb.LGBMRegressor(objective="huber", n_estimators=25, verbose=-1), SIGNAL),
    "fair": (lambda: lgb.LGBMRegressor(objective="fair", n_estimators=25, verbose=-1), SIGNAL),
    "quantile": (
        lambda: lgb.LGBMRegressor(objective="quantile", alpha=0.8, n_estimators=25, verbose=-1),
        SIGNAL,
    ),
    "poisson": (
        lambda: lgb.LGBMRegressor(objective="poisson", n_estimators=25, verbose=-1),
        np.round(Y_POS * 3),
    ),
    "gamma": (lambda: lgb.LGBMRegressor(objective="gamma", n_estimators=25, verbose=-1), Y_POS),
    "tweedie": (lambda: lgb.LGBMRegressor(objective="tweedie", n_estimators=25, verbose=-1), Y_POS),
    "binary": (
        lambda: lgb.LGBMClassifier(n_estimators=25, verbose=-1),
        np.where(Y_BIN == 1, "yes", "no"),
    ),
    "binary_sigmoid_2": (
        lambda: lgb.LGBMClassifier(n_estimators=25, sigmoid=2.0, verbose=-1),
        Y_BIN,
    ),
    "multiclass": (lambda: lgb.LGBMClassifier(n_estimators=25, verbose=-1), Y_MULTI),
    "zero_as_missing": (
        lambda: lgb.LGBMRegressor(n_estimators=25, zero_as_missing=True, verbose=-1),
        SIGNAL,
    ),
    "use_missing_false": (
        lambda: lgb.LGBMRegressor(n_estimators=25, use_missing=False, verbose=-1),
        SIGNAL,
    ),
    "random_forest": (
        lambda: lgb.LGBMRegressor(
            boosting_type="rf", n_estimators=10, bagging_freq=1, bagging_fraction=0.8, verbose=-1
        ),
        SIGNAL,
    ),
}


@pytest.mark.parametrize("case", list(LGBM_CASES))
def test_lightgbm_objectives_missing_types_and_links(case: str) -> None:
    make, y = LGBM_CASES[case]
    est = make().fit(X, y)
    model = exports(est, X[:200])
    probe = np.vstack(
        [
            X[200:],
            [
                [np.nan, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1e-36, 0.0],
                [0.0, 0.0, -1e-36, 0.0],
                [0.0, 0.0, 2e-35, 0.0],
            ],
        ]
    )
    if hasattr(est, "classes_"):
        assert (model.predict(probe) == est.predict(probe)).all()
        np.testing.assert_allclose(
            model.predict_proba(probe), est.predict_proba(probe), rtol=1e-12, atol=1e-15
        )
    else:
        np.testing.assert_allclose(model.predict(probe), est.predict(probe), rtol=1e-12, atol=1e-12)


LGBM_ZERO = float(np.float32(1e-35))  # LightGBM's kZeroThreshold
ZERO_EDGES = [
    -LGBM_ZERO,
    0.0,
    -0.0,
    LGBM_ZERO,
    float(np.nextafter(-LGBM_ZERO, -np.inf)),
    float(np.nextafter(LGBM_ZERO, np.inf)),
    -1e-36,
    1e-36,
    np.nan,
]


@pytest.mark.parametrize("objective", ["regression", "mape", "poisson", "gamma", "tweedie"])
def test_lightgbm_snaps_near_zero_inputs_like_its_cpp_predictor(objective: str) -> None:
    """LightGBM reads ``|x| <= 1e-35`` as 0.0 before ``x <= t``; zero splits sit at -1e-35."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2000, 2))
    x[::5, 0] = 0.0
    y = np.exp(0.5 * x[:, 0] + (x[:, 0] > 0)) + rng.gamma(1.0, 0.1, 2000)
    est = lgb.LGBMRegressor(objective=objective, n_estimators=20, verbose=-1).fit(x, y)
    model = exports(est, x[:100])  # the white-box fuzzer probes x = -1e-35 itself
    probe = np.zeros((len(ZERO_EDGES), 2))
    probe[:, 0] = ZERO_EDGES
    for dtype in (np.float64, np.float32):
        np.testing.assert_allclose(
            model.predict(probe.astype(dtype)), est.predict(probe.astype(dtype)), rtol=1e-12
        )


def test_lightgbm_nan_only_split_keeps_its_infinite_threshold() -> None:
    """``dump_model()`` writes ``threshold=inf`` as 1e+300; +inf must stay on the value side."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 3))
    nan = rng.random(600) < 0.3
    x[nan, 0] = np.nan
    y = nan.astype(int) + (x[:, 1] > 0)
    est = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=10, min_child_samples=5, verbose=-1
    ).fit(x, y)
    assert "inf" in est.booster_.model_to_string()
    model = exports(est, x[:50])
    probe = np.zeros((7, 3))
    probe[:, 0] = [np.inf, -np.inf, 1e305, 1e300, -1e305, np.nan, 0.0]
    np.testing.assert_allclose(
        model.predict_proba(probe), est.predict_proba(probe), rtol=1e-12, atol=1e-15
    )


def test_lightgbm_rejections() -> None:
    cat = pd.DataFrame(
        {"c": pd.Categorical(RNG.choice(list("abc"), 300)), "x": RNG.normal(size=300)}
    )
    est = lgb.LGBMRegressor(n_estimators=5, verbose=-1, min_child_samples=5)
    est.fit(cat, (cat["c"] == "a") * 3.0 + RNG.normal(size=300) * 0.1)
    (error,) = skiln.check(est, cat).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR and "categorical" in error.message
    linear = lgb.LGBMRegressor(n_estimators=5, linear_tree=True, verbose=-1).fit(
        np.nan_to_num(X), SIGNAL
    )
    assert "linear trees" in skiln.check(linear, np.nan_to_num(X)[:50]).errors[0].message
    ova = lgb.LGBMClassifier(objective="multiclassova", n_estimators=5, verbose=-1).fit(X, Y_MULTI)
    assert "multiclassova" in skiln.check(ova, X[:50]).errors[0].message


def test_lightgbm_early_stopping_uses_best_iteration() -> None:
    est = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.5, verbose=-1)
    est.fit(
        X[:400],
        SIGNAL[:400],
        eval_X=(X[400:],),
        eval_y=(SIGNAL[400:],),
        callbacks=[lgb.early_stopping(3, verbose=False)],
    )
    assert 0 < est.best_iteration_ < 300
    exports(est, X[:200])


def test_white_box_probes_reach_gbdt_thresholds() -> None:
    for est in (
        xgb.XGBRegressor(n_estimators=5).fit(X, SIGNAL),
        lgb.LGBMRegressor(n_estimators=5, verbose=-1, zero_as_missing=True).fit(X, SIGNAL),
    ):
        report = skiln.export(est, X[:100]).parity_report
        assert report is not None and report["fuzz_white_box_error"] is None
        assert report["fuzz_probe_kinds"].get("threshold", 0) > 10


# ============================================================================ skrub


def _employees(n: int = 300) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "salary_band": rng.choice(["low", "mid", "high", " ", "N/A"], n).astype(object),
            "dept": rng.choice(["ops", "eng", "hr"], n).astype(object),
            "hired": pd.date_range("1965-01-01", periods=n, freq="53h"),
            "hours": rng.normal(38, 5, n),
            "level": rng.integers(1, 6, n),
            "constant": 1.0,
        }
    )
    df.loc[::19, "hired"] = pd.NaT
    df.loc[::23, "dept"] = None
    y = df["hours"].to_numpy() + 3 * df["level"].to_numpy() + rng.normal(0, 1, n)
    return df, y


def test_table_vectorizer_numeric_categorical_datetime_pandas() -> None:
    df, y = _employees()
    pipe = make_pipeline(skrub.TableVectorizer(), HistGradientBoostingRegressor(max_iter=20)).fit(
        df, y
    )
    exports(pipe, df)
    exports(pipe[:-1], df, exact=True)  # float32 outputs reproduced bit for bit


def test_table_vectorizer_on_polars_input() -> None:
    df, y = _employees()
    pdf = pl.DataFrame(
        [
            pl.Series("salary_band", df["salary_band"].tolist(), dtype=pl.String),
            pl.Series(
                "dept", [v if isinstance(v, str) else None for v in df["dept"]], dtype=pl.String
            ),
            pl.Series(
                "hired",
                [None if pd.isna(v) else v.to_pydatetime() for v in df["hired"]],
                dtype=pl.Datetime("us"),
            ),
            pl.Series("hours", df["hours"].tolist()),
            pl.Series("level", df["level"].tolist()),
        ]
    )
    pipe = make_pipeline(skrub.TableVectorizer(), HistGradientBoostingRegressor(max_iter=20)).fit(
        pdf, y
    )
    exports(pipe, pdf)


@pytest.mark.parametrize(
    "encoder",
    [
        skrub.GapEncoder(n_components=3, random_state=0),
        skrub.MinHashEncoder(n_components=4),
        skrub.StringEncoder(n_components=3),
    ],
    ids=["GapEncoder", "MinHashEncoder", "StringEncoder"],
)
def test_table_vectorizer_text_encoders_are_rejected_by_column(encoder: Any) -> None:
    df, y = _employees()
    df["notes"] = [f"note {i % 61} about {'x' * (i % 5)}" for i in range(len(df))]
    tv = skrub.TableVectorizer(high_cardinality=encoder, cardinality_threshold=10)
    pipe = make_pipeline(tv, HistGradientBoostingRegressor(max_iter=5)).fit(df, y)
    (error,) = skiln.check(pipe, df).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "'notes'" in error.message and type(encoder).__name__ in error.message
    assert error.provenance is not None and "notes" in error.provenance.step_path
    assert "split-auto" in (error.fix_hint or "") and "cardinality" in (error.fix_hint or "")


@pytest.mark.parametrize(
    "est",
    [skrub.TableVectorizer(), skrub.ApplyToCols(StandardScaler()), skrub.DatetimeEncoder()],
    ids=lambda e: type(e).__name__,
)
def test_unfitted_skrub_steps_are_reported_not_raised(est: Any) -> None:
    df, _ = _employees()
    (error,) = skiln.check(est, df).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR and "not fitted" in error.message


def test_apply_to_cols_descends_into_its_transformer() -> None:
    df, y = _employees()
    pipe = make_pipeline(
        skrub.ApplyToCols(StandardScaler(), cols=["hours", "level"]),
        skrub.TableVectorizer(),
        HistGradientBoostingRegressor(max_iter=20),
    ).fit(df, y)
    exports(pipe, df)
