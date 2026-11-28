"""Ring 2 (``pytest -m ood_extended``): real OpenML tables and deeper tree ensembles.

Excluded from the default run (``addopts`` in ``pyproject.toml``) because it downloads
data and trains larger models.

1. Six public OpenML datasets with mixed numeric, categorical / string and missing values:
   credit-g, adult and Titanic (binary), car (multiclass), house_prices and diamonds
   (regression), through realistic ``ColumnTransformer`` / ``skrub.TableVectorizer``
   pipelines into ``HistGradientBoosting*``, XGBoost, LightGBM and random forests. Each
   is fitted on one split and probed on held-out rows. The tests skip when OpenML cannot be
   reached; the downloads are cached in ``~/scikit_learn_data``.
2. Deep ensembles on deterministic synthetic data (offline): 300-500 tree XGBoost and
   LightGBM models, a 200-tree depth-14 random forest, and deep ensembles behind
   ``onnx-boundary`` and ``split-auto``. Each must compile to one ``ai.onnx.ml:5``
   ``TreeEnsemble`` with float64 split values and survive a save / ``skiln.load`` round
   trip bit for bit.

Every case runs ``tests.ood.harness.run_case``: preprocessing and prediction parity
against the source pipeline plus skiln's own ``verify="adversarial"``.
"""

from __future__ import annotations

import http.client
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnx
import pandas as pd
import polars as pl
import pytest
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import skiln
from skiln import DiagnosticCode
from tests.ood.harness import Builder, CaseResult, OodCase, print_result, run_case

pytestmark = pytest.mark.ood_extended


def _openml(data_id: int) -> tuple[pd.DataFrame, pd.Series]:
    try:
        # liac-arff: the pandas parser breaks on integer-coded categories under pandas 3
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    except (OSError, http.client.HTTPException) as exc:  # URLError and timeouts are OSErrors
        pytest.skip(f"OpenML dataset {data_id} unreachable: {exc}")
    return bunch.data, bunch.target


def _split(X: pd.DataFrame, y: Any, n_train: int, n_probe: int, seed: int = 0) -> tuple[Any, ...]:
    """Disjoint train / probe rows (subsampled for the larger tables)."""
    X_train, X_probe, y_train, _ = train_test_split(
        X, y, train_size=n_train, test_size=n_probe, random_state=seed
    )
    return X_train.reset_index(drop=True), X_probe.reset_index(drop=True), y_train


def _categorical(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if X[c].dtype.kind not in "biuf"]


def _numeric(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if X[c].dtype.kind in "biuf"]


# --------------------------------------------------------------------------- 1. OpenML


def credit_g() -> OodCase:
    """credit-g: 13 pandas ``category`` columns + 7 numeric -> HistGradientBoosting."""
    X, y = _openml(31)
    X_train, X_probe, y_train = _split(X, y, 800, 200)
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), _categorical(X)),
            ("num", StandardScaler(), _numeric(X)),
        ]
    )
    model = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    pipe = Pipeline([("pre", pre), ("model", model)]).fit(X_train, y_train)
    return OodCase(
        5, "OpenML credit-g -> OneHotEncoder -> HistGradientBoostingClassifier", pipe, X_probe
    )


def adult(sparse_threshold: float = 0.0) -> OodCase:
    """adult: missing categories (workclass, occupation, native-country) -> XGBoost.

    Dense by default: XGBoost reads absent entries of a sparse matrix as missing (see
    ``test_xgboost_on_sparse_column_transformer_output_fails_closed``).
    """
    X, y = _openml(1590)
    X_train, X_probe, y_train = _split(X, y, 6000, 400)
    cats = _categorical(X)
    X_train, X_probe = (d.astype({c: object for c in cats}) for d in (X_train, X_probe))
    pre = ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
                ),
                cats,
            ),
            ("num", SimpleImputer(strategy="median"), _numeric(X)),
        ],
        sparse_threshold=sparse_threshold,
    )
    model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1)
    y_train = (y_train == ">50K").astype(int)
    pipe = Pipeline([("pre", pre), ("model", model)]).fit(X_train, y_train)
    label = "OpenML adult (missing categories) -> OneHotEncoder(infrequent) -> XGBClassifier"
    return OodCase(5, label, pipe, X_probe)


def titanic() -> OodCase:
    """Titanic: numeric NaNs, string ``embarked`` / ``sex`` -> RandomForest."""
    X, y = _openml(40945)
    X = X[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]]
    X = X.astype({"sex": object, "embarked": object})
    X_train, X_probe, y_train = _split(X, y.astype(int), 1000, 300)
    pre = ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                ["sex", "embarked"],
            ),
            (
                "num",
                SimpleImputer(strategy="median", add_indicator=True),
                ["pclass", "age", "sibsp", "parch", "fare"],
            ),
        ]
    )
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=0)
    pipe = Pipeline([("pre", pre), ("model", model)]).fit(X_train, y_train)
    return OodCase(
        5, "OpenML Titanic -> SimpleImputer + OneHotEncoder -> RandomForest", pipe, X_probe
    )


def car() -> OodCase:
    """car: six ordinal string features, four classes -> LightGBM multiclass."""
    X, y = _openml(40975)
    X = X.astype(object)
    X_train, X_probe, y_train = _split(X, y.astype(str), 1300, 400)
    pre = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    model = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, verbose=-1)
    pipe = Pipeline([("pre", pre), ("model", model)]).fit(X_train, y_train)
    return OodCase(5, "OpenML car (4 classes) -> OrdinalEncoder -> LGBMClassifier", pipe, X_probe)


HOUSE_NUMERIC = ["LotFrontage", "LotArea", "OverallQual", "OverallCond", "YearBuilt",
                 "MasVnrArea", "TotalBsmtSF", "GrLivArea", "GarageCars", "GarageYrBlt"]  # fmt: skip
HOUSE_CATEGORICAL = ["MSZoning", "Neighborhood", "BldgType", "KitchenQual", "GarageType",
                     "FireplaceQu", "PoolQC", "SaleCondition"]  # fmt: skip


def house_prices() -> OodCase:
    """house_prices: string columns that are mostly missing (PoolQC) -> LightGBM, log target."""
    X, y = _openml(42165)
    X = X[HOUSE_NUMERIC + HOUSE_CATEGORICAL].astype({c: object for c in HOUSE_CATEGORICAL})
    X_train, X_probe, y_train = _split(X, y.astype(float), 1100, 360)
    pre = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                HOUSE_NUMERIC,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="none"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                HOUSE_CATEGORICAL,
            ),
        ]
    )
    model = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, verbose=-1)
    pipe = TransformedTargetRegressor(
        regressor=Pipeline([("pre", pre), ("model", model)]), func=np.log1p, inverse_func=np.expm1
    ).fit(X_train, y_train)
    label = "OpenML house_prices -> imputers + OneHotEncoder -> LGBMRegressor (log target)"
    return OodCase(5, label, pipe, X_probe)


def diamonds() -> OodCase:
    """diamonds: ``category`` cut / color / clarity -> skrub TableVectorizer -> HGB."""
    X, y = _openml(42225)
    X_train, X_probe, y_train = _split(X, y.astype(float), 6000, 500)
    model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
    pipe = make_pipeline(skrub.TableVectorizer(), model).fit(X_train, y_train)
    label = "OpenML diamonds -> skrub TableVectorizer -> HistGradientBoostingRegressor"
    return OodCase(5, label, pipe, X_probe)


OPENML: dict[str, Builder] = {
    "credit_g": credit_g,
    "adult": adult,
    "titanic": titanic,
    "car": car,
    "house_prices": house_prices,
    "diamonds": diamonds,
}


@pytest.mark.parametrize("name", list(OPENML))
def test_openml(name: str) -> None:
    print_result(run_case(OPENML[name]()))


def test_xgboost_on_sparse_column_transformer_output_fails_closed() -> None:
    """A sparse ColumnTransformer output drops every 0.0, and XGBoost reads absent entries as
    missing; a dense graph cannot reproduce that. The compiler refuses it (SKL001, naming
    ``sparse_threshold=0``) before any verification, so ``verify="none"`` cannot ship it."""
    case = adult(sparse_threshold=0.3)
    assert case.pipe.named_steps["pre"].sparse_output_
    for verify in ("none", "adversarial"):
        report = skiln.check(case.pipe, case.probe, target="onnx-strict", verify=verify)
        assert [e.code for e in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
        assert "sparse_threshold=0" in (report.errors[0].fix_hint or "")
    with pytest.raises(skiln.PortabilityError, match="SKL001"):
        skiln.export(case.pipe, case.probe, verify="none")


# --------------------------------------------------------------------------- 2. deep ensembles


def _synthetic(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12)) * np.geomspace(0.01, 1000, 12)
    X[rng.random(X.shape) < 0.03] = np.nan
    z = np.nan_to_num(X / np.geomspace(0.01, 1000, 12))
    signal = np.sin(2 * z[:, 0]) + z[:, 1] * z[:, 2] + np.abs(z[:, 3]) - (z[:, 4] > 0.5)
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(12)])
    return frame, signal + rng.normal(0, 0.1, n)


def _probe(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Held-out rows plus rows far outside the training range."""
    probe, _ = _synthetic(300, seed)
    extremes = pd.DataFrame(
        [[1e9] * 12, [-1e9] * 12, [0.0] * 12, [np.nan] * 12, list(frame.max() * 10)],
        columns=frame.columns,
    )
    return pd.concat([probe, extremes], ignore_index=True)


def _deep(model: Any, classes: int = 0) -> OodCase:
    X, y = _synthetic(5000, 7)
    if classes:
        y = np.digitize(y, np.quantile(y, np.linspace(0, 1, classes + 1)[1:-1]))
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)]).fit(X, y)
    label = f"deep {type(model).__name__} ({_trees(model)} trees)"
    return OodCase(5, label, pipe, _probe(X, 8))


def _trees(model: Any) -> int:
    return int(getattr(model, "n_estimators", 0))


class PolarsCodes(BaseEstimator, TransformerMixin):
    """An unbounded string mutation (``str.slice``) onnx-strict cannot hold."""

    def fit(self, X: Any, y: Any = None) -> PolarsCodes:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            prefix=pl.col("sku").str.strip_chars().str.to_uppercase().str.slice(0, 3),
            sku_len=pl.col("sku").str.len_chars(),
        ).drop("sku")


def deep_boundary() -> OodCase:
    X, y = _synthetic(4000, 9)
    rng = np.random.default_rng(9)
    skus = [f" {rng.choice(['abc', 'XYZ', 'Mno', 'pqr'])}-{rng.integers(0, 10**4)} " for _ in y]
    df = pl.from_pandas(X).with_columns(sku=pl.Series(skus))
    y = y + 2 * (df["sku"].str.contains("XYZ")).to_numpy()
    pre = ColumnTransformer(
        [("prefix", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["prefix"])],
        remainder="passthrough",
    )
    model = lgb.LGBMRegressor(n_estimators=300, num_leaves=63, verbose=-1)
    pipe = Pipeline([("codes", PolarsCodes()), ("pre", pre), ("model", model)]).fit(df, y)
    probe = pl.concat(
        [
            df.head(200),
            df.head(4).with_columns(sku=pl.Series(["", None, " é\U0001f600x-1", "xyz"])),
        ]
    )
    label = "deep onnx-boundary: Polars str.slice -> OneHotEncoder -> LGBMRegressor (300 trees)"
    return OodCase(
        5, label, pipe, probe, sample=df.head(400), target="onnx-boundary",
        walls=("onnx-strict",), wall_code=DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        wall_step="codes",
    )  # fmt: skip


class PandasLogs(BaseEstimator, TransformerMixin):
    """Raw pandas feature code: no ONNX tier compiles it, split-auto keeps it in Python."""

    def fit(self, X: Any, y: Any = None) -> PandasLogs:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["log_x11"] = np.log1p(X["x11"].abs())
        return out


def deep_split() -> OodCase:
    X, y = _synthetic(4000, 11)
    model = xgb.XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05)
    pipe = Pipeline([("logs", PandasLogs()), ("scale", StandardScaler()), ("model", model)])
    pipe.fit(X, y)
    label = "deep split-auto: pandas features -> StandardScaler -> XGBRegressor (400 trees)"
    return OodCase(
        5, label, pipe, _probe(X, 12), sample=X.head(400), target="split-auto",
        walls=("onnx-strict", "onnx-boundary"), wall_code=DiagnosticCode.UNSUPPORTED_ESTIMATOR,
        wall_step="logs",
    )  # fmt: skip


DEEP: dict[str, Builder] = {
    "xgb_regressor_500": lambda: _deep(
        xgb.XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.05)
    ),
    "xgb_multiclass_300": lambda: _deep(
        xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1), classes=4
    ),
    "lgbm_regressor_500": lambda: _deep(
        lgb.LGBMRegressor(n_estimators=500, num_leaves=63, learning_rate=0.05, verbose=-1)
    ),
    "lgbm_classifier_400": lambda: _deep(
        lgb.LGBMClassifier(n_estimators=400, num_leaves=63, verbose=-1), classes=2
    ),
    "random_forest_200_depth14": lambda: _deep(
        RandomForestRegressor(n_estimators=200, max_depth=14, random_state=0, n_jobs=-1)
    ),
    "onnx_boundary_lgbm_300": deep_boundary,
    "split_auto_xgb_400": deep_split,
}


def _tree_ensemble_is_float64(model: skiln.PortableModel) -> int:
    """Split values of every ``ai.onnx.ml`` ``TreeEnsemble`` are float64; returns leaf count."""
    graph = onnx.load_from_string(model.onnx_bytes).graph
    ensembles = [n for n in graph.node if n.op_type == "TreeEnsemble"]
    assert len(ensembles) == 1 and ensembles[0].domain == "ai.onnx.ml"
    attrs = {a.name: a for a in ensembles[0].attribute}
    assert attrs["nodes_splits"].t.data_type == onnx.TensorProto.DOUBLE
    assert attrs["leaf_weights"].t.data_type == onnx.TensorProto.DOUBLE
    return len(attrs["leaf_targetids"].ints)


def _round_trip(result: CaseResult, path: Path) -> None:
    """The saved bundle reloads (hashes verified) and predicts bit for bit the same."""
    loaded = skiln.load(result.model.save(path))
    probe = result.case.probe
    np.testing.assert_array_equal(loaded.predict(probe), result.model.predict(probe))
    if result.case.is_classifier:
        np.testing.assert_array_equal(
            loaded.predict_proba(probe), result.model.predict_proba(probe)
        )


@pytest.mark.parametrize("name", list(DEEP))
def test_deep_ensemble(name: str, tmp_path: Path) -> None:
    result = run_case(DEEP[name]())
    leaves = _tree_ensemble_is_float64(result.model)
    _round_trip(result, tmp_path / name)
    print_result(result, f"TreeEnsemble: {leaves:,} leaves, float64 splits; bundle round trip OK")
