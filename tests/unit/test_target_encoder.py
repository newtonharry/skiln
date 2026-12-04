"""``TargetEncoder.transform`` compiles to per-category lookups that match scikit-learn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

import skiln
from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.types import STRING_NULL
from tests.ood.harness import serve_in_fresh_process
from tests.parity import exports

pytestmark = [
    pytest.mark.filterwarnings("ignore::UserWarning"),
    # scikit-learn 1.9 deprecates random_state for cv=; it keeps fits deterministic on 1.5+
    pytest.mark.filterwarnings("ignore:.*random_state.*:FutureWarning"),
]
RNG = np.random.default_rng(7)
N = 400
CITY = RNG.choice(np.array(["syd", "mel", "bne", "per", "hob"], dtype=object), N)
CITY[::13] = np.nan
DF = pd.DataFrame(
    {
        "city": CITY,
        "size": RNG.choice([1, 2, 3, 40], N),
        "w": RNG.choice([0.5, 1.5, np.nan], N),
        "flag": RNG.choice(np.array(["y", "n"], dtype=object), N),
        "x": RNG.normal(size=N),
    }
)
Y = (
    DF["city"].map({"syd": 2.0, "mel": -1.0, "bne": 0.5}).fillna(3.0).to_numpy()
    + 0.1 * DF["size"].to_numpy()
    + DF["x"].to_numpy()
    + RNG.normal(size=N)
)
PROBE = pd.DataFrame(
    {
        "city": np.array(["syd", None, np.nan, "zzz", "hob"], dtype=object),
        "size": [1, 2, 99, 40, 3],
        "w": [0.5, np.nan, 7.0, 1.5, np.nan],
        "flag": np.array(["y", None, "?", "n", "n"], dtype=object),
        "x": [0.0, 1.0, -1.0, 2.0, 0.5],
    }
)
ENCODED = ["city", "size", "w", "flag"]


def _encoder(**kw: Any) -> TargetEncoder:
    return TargetEncoder(random_state=0, **kw)


def _encoding(enc: TargetEncoder, i: int, category: Any) -> float:
    cats = list(enc.categories_[i])
    index = next(k for k, c in enumerate(cats) if c is category or c == category)
    return float(enc.encodings_[i][index])


def test_transform_uses_full_data_encodings_and_target_mean_for_unknowns() -> None:
    enc = _encoder().fit(DF[ENCODED], Y)
    model = exports(enc, PROBE[ENCODED])
    out = model.transform(PROBE[ENCODED])
    np.testing.assert_allclose(out, enc.transform(PROBE[ENCODED]), rtol=1e-12)
    mean = float(enc.target_mean_)
    nan_city = _encoding(enc, 0, next(c for c in enc.categories_[0] if c != c))
    assert out[1, 0] == out[2, 0] == nan_city  # missing was a fitted city category
    assert out[3, 0] == mean  # unseen city
    assert out[2, 1] == mean  # unseen size
    assert out[0, 2] == _encoding(enc, 2, 0.5) and out[2, 2] == mean  # unseen w
    assert out[1, 3] == mean and out[2, 3] == mean  # flag: missing never fitted, unseen
    # the compiled graph is transform(), not the cross-fitted fit_transform()
    assert not np.allclose(enc.fit_transform(DF[ENCODED], Y), enc.transform(DF[ENCODED]))
    assert model.manifest.output_schema.names == tuple(ENCODED)


def test_binary_target_with_string_labels() -> None:
    enc = _encoder().fit(DF[ENCODED], np.where(Y > 0, "yes", "no"))
    assert enc.target_type_ == "binary"
    exports(enc, PROBE[ENCODED])


def test_float32_precision() -> None:
    enc = _encoder().fit(DF[ENCODED], Y)
    model = skiln.export(enc, PROBE[ENCODED], precision="float32")
    expected = enc.transform(PROBE[ENCODED]).astype(np.float32)
    np.testing.assert_array_equal(model.transform(PROBE[ENCODED]), expected)


@pytest.mark.parametrize("missing", [None, np.nan], ids=["None", "NaN"])
def test_one_missing_string_category_covers_none_and_nan(missing: Any) -> None:
    X = DF[["city"]].to_numpy().copy()
    X[::13, 0] = missing
    enc = _encoder().fit(X, Y)
    exports(enc, X)  # parity on the missing value the encoder was fitted on
    probe = np.array([[None], [np.nan]], dtype=object)
    learned = float(enc.encodings_[0][-1])
    # skiln reads every missing string as one value, as for OneHotEncoder/OrdinalEncoder;
    # scikit-learn's NumPy path treats the other missing marker as an unknown category
    model = skiln.export(enc, X, verify="sample")
    np.testing.assert_array_equal(model.transform(probe)[:, 0], [learned, learned])
    ref = enc.transform(probe)[:, 0]
    fitted = 0 if missing is None else 1
    assert ref[fitted] == learned and ref[1 - fitted] == float(enc.target_mean_)


def test_polars_string_column() -> None:
    df = pl.DataFrame({"city": [None if c != c else c for c in CITY]})
    enc = _encoder().fit(df, Y)
    exports(enc, df)


# --------------------------------------------------------------------------- pipelines


def _column_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        [("te", _encoder(), ENCODED), ("num", StandardScaler(), ["x"])], sparse_threshold=0
    )


@pytest.mark.parametrize(
    "model",
    [
        Ridge(),
        xgb.XGBRegressor(n_estimators=10, max_depth=3),
        lgb.LGBMRegressor(n_estimators=10, verbose=-1),
    ],
    ids=["ridge", "xgboost", "lightgbm"],
)
def test_inside_column_transformer_and_pipeline(model: Any) -> None:
    pipe = make_pipeline(_column_transformer(), model).fit(DF, Y)
    exported = skiln.export(pipe, PROBE)
    assert exported.parity_report is not None and exported.parity_report["passed"]
    assert exported.parity_report["fuzz_probe_kinds"].get("category", 0) > 0
    for rows in (PROBE, DF.iloc[:50]):
        np.testing.assert_allclose(exported.predict(rows), pipe.predict(rows), rtol=1e-5, atol=1e-6)


def test_binary_classifier_pipeline() -> None:
    y = np.where(Y > 1, "yes", "no")
    pipe = make_pipeline(_column_transformer(), LogisticRegression()).fit(DF, y)
    exports(pipe, PROBE)


@pytest.mark.parametrize("frame", ["pandas", "polars"])
def test_skrub_table_vectorizer_high_cardinality(frame: str) -> None:
    labels = np.array([f"k{i}" for i in range(60)], dtype=object)
    df = pd.DataFrame({"hc": RNG.choice(labels, N), "num": RNG.normal(size=N)})
    df.loc[:5, "hc"] = None
    y = df["hc"].str.len().fillna(0).to_numpy() + df["num"].to_numpy()
    sample: Any = df if frame == "pandas" else pl.from_pandas(df)
    tv = skrub.TableVectorizer(high_cardinality=_encoder(target_type="continuous"))
    pipe = make_pipeline(tv, Ridge()).fit(sample, y)
    steps = [type(s).__name__ for s in pipe[0].all_processing_steps_["hc"]]
    assert "TargetEncoder" in steps
    model = skiln.export(pipe, sample)
    assert model.parity_report is not None and model.parity_report["passed"]
    # skrub hands Ridge float32 columns, and Ridge then predicts in float32
    np.testing.assert_allclose(model.predict(sample), pipe.predict(sample), rtol=1e-5, atol=1e-6)


def test_serving_imports_no_training_library(tmp_path: Path) -> None:
    pipe = make_pipeline(_column_transformer(), Ridge()).fit(DF, Y)
    bundle = skiln.export(pipe, PROBE).save(tmp_path / "target_encoder")
    served, imported = serve_in_fresh_process(bundle, PROBE)
    assert imported == []
    np.testing.assert_allclose(served, pipe.predict(PROBE), rtol=1e-9)


# --------------------------------------------------------------------------- fail closed


def test_multiclass_target_is_rejected() -> None:
    enc = _encoder().fit(DF[["city"]], RNG.integers(0, 3, N))
    (error,) = skiln.check(enc, DF[["city"]]).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "multiclass" in error.message


def test_unfitted_encoder_is_reported() -> None:
    (error,) = skiln.check(TargetEncoder(), DF[["city"]]).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR and "not fitted" in error.message


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["a", None, np.nan, "b"], "more than one missing-value category"),
        (["a", STRING_NULL, np.nan, "b"], "reserved null token"),
    ],
    ids=["none_and_nan", "null_token"],
)
def test_ambiguous_missing_string_categories_are_rejected(values: list[Any], message: str) -> None:
    X = np.array(values * 25, dtype=object)[:, None]
    enc = _encoder().fit(X, RNG.normal(size=len(X)))
    (error,) = skiln.check(enc, X).errors
    assert error.code is DiagnosticCode.SCHEMA_ERROR and message in error.message
