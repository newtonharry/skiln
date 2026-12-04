"""XGBoost native categorical splits compile to ``BRANCH_MEMBER`` nodes that route like XGBoost."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

import skiln
from skiln.backend.emitter import emit
from skiln.backend.legalizer import legalize
from skiln.frontends.trees import _Forest, xgb_category_sets, xgb_model
from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.graph import LT, MEMBER, IRError, IRGraph
from skiln.ir.types import DType
from skiln.runtime.manifest import MANIFEST_JSON_SCHEMA_V1, BundleManifest, ManifestError
from skiln.runtime.model import InputValidationError
from skiln.verify.fuzz import tree_splits
from tests.ood.harness import serve_in_fresh_process

TOL = {"rtol": 1e-5, "atol": 1e-6}  # XGBoost sums float32 leaf values
LABELS = list("abcdefgh")
EFFECT = dict(zip(LABELS, [3.0, -2.0, 1.0, 0.0, -1.0, 2.0, -3.0, 0.5], strict=True))


def _data(n: int = 600, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels (10% missing, whose targets pull both ways), a numeric column and a target."""
    rng = np.random.default_rng(seed)
    c = rng.choice(np.array(LABELS, dtype=object), n)
    missing = rng.random(n) < 0.1
    c[missing] = None
    x = rng.normal(size=n)
    y = np.array([EFFECT[v] if v is not None else 0.0 for v in c]) + 0.5 * x
    y[missing] = rng.choice([-4.0, 4.0], int(missing.sum()))
    return c, x, y


C, X_NUM, Y = _data()
PANDAS = pd.DataFrame({"c": pd.Categorical(C, categories=LABELS), "x": X_NUM})
POLARS = pl.DataFrame({"c": pl.Series(list(C), dtype=pl.Enum(LABELS)), "x": X_NUM})
SPLITS = {"partition": 1, "one_hot": 16}  # max_cat_to_onehot


def _xgb(cls: Any = xgb.XGBRegressor, split: str = "partition", **kw: Any) -> Any:
    return cls(
        n_estimators=20,
        max_depth=3,
        enable_categorical=True,
        max_cat_to_onehot=SPLITS[split],
        random_state=0,
        **kw,
    )


def _export(est: Any, sample: Any, **kw: Any) -> Any:
    model = skiln.export(est, sample, **kw)
    report = model.parity_report
    assert report is not None and report["passed"] and report["fuzz_white_box_error"] is None
    return model


def _check_predictions(model: Any, est: Any, rows: Any) -> None:
    if hasattr(est, "classes_"):
        assert (model.predict(rows) == est.predict(rows)).all()
        np.testing.assert_allclose(model.predict_proba(rows), est.predict_proba(rows), **TOL)
    else:
        np.testing.assert_allclose(model.predict(rows), est.predict(rows), **TOL)


def _member_nodes(model: Any) -> tuple[int, int]:
    """(MEMBER nodes, NaN delimiters in membership_values) of the bundle's TreeEnsemble."""
    graph = onnx.load_model_from_string(model.onnx_bytes).graph
    (node,) = [n for n in graph.node if n.op_type == "TreeEnsemble"]
    attrs = {a.name: a for a in node.attribute}
    modes = onnx.numpy_helper.to_array(attrs["nodes_modes"].t)
    members = onnx.numpy_helper.to_array(attrs["membership_values"].t)
    return int((modes == MEMBER).sum()), int(np.isnan(members).sum())


# --------------------------------------------------------------------------- routing


@pytest.mark.parametrize("split", list(SPLITS))
@pytest.mark.parametrize("frame", ["pandas", "polars"])
def test_string_categories_route_like_xgboost(split: str, frame: str) -> None:
    sample = PANDAS if frame == "pandas" else POLARS
    est = _xgb(split=split).fit(sample, Y)
    sets = [s for t in xgb_model(est)["trees"] for s in xgb_category_sets(t).values()]
    sizes = {len(s) for s in sets}
    assert sizes == {1} if split == "one_hot" else max(sizes) > 1
    defaults = {
        t["default_left"][node] for t in xgb_model(est)["trees"] for node in xgb_category_sets(t)
    }
    assert defaults == {0, 1}  # both NaN directions are exercised
    model = _export(est, sample)
    assert _member_nodes(model) == (len(sets), len(sets))
    _check_predictions(model, est, sample)
    kinds = model.parity_report["fuzz_probe_kinds"]
    assert kinds.get("category", 0) >= 4 and kinds.get("null", 0) >= 1


@pytest.mark.parametrize("frame", ["pandas", "polars"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_categorical_classifiers(frame: str, n_classes: int) -> None:
    sample = PANDAS if frame == "pandas" else POLARS
    y = np.digitize(Y, [0.0] if n_classes == 2 else [-1.0, 1.0])
    est = _xgb(xgb.XGBClassifier).fit(sample, y)
    _check_predictions(_export(est, sample), est, sample)


def test_float32_precision() -> None:
    est = _xgb().fit(PANDAS, Y)
    model = _export(est, PANDAS, precision="float32")
    np.testing.assert_allclose(model.predict(PANDAS), est.predict(PANDAS), rtol=1e-5, atol=1e-5)


def test_unicode_and_empty_labels_are_matched_exactly() -> None:
    rng = np.random.default_rng(0)
    labels = ["é", "é", "日本", "a b", ""]
    c = rng.choice(np.array(labels, dtype=object), 400)
    df = pd.DataFrame({"c": pd.Categorical(c, categories=labels), "x": rng.normal(size=400)})
    y = np.array([labels.index(v) for v in c], dtype=float) ** 2
    est = _xgb().fit(df, y)
    model = _export(est, df)
    assert model.manifest.input_schema.columns[0].categories == tuple(labels)
    _check_predictions(model, est, df)


# --------------------------------------------------------------------------- codes


CODE_PROBES = [
    0.0, 1.0, 2.0, 5.0, 7.0, 8.0, 1.5, 1.9999, 2.5,
    float(np.nextafter(1.0, 0.0)),  # rounds to 1.0 in float32: category 1, not 0
    float(np.nextafter(3.0, 0.0)), -0.0, -0.5, -1.0, -7.0, math.inf, -math.inf, math.nan,
    float(2**24), float(2**24 + 2), 1e30, -1e30,
]  # fmt: skip


def _codes() -> np.ndarray:
    codes = pd.Categorical(C, categories=LABELS).codes.astype(np.float64)
    return np.column_stack([np.where(codes < 0, np.nan, codes), X_NUM])


@pytest.mark.parametrize("split", list(SPLITS))
def test_integer_codes_floor_float32_and_send_invalid_values_left(split: str) -> None:
    X = _codes()
    est = _xgb(split=split, feature_types=["c", "q"]).fit(X, Y)
    model = _export(est, X)
    assert model.parity_report["fuzz_probe_kinds"].get("category", 0) >= 10
    rows = np.array([[v, x] for v in CODE_PROBES for x in (-1.0, 0.3)])
    np.testing.assert_allclose(model.predict(rows), est.predict(rows), **TOL)
    # the float32 cast happens before truncation: nextafter(1, 0) is category 1, not 0
    probe = np.array([[np.nextafter(1.0, 0.0), 0.0], [1.0, 0.0], [0.0, 0.0]])
    out = est.predict(probe)
    assert out[0] == out[1]
    np.testing.assert_allclose(model.predict(probe), out, **TOL)


@pytest.mark.parametrize(
    "encoder",
    [
        OrdinalEncoder(),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    ],
    ids=["nan_missing", "unknown_minus_one"],
)
def test_ordinal_codes_from_a_pipeline(encoder: OrdinalEncoder) -> None:
    df = pd.DataFrame({"c": C, "x": X_NUM})
    ct = ColumnTransformer([("oe", encoder, ["c"])], remainder="passthrough", sparse_threshold=0)
    pipe = make_pipeline(ct, _xgb(feature_types=["c", "q"])).fit(df, Y)
    model = _export(pipe, df)
    probe = pd.DataFrame({"c": ["a", "h", None, "a"], "x": [0.0, 1.0, -1.0, 2.0]})
    if encoder.handle_unknown != "error":
        probe.loc[3, "c"] = "never-seen"  # unknown_value=-1: XGBoost sends it left
    _check_predictions(model, pipe, probe)


def test_categorical_passthrough_column_transformer() -> None:
    ct = ColumnTransformer([("keep", "passthrough", ["c", "x"])], verbose_feature_names_out=False)
    pipe = make_pipeline(ct.set_output(transform="pandas"), _xgb()).fit(PANDAS, Y)
    _check_predictions(_export(pipe, PANDAS), pipe, PANDAS)


# --------------------------------------------------------------------------- vocabulary


@pytest.mark.parametrize("frame", ["pandas", "polars"])
def test_unseen_labels_raise_like_xgboost(frame: str, tmp_path: Path) -> None:
    sample = PANDAS if frame == "pandas" else POLARS
    est = _xgb().fit(sample, Y)
    model = _export(est, sample)
    assert model.manifest.input_schema.columns[0].categories == tuple(LABELS)
    unseen_dtype = pd.DataFrame({"c": pd.Categorical(["zz"]), "x": [0.0]})
    with pytest.raises(ValueError, match="not in the training set"):
        est.predict(unseen_dtype)
    for loaded in (model, skiln.load(model.save(tmp_path / "bundle"))):
        with pytest.raises(InputValidationError, match="'zz'"):
            loaded.predict({"c": np.array(["a", "zz"], dtype=object), "x": np.zeros(2)})
        with pytest.raises(InputValidationError, match="outside the categories"):
            loaded.predict(unseen_dtype)
        nulls = {"c": np.array([None, "b"], dtype=object), "x": np.zeros(2)}
        expected = est.predict(
            pd.DataFrame({"c": pd.Categorical([None, "b"], LABELS), "x": [0.0] * 2})
        )
        np.testing.assert_allclose(loaded.predict(nulls), expected, **TOL)


def test_categories_round_trip_through_the_manifest(tmp_path: Path) -> None:
    model = _export(_xgb().fit(PANDAS, Y), PANDAS)
    data = json.loads((model.save(tmp_path / "bundle") / "manifest.json").read_text())
    assert data["metadata"]["categorical_columns"] == {"c": LABELS}
    jsonschema.validate(data, MANIFEST_JSON_SCHEMA_V1)
    assert BundleManifest.from_dict(data).input_schema == model.manifest.input_schema
    data["metadata"]["categorical_columns"] = {"x": ["1"]}  # a float column
    with pytest.raises(ManifestError, match="categories need a string column"):
        BundleManifest.from_dict(data)
    data["metadata"]["categorical_columns"] = {"nope": ["a"]}
    with pytest.raises(ManifestError, match="unknown input columns"):
        BundleManifest.from_dict(data)


def test_serving_imports_no_training_library(tmp_path: Path) -> None:
    est = _xgb().fit(PANDAS, Y)
    bundle = _export(est, PANDAS).save(tmp_path / "xgb_categorical")
    served, imported = serve_in_fresh_process(bundle, PANDAS)
    assert imported == []
    np.testing.assert_allclose(served, est.predict(PANDAS), **TOL)


# --------------------------------------------------------------------------- fail closed


def test_numeric_category_labels_are_rejected() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"k": pd.Categorical(rng.choice([10, 20, 30], 300)), "x": X_NUM[:300]})
    est = _xgb().fit(df, df["k"].astype(float).to_numpy() + df["x"].to_numpy())
    (error,) = skiln.check(est, df).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "numeric category labels" in error.message


class _RemapToEnum(TransformerMixin, BaseEstimator):
    """A Polars step deriving the categorical column (so it is no raw input)."""

    def fit(self, X: Any, y: Any = None) -> _RemapToEnum:
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.col("c").cast(pl.String).replace({"a": "b"}).cast(pl.Enum(LABELS))
        )


def test_a_derived_string_column_fails_closed() -> None:
    # its unseen labels could not be rejected at the serving boundary, where XGBoost raises
    pipe = make_pipeline(_RemapToEnum(), _xgb()).fit(POLARS, Y)
    (error,) = skiln.check(pipe, POLARS).errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "not a raw input column" in error.message


def test_lightgbm_and_hist_gradient_boosting_categories_stay_rejected() -> None:
    import lightgbm as lgb
    from sklearn.ensemble import HistGradientBoostingRegressor

    X = _codes()
    lgbm = lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(X, Y, categorical_feature=[0])
    hgb = HistGradientBoostingRegressor(max_iter=5, categorical_features=[0]).fit(X, Y)
    for est in (lgbm, hgb):
        (error,) = skiln.check(est, X).errors
        assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
        assert "categorical" in error.message


def test_threshold_probes_skip_categorical_nodes() -> None:
    est = _xgb().fit(PANDAS, Y)
    splits = tree_splits(est)
    assert splits and {feature for _, feature, _ in splits} == {1}  # only x has thresholds


# --------------------------------------------------------------------------- IR


def _run_forest(forest: _Forest, x: np.ndarray) -> np.ndarray:
    g = IRGraph()
    inp = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("TreeEnsemble", inp, spec=forest.spec()))
    legal, _ = legalize(g, "onnx-strict")
    session = ort.InferenceSession(emit(legal)[0], providers=["CPUExecutionProvider"])
    return np.asarray(session.run(None, {"x": x[:, None]})[0])[:, 0]


@pytest.mark.parametrize("default_left", [0, 1])
@pytest.mark.parametrize("right", [[2], [0, 3, 40], []], ids=["one", "several", "empty"])
def test_member_nodes_route_right_set_true_and_nan_by_default(
    right: list[int], default_left: int
) -> None:
    forest = _Forest(1, DType.FLOAT64, mode=LT)
    forest.add(
        left=np.array([1, -1, -1]),
        right=np.array([2, -1, -1]),
        is_leaf=np.array([0, 1, 1]),
        feature=np.zeros(3, dtype=np.int64),
        threshold=np.zeros(3),
        missing_left=np.array([default_left, 0, 0]),
        leaf_value=np.array([0.0, 10.0, 20.0]),  # left leaf 10, right leaf 20
        target=0,
        right_sets={0: right},
    )
    spec = forest.spec()
    assert spec.nodes_modes[0] == (MEMBER if right else LT)
    x = np.array([0.0, 2.0, 3.0, 40.0, 1.0, -1.0, np.nan])
    expected = [20.0 if v in right else 10.0 for v in x[:-1]]
    expected.append(10.0 if default_left else 20.0)
    np.testing.assert_array_equal(_run_forest(forest, x), expected)


def test_tree_ensemble_spec_checks_membership_values() -> None:
    forest = _Forest(1, DType.FLOAT64, mode=LT)
    forest.add(
        left=np.array([1, -1, -1]), right=np.array([2, -1, -1]), is_leaf=np.array([0, 1, 1]),
        feature=np.zeros(3, dtype=np.int64), threshold=np.zeros(3),
        missing_left=np.zeros(3, dtype=np.int64), leaf_value=np.zeros(3), target=0,
        right_sets={0: [1, 2]},
    )  # fmt: skip
    spec = forest.spec()
    spec.validate(1)
    import dataclasses

    for members, match in [
        (None, "exactly when"),
        (np.array([1.0, 2.0]), "trailing NaN"),
        (np.array([np.nan, 1.0, np.nan]), "trailing NaN"),
        (np.array([1.0, np.nan], dtype=np.float32), "nodes_splits dtype"),
        (np.array([np.nan]), "at least one member"),
    ]:
        with pytest.raises(IRError, match=match):
            dataclasses.replace(spec, membership_values=members).validate(1)
    no_member = dataclasses.replace(spec, nodes_modes=np.array([LT], dtype=np.uint8))
    with pytest.raises(IRError, match="exactly when"):
        no_member.validate(1)


def test_polars_cast_to_enum_fails_closed_before_xgboost() -> None:
    enum = pl.Enum(["a", "b", "c"])
    df = pl.DataFrame({"cat": ["a", "b", "c", "a", "b", "c"] * 10, "x": np.linspace(0, 1, 60)})
    y = np.where(df["cat"].to_numpy() == "a", 10.0, 1.0) + df["x"].to_numpy()

    def _to_enum(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(pl.col("cat").cast(enum, strict=False))

    pipe = make_pipeline(
        FunctionTransformer(_to_enum),
        xgb.XGBRegressor(n_estimators=5, max_depth=2, enable_categorical=True, random_state=0),
    ).fit(df, y)
    report = skiln.check(pipe, df, verify="sample")
    assert not report.ok
    assert any(d.code == DiagnosticCode.UNSUPPORTED_POLARS_OP for d in report.errors)
