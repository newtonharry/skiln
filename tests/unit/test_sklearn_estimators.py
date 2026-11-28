"""Linear and tree models: predictions, probabilities, labels, NaN routing, threshold probes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    PowerTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import skiln
from skiln.ir.diagnostics import DiagnosticCode
from tests.parity import exports

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")  # unknown categories etc.
RNG = np.random.default_rng(7)
X = RNG.normal(size=(400, 4))
X_NAN = np.where(RNG.random(X.shape) < 0.12, np.nan, X)
Y = X @ np.array([1.5, -2.0, 0.5, 3.0]) + 0.3 * RNG.normal(size=len(X))
Y_BIN = (Y > 0).astype(np.int64)
Y_MULTI = np.digitize(Y, [-2.0, 1.0])  # 3 classes
Y_STR = np.array(["low", "mid", "high"], dtype=object)[Y_MULTI]
PROBE = np.vstack([X_NAN[:80], X[:20] * 30, np.full((1, 4), np.nan)])
TARGETS = {"bin": Y_BIN, "multi": Y_MULTI, "str": Y_STR, "int_labels": Y_MULTI * 10 - 7}


# --------------------------------------------------------------------------- linear


@pytest.mark.parametrize(
    "est",
    [
        LinearRegression(),
        Ridge(alpha=2.0),
        Lasso(alpha=0.01),
        ElasticNet(alpha=0.01),
        SGDRegressor(random_state=0),
    ],
    ids=lambda e: type(e).__name__,
)
def test_linear_regressors(est: Any) -> None:
    model = exports(make_pipeline(StandardScaler(), est).fit(X, Y), X[:100] * 3)
    assert model.manifest.output_schema.shape == ("N",)
    assert model.predict(X[:3]).shape == (3,)


def test_multi_output_and_column_target_shapes_follow_sklearn() -> None:
    two = exports(Ridge().fit(X, np.c_[Y, -Y]), X[:50])
    assert two.manifest.output_schema.shape == ("N", 2)
    col = exports(LinearRegression().fit(X, Y[:, None]), X[:50])
    assert col.predict(X[:5]).shape == (5, 1)


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_logistic_regression(target: str) -> None:
    y = TARGETS[target]
    model = exports(LogisticRegression(max_iter=500).fit(X, y), X[:150] * 2)
    clf_classes = tuple(np.unique(y).tolist())
    assert model.manifest.classes == clf_classes


def test_logistic_regression_tied_decision_is_class_zero() -> None:
    """Binary predict is decision > 0, so a decision of exactly 0 picks classes_[0]."""
    clf = LogisticRegression().fit(X, Y_BIN)
    clf.coef_[:] = 0.0
    clf.intercept_[:] = 0.0
    model = exports(clf, X[:5])
    assert model.predict(X[:5]).tolist() == [0] * 5
    np.testing.assert_array_equal(model.predict_proba(X[:5]), np.full((5, 2), 0.5))


@pytest.mark.parametrize("loss", ["log_loss", "modified_huber", "hinge"])
@pytest.mark.parametrize("target", ["bin", "multi", "str"])
def test_sgd_classifier(loss: str, target: str) -> None:
    clf = SGDClassifier(loss=loss, random_state=0).fit(
        StandardScaler().fit_transform(X), TARGETS[target]
    )
    model = exports(clf, X[:150] * 3)
    hard = loss == "hinge"
    assert ("probabilities" in model.manifest.metadata) is hard
    if hard:
        proba = model.predict_proba(X[:20])
        assert set(np.unique(proba)) <= {0.0, 1.0}
        assert (proba.sum(axis=1) == 1).all()


def test_modified_huber_all_zero_rows_become_uniform() -> None:
    clf = SGDClassifier(loss="modified_huber", random_state=0).fit(X, Y_MULTI)
    clf.coef_[:] = 0.0
    clf.intercept_[:] = -5.0  # every OvR score clipped to -1 -> all-zero probabilities
    model = exports(clf, X[:10])
    np.testing.assert_array_equal(model.predict_proba(X[:10]), np.full((10, 3), 1 / 3))


# --------------------------------------------------------------------------- trees

TREE_REGRESSORS = [
    DecisionTreeRegressor(max_depth=6, random_state=0),
    RandomForestRegressor(n_estimators=25, max_depth=7, random_state=0),
    ExtraTreesRegressor(n_estimators=25, max_depth=7, random_state=0),
    GradientBoostingRegressor(n_estimators=40, max_depth=3, random_state=0),
    HistGradientBoostingRegressor(max_iter=40, random_state=0),
]
TREE_CLASSIFIERS = [
    DecisionTreeClassifier(max_depth=6, random_state=0),
    RandomForestClassifier(n_estimators=25, max_depth=7, random_state=0),
    ExtraTreesClassifier(n_estimators=25, max_depth=7, random_state=0),
    GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0),
    HistGradientBoostingClassifier(max_iter=30, random_state=0),
]
_name = lambda e: type(e).__name__  # noqa: E731


def _nan_ok(est: Any) -> bool:
    return not isinstance(est, GradientBoostingRegressor | GradientBoostingClassifier)


@pytest.mark.parametrize("est", TREE_REGRESSORS, ids=_name)
def test_tree_regressors_are_exact(est: Any) -> None:
    data = X_NAN if _nan_ok(est) else X
    est.fit(data, Y)
    model = exports(est, PROBE if _nan_ok(est) else X[:100] * 3, exact=True)
    assert model.manifest.opsets == {"ai.onnx": 21, "ai.onnx.ml": 5}


@pytest.mark.parametrize("target", sorted(TARGETS))
@pytest.mark.parametrize("est", TREE_CLASSIFIERS, ids=_name)
def test_tree_classifiers(est: Any, target: str) -> None:
    data = X_NAN if _nan_ok(est) else X
    est.fit(data, TARGETS[target])
    exports(est, PROBE if _nan_ok(est) else X[:100] * 3)


def test_multi_output_tree_regressor() -> None:
    est = RandomForestRegressor(n_estimators=5, random_state=0).fit(X_NAN, np.c_[Y, Y**2])
    model = exports(est, PROBE, exact=True)
    assert model.manifest.output_schema.shape == ("N", 2)


def test_gradient_boosting_exponential_loss_and_zero_init() -> None:
    exports(GradientBoostingClassifier(loss="exponential", n_estimators=20).fit(X, Y_BIN), X[:80])
    exports(GradientBoostingRegressor(init="zero", n_estimators=20).fit(X, Y), X[:80], exact=True)
    exports(GradientBoostingRegressor(loss="huber", n_estimators=20).fit(X, Y), X[:80], exact=True)


def test_gradient_boosting_with_estimator_init_is_rejected() -> None:
    est = GradientBoostingRegressor(init=LinearRegression(), n_estimators=5).fit(X, Y)
    report = skiln.check(est, X[:10])
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "init" in report.errors[0].message


@pytest.mark.parametrize("loss", ["poisson", "gamma", "absolute_error"])
def test_hist_gradient_boosting_regressor_links(loss: str) -> None:
    est = HistGradientBoostingRegressor(loss=loss, max_iter=30).fit(X_NAN, np.exp(Y / 4))
    exports(est, PROBE)


def test_hist_gradient_boosting_native_categories_are_rejected() -> None:
    df = pd.DataFrame(
        {"c": pd.Categorical(RNG.choice(list("abc"), 300)), "x": RNG.normal(size=300)}
    )
    est = HistGradientBoostingRegressor(max_iter=5, categorical_features="from_dtype")
    est.fit(df, (df["c"] == "a") * 2.0 + df["x"])
    report = skiln.check(est, df)
    (error,) = report.errors
    assert "categorical" in error.message and error.fix_hint is not None
    assert (
        error.provenance is not None
        and error.provenance.estimator_type == "HistGradientBoostingRegressor"
    )


def test_single_leaf_trees() -> None:
    exports(DecisionTreeRegressor().fit(X, np.full(len(X), 2.5)), X[:10], exact=True)
    exports(DecisionTreeClassifier().fit(X, np.ones(len(X), dtype=int) * 3), X[:10])


@pytest.mark.parametrize(
    "est",
    [
        DecisionTreeRegressor(max_depth=8),
        RandomForestRegressor(10, random_state=0),
        GradientBoostingRegressor(n_estimators=10),
        HistGradientBoostingRegressor(max_iter=10),
    ],
    ids=_name,
)
def test_threshold_probes_route_exactly(est: Any) -> None:
    """x = threshold, threshold +- 1e-12 and nextafter: sklearn trees compare float32(x)."""
    est.fit(X, Y)
    thresholds = _thresholds(est)
    rows = []
    for feature, t in thresholds:
        for v in (t, t - 1e-12, t + 1e-12, np.nextafter(t, np.inf), np.nextafter(t, -np.inf)):
            row = X[len(rows) % len(X)].copy()
            row[feature] = v
            rows.append(row)
    probe = np.array(rows)
    assert len(probe) >= 50
    exports(est, probe, exact=True)


def _thresholds(est: Any) -> list[tuple[int, float]]:
    if isinstance(est, HistGradientBoostingRegressor):
        nodes = [n for it in est._predictors for p in it for n in p.nodes if not n["is_leaf"]]
        return [(int(n["feature_idx"]), float(n["num_threshold"])) for n in nodes][:120]
    trees = [est] if hasattr(est, "tree_") else list(np.ravel(est.estimators_))
    out = []
    for t in trees:
        tree = t.tree_
        out += [
            (int(f), float(v)) for f, v in zip(tree.feature, tree.threshold, strict=True) if f >= 0
        ]
    return out[:120]


@pytest.mark.parametrize(
    "est",
    [DecisionTreeClassifier(random_state=0), HistGradientBoostingClassifier(max_iter=10)],
    ids=_name,
)
def test_nan_routing_follows_missing_go_to_left(est: Any) -> None:
    """Missing values seen in training go where the tree sent them; unseen ones too."""
    x = X.copy()
    half = RNG.random(len(x)) < 0.5
    x[(Y_BIN == 0) & half, 0] = np.nan  # low x0 means class 0: NaN belongs left
    x[(Y_BIN == 1) & half, 3] = np.nan  # high x3 means class 1: NaN belongs right
    est.fit(x, Y_BIN)
    probe = np.tile(X[:40], (4, 1))
    for col in range(4):
        probe[col * 40 : (col + 1) * 40, col] = np.nan  # also features never NaN in training
    exports(est, probe)
    if isinstance(est, DecisionTreeClassifier):
        assert set(np.unique(est.tree_.missing_go_to_left[est.tree_.feature >= 0])) == {0, 1}


def test_classifier_label_ties_pick_the_first_class() -> None:
    """Two-tree forest votes 1:1 -> proba 0.5/0.5 -> argmax picks classes_[0] (np.argmax)."""
    est = RandomForestClassifier(n_estimators=2, random_state=0)  # pure leaves: one-hot votes
    est.fit(X, np.array(["no", "yes"], dtype=object)[Y_BIN ^ (RNG.random(len(X)) < 0.2)])
    proba = est.predict_proba(X)
    tied = proba.max(axis=1) == 0.5
    assert tied.any()
    model = exports(est, X)
    assert (model.predict(X[tied]) == est.classes_[np.argmax(proba[tied], axis=1)]).all()


def test_tree_after_ulp_sensitive_cosine_fails_closed() -> None:
    """NumPy's SIMD cos and ONNX Runtime's differ in the last bit on symmetric angles.

    A histogram GBM fitted on cos of 7 discrete angles splits between values one ulp
    apart, which no ONNX kernel reproduces. skiln must refuse (SKL007), not return a
    silently different model.
    """
    angles = 2 * np.pi * np.repeat(np.arange(7), 60) / 7
    feats = angles[:, None]
    noise = np.random.default_rng(0).normal(0, 0.01, len(angles))
    pipe = make_pipeline(
        FunctionTransformer(np.cos), HistGradientBoostingRegressor(max_iter=20, min_samples_leaf=5)
    )
    pipe.fit(feats, np.isin(np.arange(len(angles)) // 60, [2, 4, 6]) + noise)
    cos_np = np.unique(np.cos(angles))
    if len(cos_np) == 4:  # this platform's numpy cos is symmetric: nothing to pin
        pytest.skip("numpy cos is bit-symmetric on this platform")
    report = skiln.check(pipe, feats)
    assert [d.code for d in report.errors] == [DiagnosticCode.PARITY_FAILURE]
    assert "transcendental" in (report.errors[0].fix_hint or "")


# --------------------------------------------------------------------------- target transforms


@pytest.mark.parametrize(
    "kwargs",
    [
        {"func": np.log1p, "inverse_func": np.expm1},
        {"func": np.sqrt, "inverse_func": np.square},
        {"transformer": StandardScaler()},
        {"transformer": MinMaxScaler()},
        {"transformer": PowerTransformer()},
        {"transformer": PowerTransformer(method="box-cox", standardize=False)},
    ],
    ids=str,
)
def test_transformed_target_regressor(kwargs: dict[str, Any]) -> None:
    y = np.exp(Y / 3)
    est = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), Ridge()), **kwargs)
    est.fit(X, y)
    model = exports(est, X[:100] * 1.5)
    assert model.predict(X[:4]).shape == (4,)


def test_transformed_target_with_tree_regressor_and_nan() -> None:
    est = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(max_iter=20), func=np.log, inverse_func=np.exp
    ).fit(X_NAN, np.exp(Y / 3))
    exports(est, PROBE)


def test_float32_precision_exports_and_reports_parity() -> None:
    est = make_pipeline(StandardScaler(), RandomForestRegressor(10, random_state=0)).fit(X, Y)
    model = skiln.export(est, X[:100].astype(np.float32), precision="float32", atol=1e-4, rtol=1e-4)
    assert model.manifest.precision == "float32"
    assert {c.dtype.value for c in model.manifest.input_schema.columns} == {"float32"}
    lin = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, Y_MULTI)
    skiln.export(lin, X[:100], precision="float32", atol=1e-4, rtol=1e-4)


def test_unsupported_estimator_is_reported() -> None:
    from sklearn.svm import SVR

    report = skiln.check(make_pipeline(StandardScaler(), SVR()).fit(X, Y), X[:10])
    (error,) = report.errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert error.provenance is not None and error.provenance.step_path == ("svr",)


def test_subclasses_are_not_compiled_as_their_parent() -> None:
    class Scaled(LinearRegression):
        def predict(self, X: Any) -> Any:
            return super().predict(X) * 2

    report = skiln.check(Scaled().fit(X, Y), X[:10])
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]


# --------------------------------------------------------------------------- review regressions


@pytest.mark.parametrize(
    ("multi_class", "solver", "ovr"),
    [
        ("deprecated", "liblinear", True),  # scikit-learn 1.5-1.7 default with liblinear
        ("auto", "liblinear", True),
        ("multinomial", "liblinear", True),  # liblinear has no multinomial mode
        ("ovr", "lbfgs", True),
        ("deprecated", "lbfgs", False),
        ("auto", "lbfgs", False),
    ],
)
def test_liblinear_logistic_regression_is_one_vs_rest(
    multi_class: str, solver: str, ovr: bool
) -> None:
    from types import SimpleNamespace

    from skiln.frontends.sklearn_walker import _is_ovr

    assert _is_ovr(SimpleNamespace(multi_class=multi_class, solver=solver)) is ovr


def test_gradient_boosting_with_stratified_dummy_init_is_rejected() -> None:
    from sklearn.dummy import DummyClassifier

    gb = GradientBoostingClassifier(
        init=DummyClassifier(strategy="stratified", random_state=0), n_estimators=3
    ).fit(X, Y_MULTI)
    report = skiln.check(gb, X)
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "stratified" in report.errors[0].message
    deterministic = GradientBoostingClassifier(
        init=DummyClassifier(strategy="prior"), n_estimators=3
    ).fit(X, Y_MULTI)
    exports(deterministic, X[:50])


@pytest.mark.parametrize(("lam", "sign"), [(0.0, 1.0), (2.0, -1.0)])
def test_yeo_johnson_inverse_at_lambda_0_and_2_uses_expm1(lam: float, sign: float) -> None:
    """``exp(y) - 1`` loses ~4 significant digits for ``y ~ 1e-13``; expm1 keeps them all."""
    y = sign * (1e-12 + 1e-13 * np.abs(X[:, 0]))
    ttr = TransformedTargetRegressor(
        LinearRegression(), transformer=PowerTransformer(standardize=False)
    ).fit(X, y)
    ttr.transformer_.lambdas_[:] = lam
    raw = ttr.regressor_.predict(X)
    assert np.all(np.sign(raw) == sign)
    exact = np.expm1(raw) if lam == 0.0 else -np.expm1(-raw)
    model = exports(ttr, X)  # scikit-learn's exp(y) - 1 agrees within atol
    np.testing.assert_allclose(model.predict(X), exact, rtol=1e-12, atol=0)
