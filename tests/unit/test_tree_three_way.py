"""Three-way tree oracle: source vs skiln's ONNX graph vs Treelite (dev-only).

Sources are scikit-learn tree models, XGBoost (``treelite.frontend.from_xgboost``) and
LightGBM (``treelite.frontend.from_lightgbm``) boosters, all loaded unmodified.

Treelite is an independent implementation of tree inference. When scikit-learn and
Treelite agree on a row and skiln does not, skiln is the odd one out.

Rules:

- Estimators are loaded into Treelite **unmodified** (``treelite.sklearn.import_model``,
  Treelite 4's name for ``frontend.from_sklearn``). If Treelite cannot load one, the
  three-way test is skipped with Treelite's exact reason; scikit-learn vs skiln parity is
  still checked for every estimator by ``test_source_vs_skiln``.
- Treelite gets the input scikit-learn's own ``predict`` sees: ``DecisionTree*``,
  ``RandomForest*``, ``ExtraTrees*`` and ``GradientBoosting*`` convert X to float32
  before comparing it with their float64 thresholds; ``HistGradientBoosting*`` keeps
  float64.
- Inputs: the adversarial fuzzer's rows, plus ``t +- 1e-12``, ``nextafter(t, +-inf)``,
  ``t`` and the float32 neighbours of every split threshold ``t``, plus NaN on every
  feature, restricted to rows scikit-learn accepts.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

import lightgbm as lgb
import numpy as np
import pytest
import xgboost as xgb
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import skiln
from skiln.frontends import trees
from skiln.ir.diagnostics import DiagnosticCode
from skiln.verify.fuzz import generate, in_domain, threshold_values, tree_splits

treelite = pytest.importorskip("treelite")
pytest.importorskip("treelite.sklearn")

ATOL = RTOL = 1e-7
FLOAT32_INPUT = {
    "DecisionTreeRegressor",
    "DecisionTreeClassifier",
    "RandomForestRegressor",
    "RandomForestClassifier",
    "ExtraTreesRegressor",
    "ExtraTreesClassifier",
    "GradientBoostingRegressor",
    "GradientBoostingClassifier",
}


def three_way_blame(
    source_pred: Any, skiln_pred: Any, treelite_pred: Any, atol: float, rtol: float
) -> str:
    """Who is the odd one out on one row's outputs.

    ``"all_agree"``; ``"skiln_bug"`` (source == treelite != skiln); ``"treelite_bug"``
    (source == skiln != treelite); ``"all_disagree"`` when the source agrees with neither.
    """

    def same(a: Any, b: Any) -> bool:
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return a.shape == b.shape and bool(np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True))

    src_skiln, src_tl = same(source_pred, skiln_pred), same(source_pred, treelite_pred)
    if src_skiln and src_tl:
        return "all_agree"
    if src_tl:
        return "skiln_bug"
    if src_skiln:
        return "treelite_bug"
    return "all_disagree"


def test_three_way_blame_outcomes() -> None:
    assert three_way_blame([1.0, np.nan], [1.0, np.nan], [1.0, np.nan], 0, 0) == "all_agree"
    assert three_way_blame([1.0], [2.0], [1.0], 1e-7, 1e-7) == "skiln_bug"
    assert three_way_blame([1.0], [1.0], [2.0], 1e-7, 1e-7) == "treelite_bug"
    assert three_way_blame([1.0], [2.0], [3.0], 1e-7, 1e-7) == "all_disagree"
    assert three_way_blame([1.0], [2.0], [2.0], 1e-7, 1e-7) == "all_disagree"
    assert three_way_blame([1.0], [1.0 + 1e-9], [1.0], 1e-7, 1e-7) == "all_agree"


# ----------------------------------------------------------------------------- data


def _data(nan: bool, task: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 4)) * [1.0, 3.0, 0.5, 10.0]
    signal = 2 * X[:, 0] + np.sin(X[:, 1]) - 0.3 * X[:, 2]
    if nan:
        X[rng.random(len(X)) < 0.2, 0] = np.nan
        signal = np.where(np.isnan(X[:, 0]), 4.0, signal)
    if task == "reg":
        return X, signal
    if task == "bin":
        return X, (signal > 0).astype(int)
    return X, np.digitize(signal, [-1.0, 1.0])


CASES: dict[str, tuple[Callable[[], Any], bool, str]] = {
    "dt_reg": (lambda: DecisionTreeRegressor(max_depth=6, random_state=0), True, "reg"),
    "dt_bin": (lambda: DecisionTreeClassifier(max_depth=6, random_state=0), True, "bin"),
    "dt_multi": (lambda: DecisionTreeClassifier(max_depth=6, random_state=0), True, "multi"),
    "rf_reg": (lambda: RandomForestRegressor(8, max_depth=6, random_state=0), True, "reg"),
    "rf_bin": (lambda: RandomForestClassifier(8, max_depth=6, random_state=0), True, "bin"),
    "rf_multi": (lambda: RandomForestClassifier(8, max_depth=6, random_state=0), True, "multi"),
    "et_reg": (lambda: ExtraTreesRegressor(8, max_depth=6, random_state=0), True, "reg"),
    "et_bin": (lambda: ExtraTreesClassifier(8, max_depth=6, random_state=0), True, "bin"),
    "gb_reg": (lambda: GradientBoostingRegressor(n_estimators=15, random_state=0), False, "reg"),
    "gb_bin": (lambda: GradientBoostingClassifier(n_estimators=15, random_state=0), False, "bin"),
    "gb_multi": (
        lambda: GradientBoostingClassifier(n_estimators=10, random_state=0),
        False,
        "multi",
    ),
    "hgb_reg": (lambda: HistGradientBoostingRegressor(max_iter=15, random_state=0), True, "reg"),
    "hgb_bin": (
        lambda: HistGradientBoostingClassifier(max_iter=15, random_state=0),
        True,
        "bin",
    ),
}  # GradientBoosting* cannot be fitted with NaN; NaN probes are outside its domain


def _fit(case: str) -> tuple[Any, np.ndarray]:
    make, nan, task = CASES[case]
    X, y = _data(nan, task)
    return make().fit(X, y), X


def _probe_rows(est: Any, X: np.ndarray) -> np.ndarray:
    """Fuzzer rows + threshold neighbourhoods + NaN per feature, inside sklearn's domain."""
    model = skiln.export(est, X[:100], verify="none")
    fuzz = generate(est, X[:100], model.manifest.input_schema).rows
    float32_input = type(est).__name__ in FLOAT32_INPUT
    extra = []
    for k, (_, feature, t) in enumerate(tree_splits(est)[:40]):
        for v in threshold_values(t, float32_input):
            row = X[k % 50].copy()
            row[feature] = v
            extra.append(row)
    for j in range(X.shape[1]):
        row = X[0].copy()
        row[j] = np.nan
        extra.append(row)
    rows = np.vstack([fuzz, np.array(extra)])
    run = est.predict_proba if hasattr(est, "predict_proba") else est.predict
    return rows[in_domain(run, rows)]


def _source(est: Any, X: np.ndarray) -> np.ndarray:
    out = est.predict_proba(X) if hasattr(est, "classes_") else est.predict(X)
    return np.asarray(out, dtype=np.float64).reshape(len(X), -1)


def _skiln(model: skiln.PortableModel, X: np.ndarray) -> np.ndarray:
    out = model.predict_proba(X) if model.manifest.task == "classification" else model.predict(X)
    return np.asarray(out, dtype=np.float64).reshape(len(X), -1)


def _treelite_model(est: Any) -> Any:
    try:
        return treelite.sklearn.import_model(est)
    except Exception as exc:  # Treelite's own error type for unsupported estimators
        pytest.skip(f"Treelite does not support {type(est).__name__} unmodified: {exc}")


def _treelite(tl: Any, est: Any, X: np.ndarray) -> np.ndarray:
    x = X.astype(np.float32) if type(est).__name__ in FLOAT32_INPUT else X.astype(np.float64)
    out = np.asarray(treelite.gtil.predict(tl, x), dtype=np.float64).reshape(len(X), -1)
    if hasattr(est, "classes_") and out.shape[1] == 1:  # binary: P(class 1)
        out = np.column_stack([1.0 - out[:, 0], out[:, 0]])
    return out


def _blames(src: np.ndarray, ours: np.ndarray, tl: np.ndarray) -> list[str]:
    return [three_way_blame(s, o, t, ATOL, RTOL) for s, o, t in zip(src, ours, tl, strict=True)]


# ----------------------------------------------------------------------------- oracle


@pytest.mark.parametrize("case", list(CASES))
def test_source_vs_skiln(case: str) -> None:
    est, X = _fit(case)
    model = skiln.export(est, X[:100])  # verify="adversarial" (the default) passes
    assert model.parity_report is not None and model.parity_report["fuzz_rows_checked"] > 0
    rows = _probe_rows(est, X)
    np.testing.assert_allclose(_skiln(model, rows), _source(est, rows), atol=ATOL, rtol=RTOL)
    if hasattr(est, "classes_"):
        assert (model.predict(rows) == est.predict(rows)).all()


@pytest.mark.parametrize("case", list(CASES))
def test_three_way(case: str) -> None:
    est, X = _fit(case)
    tl = _treelite_model(est)
    model = skiln.export(est, X[:100])
    rows = _probe_rows(est, X)
    assert np.isnan(rows).any() == CASES[case][1]  # NaN rows survive the domain filter
    blames = _blames(_source(est, rows), _skiln(model, rows), _treelite(tl, est, rows))
    assert set(blames) == {"all_agree"}, {b: blames.count(b) for b in set(blames)}


# ----------------------------------------------------------------------------- seeded bugs


@pytest.fixture
def seed_spec(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Callable[..., Any]], None]]:
    """Mutate every compiled ``TreeEnsembleSpec`` (a skiln bug planted in the export path)."""
    original = trees._Forest.spec

    def plant(mutate: Callable[..., Any]) -> None:
        monkeypatch.setattr(trees._Forest, "spec", lambda self: mutate(original(self)))

    yield plant


def _float32_thresholds(spec: Any) -> Any:
    return dataclasses.replace(
        spec, nodes_splits=spec.nodes_splits.astype(np.float32).astype(np.float64)
    )


def _flip_missing_on_feature_0(spec: Any) -> Any:
    flags = spec.nodes_missing_value_tracks_true.copy()
    on0 = spec.nodes_featureids == 0
    flags[on0] = 1 - flags[on0]
    return dataclasses.replace(spec, nodes_missing_value_tracks_true=flags)


def _caught_and_shrunk(est: Any, sample: np.ndarray) -> dict[str, Any]:
    assert skiln.check(est, sample, verify="sample").ok  # the sample alone misses the bug
    report = skiln.check(est, sample)  # verify="adversarial"
    (error,) = report.errors
    assert error.code is DiagnosticCode.PARITY_FAILURE
    assert "adversarial.predict" in error.message and "sample.predict" not in error.message
    cx = error.counterexample
    assert cx is not None and cx["batch"] == "adversarial"
    assert set(cx["row"]) == {"x0", "x1", "x2", "x3"}  # one full input row
    assert cx["trigger_columns"] == ["x0"]
    assert cx["first_failing_step"] == "<root> (RandomForestRegressor)"
    assert "first failing step: <root> (RandomForestRegressor)" in report.format()
    return cx


def _row(cx: dict[str, Any]) -> np.ndarray:
    return np.array([[float(cx["row"][f"x{j}"]) for j in range(4)]])


def _blame_row(est: Any, sample: np.ndarray, row: np.ndarray) -> str:
    buggy = skiln.export(est, sample, verify="none")
    tl = _treelite_model(est)
    return three_way_blame(
        _source(est, row)[0], _skiln(buggy, row)[0], _treelite(tl, est, row)[0], ATOL, RTOL
    )


def test_seeded_float32_threshold_cast_is_caught_shrunk_and_blamed(
    seed_spec: Callable[[Callable[..., Any]], None],
) -> None:
    est, X = _fit("rf_reg")
    t = np.array([t for _, _, t in tree_splits(est)])
    inexact = t.astype(np.float32).astype(np.float64) != t
    assert inexact.mean() > 0.5  # most thresholds are not float32-representable
    seed_spec(_float32_thresholds)
    sample = X[~np.isnan(X).any(axis=1)][:120]
    cx = _caught_and_shrunk(est, sample)
    row = _row(cx)
    # the counterexample sits on a split threshold of x0 (within float32 rounding)
    on_split = [s for _, f, s in tree_splits(est) if f == 0]
    assert min(abs(row[0, 0] - s) for s in on_split) < 1e-6
    assert _blame_row(est, sample, row) == "skiln_bug"


def test_seeded_wrong_missing_branch_is_caught_shrunk_and_blamed(
    seed_spec: Callable[[Callable[..., Any]], None],
) -> None:
    est, X = _fit("rf_reg")  # fitted with NaN in x0
    seed_spec(_flip_missing_on_feature_0)
    sample = X[~np.isnan(X).any(axis=1)][:120]  # no NaN in the sample
    cx = _caught_and_shrunk(est, sample)
    assert cx["row"]["x0"] == "nan"
    assert _blame_row(est, sample, _row(cx)) == "skiln_bug"


# ----------------------------------------------------------------------------- XGBoost / LightGBM

GBDT_CASES: dict[str, tuple[Callable[[], Any], str]] = {
    "xgb_reg": (lambda: xgb.XGBRegressor(n_estimators=15, max_depth=4), "reg"),
    "xgb_poisson": (lambda: xgb.XGBRegressor(objective="count:poisson", n_estimators=15), "count"),
    "xgb_bin": (lambda: xgb.XGBClassifier(n_estimators=15, max_depth=4), "bin"),
    "xgb_multi": (lambda: xgb.XGBClassifier(n_estimators=10, max_depth=4), "multi"),
    "lgbm_reg": (lambda: lgb.LGBMRegressor(n_estimators=15, num_leaves=15, verbose=-1), "reg"),
    "lgbm_zero_as_missing": (
        lambda: lgb.LGBMRegressor(n_estimators=15, zero_as_missing=True, verbose=-1),
        "reg",
    ),
    "lgbm_tweedie": (
        lambda: lgb.LGBMRegressor(objective="tweedie", n_estimators=15, verbose=-1),
        "count",
    ),
    "lgbm_bin": (lambda: lgb.LGBMClassifier(n_estimators=15, num_leaves=15, verbose=-1), "bin"),
    "lgbm_multi": (lambda: lgb.LGBMClassifier(n_estimators=10, num_leaves=15, verbose=-1), "multi"),
}
KNOWN_TREELITE_GAPS = {
    "lgbm_zero_as_missing": "Treelite 4.8 does not reproduce LightGBM's missing_type='Zero' "
    "routing (|x| <= 1e-35 and NaN to default_left); LightGBM and skiln agree on every row",
}
GBDT_TOL = {"xgb": 1e-5, "lgbm": 1e-6}  # XGBoost sums float32 leaves; Treelite softmax is float32


def _fit_gbdt(case: str) -> tuple[Any, np.ndarray]:
    make, task = GBDT_CASES[case]
    X, y = _data(True, "reg" if task == "count" else task, seed=1)
    X[::6, 2] = 0.0  # LightGBM zero handling
    if task == "count":
        y = np.round(np.exp(y / 3))
    return make().fit(X, y), X


def _gbdt_probe(est: Any, X: np.ndarray) -> np.ndarray:
    model = skiln.export(est, X[:100], verify="none")
    fuzz = generate(est, X[:100], model.manifest.input_schema).rows
    float32_input = type(est).__name__.startswith("XGB")
    extra = []
    for k, (_, feature, t) in enumerate(tree_splits(est)[:40]):
        for v in threshold_values(t, float32_input):
            row = X[k % 50].copy()
            row[feature] = v
            extra.append(row)
    for j in range(X.shape[1]):
        for v in (np.nan, 0.0, -0.0, 1e-36):
            row = X[0].copy()
            row[j] = v
            extra.append(row)
    rows = np.vstack([fuzz, np.array(extra)])
    run = est.predict_proba if hasattr(est, "predict_proba") else est.predict
    return rows[in_domain(run, rows)]


def _treelite_gbdt(est: Any) -> Any:
    try:
        if type(est).__name__.startswith("XGB"):
            return treelite.frontend.from_xgboost(est.get_booster())
        return treelite.frontend.from_lightgbm(est.booster_)
    except Exception as exc:  # Treelite's own error type for models it cannot read
        pytest.skip(f"Treelite does not support {type(est).__name__} unmodified: {exc}")


def _treelite_gbdt_predict(tl: Any, est: Any, X: np.ndarray) -> np.ndarray:
    xgboost = type(est).__name__.startswith("XGB")
    x = X.astype(np.float32) if xgboost else X.astype(np.float64)
    out = np.asarray(treelite.gtil.predict(tl, x), dtype=np.float64).reshape(len(X), -1)
    if hasattr(est, "classes_") and out.shape[1] == 1:
        out = np.column_stack([1.0 - out[:, 0], out[:, 0]])
    return out


@pytest.mark.parametrize("case", list(GBDT_CASES))
def test_gbdt_three_way(case: str) -> None:
    est, X = _fit_gbdt(case)
    tl = _treelite_gbdt(est)
    model = skiln.export(est, X[:100])  # verify="adversarial" passes
    rows = _gbdt_probe(est, X)
    assert np.isnan(rows).any()
    tol = GBDT_TOL[case.split("_")[0]]
    source, ours = _source(est, rows), _skiln(model, rows)
    theirs = _treelite_gbdt_predict(tl, est, rows)
    blames = [
        three_way_blame(s, o, t, tol, tol) for s, o, t in zip(source, ours, theirs, strict=True)
    ]
    counts = {b: blames.count(b) for b in set(blames)}
    print(f"\n[3-way] {case}: {len(rows)} rows {counts}")
    if case in KNOWN_TREELITE_GAPS:  # Treelite is the odd one out, never skiln
        assert set(blames) <= {"all_agree", "treelite_bug"}, (KNOWN_TREELITE_GAPS[case], counts)
        np.testing.assert_allclose(ours, source, rtol=tol, atol=tol)
    else:
        assert set(blames) == {"all_agree"}, counts
    if hasattr(est, "classes_"):
        assert (model.predict(rows) == est.predict(rows)).all()
