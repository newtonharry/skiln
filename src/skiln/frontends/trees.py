"""One extractor for every scikit-learn tree model -> ``ai.onnx.ml:5`` ``TreeEnsemble``.

Exactness rules (each one is pinned by a test):

- ``DecisionTree*``, ``RandomForest*``, ``ExtraTrees*`` and ``GradientBoosting*`` cast X
  to float32 before comparing it with their float64 thresholds. The graph does the same
  (``Cast`` to float32 and back), so ``x = threshold +- 1e-12`` routes exactly like
  scikit-learn. ``HistGradientBoosting*`` compares float64 X with ``num_threshold``.
- NaN follows ``tree_.missing_go_to_left`` / predictor ``missing_go_to_left`` via
  ``nodes_missing_value_tracks_true`` on ``BRANCH_LEQ`` nodes (true = left child).
- An opset-5 leaf feeds exactly one target, so a K-target tree becomes K trees that share
  the structure (one per target).
- Forest averages are a SUM followed by a division by ``n_estimators``, the order
  scikit-learn uses, so tied class probabilities stay tied.
- Boosting baselines (``init_`` / ``_baseline_prediction``) are folded into the leaves of
  the first tree of each target: ``(baseline + tree_1) + tree_2 + ...`` is scikit-learn's
  own summation order.
- Labels follow each estimator's own rule: ``argmax(proba)`` for trees and forests,
  ``raw >= 0`` for binary ``GradientBoostingClassifier``, ``raw > 0`` for binary
  ``HistGradientBoostingClassifier``, ``argmax(raw)`` for multiclass boosting.
- float32 precision rounds each threshold down to the largest float32 ``<=`` it, which
  keeps ``x32 <= t`` exact for every float32 ``x``.

XGBoost and LightGBM are read directly from the fitted booster (never through Treelite):

- **XGBoost** (``save_raw("json")``, 2.x/3.x): ``x < t`` (``BRANCH_LT``) on float32 X
  against float32 thresholds, NaN follows ``default_left``, leaf values are float32.
  ``base_score`` (a vector in 3.x) is in output space and becomes a margin through the
  objective's link (logit, log or identity; multi-class margins are stored as is). Early
  stopping keeps the trees up to ``best_iteration``. Multi-quantile ``reg:quantileerror``
  predictions are sorted per row, as XGBoost sorts them (no quantile crossing).
  ``dart`` / ``gblinear`` boosters (and ``gbtree`` with dart dropout parameters),
  multi-output trees, a non-NaN ``missing`` and sparse input (XGBoost reads an absent
  entry as missing, the graph sees 0.0) are rejected.
- **XGBoost native categorical splits** (``enable_categorical=True``, one-hot and
  partition splits) become ``BRANCH_MEMBER`` nodes: the node's ``categories`` go right
  (the true branch), every other value left, NaN by ``default_left``. A categorical
  value ``v`` is category ``int(float32(v))`` for ``0 <= v < 2**24`` and no category
  (left) otherwise, so the graph floors those columns and maps the rest to -1. String
  columns (pandas ``Categorical``, Polars ``Enum``) are recoded through the booster's
  fitted vocabulary (``cats``, XGBoost >= 3.0) and must be raw inputs: XGBoost raises on
  an unseen label, and so does the serving runtime (``ColumnSchema.categories``).
  Numeric category labels (recoded by label) are rejected.
- **LightGBM** (``dump_model()`` with the exact thresholds of ``model_to_string()``):
  ``x <= t`` (``BRANCH_LEQ``) on float64 X with float64 thresholds. LightGBM reads
  ``|x| <= 1e-35`` as 0.0, so thresholds within ``1e-35`` of zero move to just past it.
  ``missing_type`` is honoured per feature: ``NaN`` follows ``default_left``; ``None``
  sends NaN where 0 goes; ``Zero`` sends NaN and ``|x| <= 1e-35`` to ``default_left``
  (those values become NaN before the ensemble).
  ``boost_from_average`` is already folded into the first tree; binary ``sigmoid:k``
  scales the raw score. Categorical splits and linear trees are rejected.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from skiln.frontends.frame import (
    ColMeta,
    Context,
    Frame,
    Head,
    Regression,
    Unsupported,
    label_head,
)
from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.graph import LEQ, LT, MEMBER, TreeEnsembleSpec, Value
from skiln.ir.types import STRING_NULL, DType

TREE_MODELS = frozenset(
    {
        "DecisionTreeRegressor",
        "DecisionTreeClassifier",
        "ExtraTreeRegressor",
        "ExtraTreeClassifier",
        "RandomForestRegressor",
        "RandomForestClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "HistGradientBoostingRegressor",
        "HistGradientBoostingClassifier",
    }
)
_FLOAT32_INPUT = TREE_MODELS - {"HistGradientBoostingRegressor", "HistGradientBoostingClassifier"}
XGB_MODELS = frozenset({"XGBRegressor", "XGBClassifier"})
LGBM_MODELS = frozenset({"LGBMRegressor", "LGBMClassifier"})
LGBM_ZERO = float(np.float32(1e-35))
"""LightGBM's ``kZeroThreshold`` (a float literal widened to double)."""


class _Forest:
    """Accumulates trees in ``TreeEnsembleSpec`` layout."""

    def __init__(self, n_targets: int, dtype: DType, mode: int = LEQ) -> None:
        self.n_targets = n_targets
        self.mode = mode
        self.np_dtype = np.float32 if dtype is DType.FLOAT32 else np.float64
        self.n_nodes = 0
        self.n_leaves = 0
        self.parts: dict[str, list[np.ndarray[Any, Any]]] = {}
        self.roots: list[int] = []

    def _push(self, **arrays: Any) -> None:
        for key, arr in arrays.items():
            self.parts.setdefault(key, []).append(np.asarray(arr))

    def add(
        self,
        *,
        left: np.ndarray[Any, Any],
        right: np.ndarray[Any, Any],
        is_leaf: np.ndarray[Any, Any],
        feature: np.ndarray[Any, Any],
        threshold: np.ndarray[Any, Any],
        missing_left: np.ndarray[Any, Any],
        leaf_value: np.ndarray[Any, Any],
        target: int,
        right_sets: Mapping[int, list[int]] | None = None,
    ) -> None:
        """Add one tree in scikit-learn layout (node 0 is the root, children by index).

        ``right_sets`` maps categorical nodes to the category codes that take the right
        child (XGBoost's layout); every other value goes left and NaN follows
        ``missing_left``. They become ``MEMBER`` nodes whose true branch is the right child.
        """
        is_leaf = is_leaf.astype(bool)
        interior = np.flatnonzero(~is_leaf)
        leaves = np.flatnonzero(is_leaf)
        if not len(interior):  # a single-leaf tree: one node whose branches share the leaf
            self.roots.append(self.n_nodes)
            leaf = self.n_leaves
            self._push(
                featureids=[0], splits=[0.0], truenodeids=[leaf], trueleafs=[1],
                falsenodeids=[leaf], falseleafs=[1], missing=[0], modes=[self.mode],
                members=np.empty(0), targetids=[target], weights=[leaf_value[0]],
            )  # fmt: skip
            self.n_nodes += 1
            self.n_leaves += 1
            return
        node_id = np.full(len(is_leaf), -1, dtype=np.int64)
        node_id[interior] = self.n_nodes + np.arange(len(interior))
        leaf_id = np.full(len(is_leaf), -1, dtype=np.int64)
        leaf_id[leaves] = self.n_leaves + np.arange(len(leaves))
        sets = right_sets or {}
        nodes = interior.tolist()
        cat = np.array([i in sets for i in nodes], dtype=np.bool_)
        empty = np.array([i in sets and not sets[i] for i in nodes], dtype=np.bool_)
        lc, rc = left[interior].astype(np.int64), right[interior].astype(np.int64)
        tc, fc = np.where(cat, rc, lc), np.where(cat, lc, rc)
        missing = missing_left[interior].astype(np.int64)
        splits = _splits(threshold[interior], self.np_dtype, self.mode)
        members = [np.append(np.sort(sets[i]), np.nan) for i in nodes if sets.get(i)]
        self.roots.append(int(node_id[0]))
        self._push(
            featureids=feature[interior].astype(np.int64),
            # ONNX Runtime rejects an empty MEMBER set: an empty right set is x < -inf
            splits=np.where(cat, np.where(empty, -np.inf, 0.0), splits),
            modes=np.where(cat, np.where(empty, LT, MEMBER), self.mode),
            members=np.concatenate([np.empty(0), *members]),
            truenodeids=np.where(is_leaf[tc], leaf_id[tc], node_id[tc]),
            trueleafs=is_leaf[tc].astype(np.int64),
            falsenodeids=np.where(is_leaf[fc], leaf_id[fc], node_id[fc]),
            falseleafs=is_leaf[fc].astype(np.int64),
            missing=np.where(cat, 1 - missing, missing),
            targetids=np.full(len(leaves), target, dtype=np.int64),
            weights=leaf_value[leaves],
        )
        self.n_nodes += len(interior)
        self.n_leaves += len(leaves)

    def spec(self) -> TreeEnsembleSpec:
        cat = {k: np.concatenate(v) for k, v in self.parts.items()}
        members = cat["members"].astype(self.np_dtype)
        return TreeEnsembleSpec(
            n_targets=self.n_targets,
            tree_roots=np.asarray(self.roots, dtype=np.int64),
            nodes_featureids=cat["featureids"].astype(np.int64),
            nodes_modes=cat["modes"].astype(np.uint8),
            nodes_splits=cat["splits"].astype(self.np_dtype),
            nodes_truenodeids=cat["truenodeids"].astype(np.int64),
            nodes_trueleafs=cat["trueleafs"].astype(np.int64),
            nodes_falsenodeids=cat["falsenodeids"].astype(np.int64),
            nodes_falseleafs=cat["falseleafs"].astype(np.int64),
            nodes_missing_value_tracks_true=cat["missing"].astype(np.int64),
            leaf_targetids=cat["targetids"].astype(np.int64),
            leaf_weights=cat["weights"].astype(self.np_dtype),
            membership_values=members if len(members) else None,
        )


def _splits(
    threshold: np.ndarray[Any, Any], np_dtype: Any, mode: int = LEQ
) -> np.ndarray[Any, Any]:
    t = np.asarray(threshold, dtype=np.float64)
    if np_dtype is np.float64:
        return t
    with np.errstate(over="ignore"):
        t32 = t.astype(np.float32)
    if mode == LT:  # smallest float32 >= t, so that x32 < t32 exactly when x32 < t
        return np.where(t32.astype(np.float64) < t, np.nextafter(t32, np.float32(np.inf)), t32)
    # largest float32 <= t, so that x32 <= t32 exactly when x32 <= t
    return np.where(t32.astype(np.float64) > t, np.nextafter(t32, np.float32(-np.inf)), t32)


def _add_sklearn_tree(
    forest: _Forest, tree: Any, values: np.ndarray[Any, Any], targets: list[int]
) -> None:
    """Add a fitted ``tree_`` once per target; ``values[:, j]`` are the leaf values of target j."""
    left, right = tree.children_left, tree.children_right
    missing = getattr(tree, "missing_go_to_left", None)  # scikit-learn >= 1.3
    if missing is None:
        missing = np.zeros(len(left), dtype=np.int64)
    for j, target in enumerate(targets):
        forest.add(
            left=left,
            right=right,
            is_leaf=left == -1,
            feature=tree.feature,
            threshold=tree.threshold,
            missing_left=np.asarray(missing),
            leaf_value=values[:, j],
            target=target,
        )


def _proba_values(tree: Any, n_classes: int) -> np.ndarray[Any, Any]:
    """Per-node class probabilities exactly as ``DecisionTreeClassifier.predict_proba``."""
    proba = np.array(tree.value[:, 0, :n_classes], dtype=np.float64)
    normalizer = proba.sum(axis=1)[:, np.newaxis]
    normalizer[normalizer == 0.0] = 1.0
    return proba / normalizer


def _ensemble(ctx: Context, x: Value, forest: _Forest) -> Value:
    return ctx.graph.op("TreeEnsemble", x, spec=forest.spec())


def _reject_native_categories(est: Any) -> None:
    if getattr(est, "_preprocessor", None) is not None or (
        getattr(est, "is_categorical_", None) is not None and np.any(est.is_categorical_)
    ):
        raise Unsupported(
            f"{type(est).__name__} uses native categorical splits (bitsets)",
            "encode categories with OrdinalEncoder/OneHotEncoder before the model and fit "
            "with categorical_features=None",
        )


def compile_tree_model(est: Any, frame: Frame, ctx: Context) -> Head:
    name = type(est).__name__
    g = ctx.graph
    if name.startswith("HistGradientBoosting"):
        _reject_native_categories(est)
    x = ctx.matrix(frame)
    if name in _FLOAT32_INPUT and ctx.ftype is DType.FLOAT64:
        x = g.op("Cast", g.op("Cast", x, to=DType.FLOAT32.value), to=DType.FLOAT64.value)
    if name.startswith("HistGradientBoosting"):
        return _hist_gradient_boosting(est, x, ctx)
    if name.startswith("GradientBoosting"):
        return _gradient_boosting(est, x, ctx)
    trees = [est] if not hasattr(est, "estimators_") else list(est.estimators_)
    n_outputs = int(est.n_outputs_)
    is_classifier = name.endswith("Classifier")
    if is_classifier and n_outputs != 1:
        raise Unsupported(f"multi-output {name} is not supported", "fit one model per output")
    n_targets = len(est.classes_) if is_classifier else n_outputs
    forest = _Forest(n_targets, ctx.ftype)
    for tree_est in trees:
        tree = tree_est.tree_
        if is_classifier:
            values = _proba_values(tree, n_targets)
        else:
            values = np.asarray(tree.value[:, :, 0], dtype=np.float64)
        _add_sklearn_tree(forest, tree, values, list(range(n_targets)))
    raw = _ensemble(ctx, x, forest)
    if len(trees) > 1:  # forests: sum, then divide (scikit-learn's order)
        raw = g.op("Div", raw, g.scalar(float(len(trees)), ctx.ftype))
    if not is_classifier:
        return Regression(raw, squeeze=n_outputs == 1)
    index = g.op("ArgMax", raw, axis=1, keepdims=0)
    return label_head(ctx, index, raw, est.classes_)


def _gradient_boosting(est: Any, x: Value, ctx: Context) -> Head:
    g = ctx.graph
    init = est.init_
    if not (isinstance(init, str) and init == "zero") and type(init).__name__ not in (
        "DummyRegressor",
        "DummyClassifier",
    ):
        raise Unsupported(
            f"GradientBoosting init={type(init).__name__} depends on X",
            "use the default init (a constant prior) or init='zero'",
        )
    if getattr(init, "strategy", None) == "stratified":
        raise Unsupported(
            "GradientBoosting init=DummyClassifier(strategy='stratified') is random",
            "use the default init (a constant prior) or init='zero'",
        )
    probe = np.zeros((1, int(est.n_features_in_)), dtype=np.float32)
    baseline = np.asarray(est._raw_predict_init(probe), dtype=np.float64)[0]  # constant prior
    stages = est.estimators_  # (n_stages, K) DecisionTreeRegressor
    k = stages.shape[1]
    forest = _Forest(k, ctx.ftype)
    lr = float(est.learning_rate)
    for s in range(stages.shape[0]):
        for j in range(k):
            tree = stages[s, j].tree_
            values = lr * np.asarray(tree.value[:, 0, 0], dtype=np.float64)
            if s == 0:
                values = baseline[j] + values
            _add_sklearn_tree(forest, tree, values[:, None], [j])
    raw = _ensemble(ctx, x, forest)
    if not hasattr(est, "classes_"):
        return Regression(raw, squeeze=True)
    loss = type(est._loss).__name__
    if k == 1:
        scaled = g.op("Mul", raw, g.scalar(2.0, ctx.ftype)) if loss == "ExponentialLoss" else raw
        if loss not in ("HalfBinomialLoss", "ExponentialLoss"):
            raise Unsupported(f"GradientBoostingClassifier loss {loss} is not supported")
        index = g.op("Cast", g.op("GreaterOrEqual", raw, g.scalar(0.0, ctx.ftype)), to="int64")
        return _binary_head(ctx, scaled, g.op("Squeeze", index, axes=[1]), est.classes_)
    index = g.op("ArgMax", raw, axis=1, keepdims=0)
    return label_head(ctx, index, g.op("Softmax", raw, axis=1), est.classes_)


def _binary_head(ctx: Context, raw: Value, index: Value, classes: Any) -> Head:
    """``[1 - p, p]`` with ``p = sigmoid(raw)``, as scikit-learn's binomial losses."""
    g = ctx.graph
    p = g.op("Sigmoid", raw)
    proba = g.op("Concat", g.op("Sub", g.scalar(1.0, ctx.ftype), p), p, axis=1)
    return label_head(ctx, index, proba, classes)


def _hist_gradient_boosting(est: Any, x: Value, ctx: Context) -> Head:
    g = ctx.graph
    baseline = np.asarray(est._baseline_prediction, dtype=np.float64).reshape(-1)
    k = int(est.n_trees_per_iteration_)
    forest = _Forest(k, ctx.ftype)
    for i, iteration in enumerate(est._predictors):
        for j, predictor in enumerate(iteration):
            nodes = predictor.nodes
            if np.any(nodes["is_categorical"]):
                raise Unsupported("HistGradientBoosting categorical split nodes are not supported")
            values = np.asarray(nodes["value"], dtype=np.float64)
            if i == 0:
                values = baseline[j] + values
            forest.add(
                left=nodes["left"],
                right=nodes["right"],
                is_leaf=nodes["is_leaf"],
                feature=nodes["feature_idx"],
                threshold=nodes["num_threshold"],
                missing_left=nodes["missing_go_to_left"],
                leaf_value=values,
                target=j,
            )
    raw = _ensemble(ctx, x, forest)
    if not hasattr(est, "classes_"):
        link = type(est._loss.link).__name__
        if link == "LogLink":
            raw = g.op("Exp", raw)
        elif link != "IdentityLink":
            raise Unsupported(f"HistGradientBoostingRegressor link {link} is not supported")
        return Regression(raw, squeeze=True)
    if k == 1:
        index = g.op("Cast", g.op("Greater", raw, g.scalar(0.0, ctx.ftype)), to="int64")
        return _binary_head(ctx, raw, g.op("Squeeze", index, axes=[1]), est.classes_)
    index = g.op("ArgMax", raw, axis=1, keepdims=0)
    return label_head(ctx, index, g.op("Softmax", raw, axis=1), est.classes_)


# ============================================================================ XGBoost

_XGB_LINKS = {
    "reg:squarederror": "identity",
    "reg:absoluteerror": "identity",
    "reg:pseudohubererror": "identity",
    "reg:quantileerror": "identity",
    "reg:logistic": "logit",
    "binary:logistic": "logit",
    "reg:gamma": "log",
    "reg:tweedie": "log",
    "count:poisson": "log",
    "multi:softprob": "identity",
    "multi:softmax": "identity",
}
"""Objective -> how ``base_score`` (output space) becomes a margin."""


def is_gbdt(est: Any) -> bool:
    """An exact ``xgboost``/``lightgbm`` scikit-learn estimator class (not a subclass)."""
    import importlib

    name, module = type(est).__name__, type(est).__module__
    root = module.split(".")[0]
    if (root, name) not in {("xgboost", n) for n in XGB_MODELS} | {
        ("lightgbm", n) for n in LGBM_MODELS
    }:
        return False
    return getattr(importlib.import_module(root), name, None) is type(est)


def compile_gbdt(est: Any, frame: Frame, ctx: Context) -> Head:
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    name = type(est).__name__
    try:
        check_is_fitted(est)
    except NotFittedError as exc:
        raise Unsupported(f"{name} is not fitted", "fit the pipeline before exporting") from exc
    return _xgboost(est, frame, ctx) if name in XGB_MODELS else _lightgbm(est, frame, ctx)


def xgb_model(est: Any) -> dict[str, Any]:
    """The booster's JSON model, trimmed to the trees ``predict`` uses."""
    bst = est.get_booster()
    model = json.loads(bst.save_raw("json"))
    learner = model["learner"]
    booster = learner["gradient_booster"]
    # XGBoost 3.x saves a dart booster as plain gbtree (its JSON and config lose the drop
    # weights), so the estimator's own parameter decides.
    kind = est.get_xgb_params().get("booster") or booster.get("name")
    if kind != "gbtree" or booster.get("name") != "gbtree":
        raise Unsupported(
            f"XGBoost booster {kind!r} is not supported",
            "use booster='gbtree' (dart scales trees at prediction time, gblinear has none)",
        )
    # XGBoost 3.x also runs dart as booster="gbtree" plus dropout parameters
    dart = (
        json.loads(bst.save_config())["learner"]["gradient_booster"].get("dart_train_param") or {}
    )
    dropout = {k: float(dart[k]) for k in ("rate_drop", "skip_drop", "one_drop") if k in dart}
    if any(dropout.values()):
        set_ = ", ".join(f"{k}={v:g}" for k, v in dropout.items() if v)
        raise Unsupported(
            f"XGBoost dart dropout ({set_}) is not supported",
            "fit without rate_drop/skip_drop/one_drop (dart scales trees at prediction time)",
        )
    gbtree = booster["model"]
    trees, info = gbtree["trees"], gbtree["tree_info"]
    try:
        best = est.best_iteration  # set by early stopping; predict stops there
    except AttributeError:
        best = None
    if best is not None:
        indptr = gbtree["iteration_indptr"]
        stop = indptr[min(int(best) + 1, len(indptr) - 1)]
        trees, info = trees[:stop], info[:stop]
    return {"learner": learner, "trees": trees, "tree_info": info}


def _xgboost(est: Any, frame: Frame, ctx: Context) -> Head:
    g = ctx.graph
    if frame.sparse:
        raise Unsupported(
            "XGBoost receives a SciPy sparse matrix here and reads every absent entry as "
            "missing, not 0.0; the ONNX graph is dense and cannot reproduce that",
            "make the preprocessing output dense and refit: ColumnTransformer("
            "sparse_threshold=0), OneHotEncoder(sparse_output=False), SplineTransformer("
            "sparse_output=False) or KBinsDiscretizer(encode='onehot-dense') "
            "(target='split-auto' does not help: XGBoost itself must see dense input)",
        )
    missing = est.missing
    if missing is not None and not (isinstance(missing, float | np.floating) and np.isnan(missing)):
        raise Unsupported(
            f"XGBoost missing={missing!r} treats that value as missing",
            "use the default missing=np.nan and encode missing values as NaN",
        )
    model = xgb_model(est)
    learner = model["learner"]
    objective = learner["objective"]["name"]
    link = _XGB_LINKS.get(objective)
    if link is None:
        raise Unsupported(
            f"XGBoost objective {objective!r} is not supported",
            f"use one of {sorted(_XGB_LINKS)}",
        )
    params = learner["learner_model_param"]
    n_class, n_target = int(params["num_class"]), int(params.get("num_target", "1"))
    k = max(n_class, n_target, 1)
    base = np.asarray(
        [float(np.float32(v)) for v in params["base_score"].strip("[]").split(",")],
        dtype=np.float64,
    )
    base = np.broadcast_to(base, (k,)) if len(base) == 1 else base
    with np.errstate(divide="ignore"):
        if link == "identity":
            margin = base
        elif link == "logit":
            margin = np.log(base / (1 - base))
        else:
            margin = np.log(base)
    forest = _Forest(k, ctx.ftype, mode=LT)
    for tree, target in zip(model["trees"], model["tree_info"], strict=True):
        if int(tree["tree_param"].get("size_leaf_vector", "1")) > 1:
            raise Unsupported(
                "XGBoost multi-output trees (multi_strategy='multi_output_tree') are not supported",
                "use multi_strategy='one_output_per_tree'",
            )
        left = np.asarray(tree["left_children"], dtype=np.int64)
        values = np.asarray(tree["split_conditions"], dtype=np.float32).astype(np.float64)
        forest.add(
            left=left,
            right=np.asarray(tree["right_children"], dtype=np.int64),
            is_leaf=left == -1,
            feature=np.asarray(tree["split_indices"], dtype=np.int64),
            threshold=values,
            missing_left=np.asarray(tree["default_left"], dtype=np.int64),
            leaf_value=values,
            target=int(target),
            right_sets=xgb_category_sets(tree),
        )
    if not forest.roots:
        raise Unsupported("XGBoost model has no trees")
    categorical = [t == "c" for t in learner.get("feature_types") or []]
    if any(categorical) and len(categorical) != frame.width:
        raise Unsupported(
            f"XGBoost was fitted on {len(categorical)} features but receives {frame.width}"
        )
    vocabularies = xgb_vocabularies(model)  # also rejects numeric category labels
    if any(d is DType.STRING for d in frame.dtypes):
        frame = _xgb_string_codes(frame, ctx, categorical, vocabularies)
    x = ctx.matrix(frame)
    if ctx.ftype is DType.FLOAT64:  # XGBoost compares float32 X with float32 thresholds
        x = g.op("Cast", g.op("Cast", x, to=DType.FLOAT32.value), to=DType.FLOAT64.value)
    if any(categorical):
        x = _xgb_category_index(ctx, x, categorical)
    raw = g.op("TreeEnsemble", x, spec=forest.spec())
    raw = g.op("Add", raw, g.const(margin.astype(np.float64).astype(_np(ctx.ftype))))
    if not hasattr(est, "classes_"):
        if link == "logit":
            raw = g.op("Sigmoid", raw)
        elif link == "log":
            raw = g.op("Exp", raw)
        if objective == "reg:quantileerror" and k > 1:  # XGBoost sorts quantiles per row
            raw = g.op("SortRows", raw)
        return Regression(raw, squeeze=k == 1)
    if objective == "binary:logistic":
        p = g.op("Sigmoid", raw)
        index = g.op("Cast", g.op("Greater", p, g.scalar(0.5, ctx.ftype)), to="int64")
        proba = g.op("Concat", g.op("Sub", g.scalar(1.0, ctx.ftype), p), p, axis=1)
        return label_head(ctx, g.op("Squeeze", index, axes=[1]), proba, est.classes_)
    if not objective.startswith("multi:"):
        raise Unsupported(f"XGBClassifier objective {objective!r} is not supported")
    proba = g.op("Softmax", raw, axis=1)
    return label_head(ctx, g.op("ArgMax", proba, axis=1, keepdims=0), proba, est.classes_)


def _np(dtype: DType) -> Any:
    return np.float32 if dtype is DType.FLOAT32 else np.float64


XGB_MAX_CATEGORY = 2**24
"""XGBoost reads a categorical value ``v`` as category ``int(v)`` when ``0 <= v < 2**24``
(after the float32 cast); any other non-NaN value is no category and goes left."""


def xgb_category_sets(tree: dict[str, Any]) -> dict[int, list[int]]:
    """Per categorical split node (``split_type == 1``), the category codes that go right."""
    split_type = np.asarray(tree.get("split_type", []), dtype=np.int64)
    sets = {
        int(node): [int(c) for c in tree["categories"][start : start + size]]
        for node, start, size in zip(
            tree.get("categories_nodes", []),
            tree.get("categories_segments", []),
            tree.get("categories_sizes", []),
            strict=True,
        )
    }
    if set(np.flatnonzero(split_type == 1).tolist()) != set(sets):
        raise Unsupported("XGBoost categorical split nodes do not match their category sets")
    return sets


def xgb_vocabularies(model: dict[str, Any]) -> list[list[str] | None]:
    """Per feature, the string categories the booster was fitted on (code = position), or
    ``None`` for a feature without a string vocabulary (``cats.enc``, XGBoost >= 3.0)."""
    cats = model["learner"]["gradient_booster"]["model"].get("cats") or {}
    out: list[list[str] | None] = []
    for j, entry in enumerate(cats.get("enc", [])):
        offsets, values = entry.get("offsets", []), entry.get("values", [])
        if "offsets" not in entry and values:
            raise Unsupported(
                f"XGBoost feature {j} was fitted on numeric category labels (e.g. a pandas "
                "Categorical of numbers), which XGBoost recodes by label",
                "use string categories, or integer codes in a float column with "
                "feature_types=['c', ...]",
            )
        raw = bytes(v & 0xFF for v in values)
        out.append([raw[a:b].decode("utf-8") for a, b in itertools.pairwise(offsets)] or None)
    return out


def _raw_string_source(meta: ColMeta | None) -> str | None:
    """The raw input column a string column is, unchanged (``None`` if it is derived)."""
    ingress = None if meta is None or meta.fold is not None else meta.ingress
    return ingress.source if ingress is not None and not ingress.ops else None


def _xgb_string_codes(
    frame: Frame, ctx: Context, categorical: list[bool], vocabularies: list[list[str] | None]
) -> Frame:
    """String categorical columns as XGBoost's float codes (null: NaN). XGBoost raises on a
    label outside its fitted categories, so those columns get a strict vocabulary at the
    serving boundary (``ColumnSchema.categories``)."""
    g = ctx.graph
    parts = []
    for j, (dtype, meta) in enumerate(zip(frame.dtypes, frame.metas, strict=True)):
        column = ctx.select(frame, [j])
        if dtype is not DType.STRING or not (categorical and categorical[j]):
            parts.append(column)  # a string here reaches ctx.matrix, which rejects it
            continue
        source = _raw_string_source(meta)
        vocab = vocabularies[j] if j < len(vocabularies) else None
        if vocab is None or source is None:
            raise Unsupported(
                f"XGBoost categorical column {frame.names[j]!r} "
                + ("has no fitted vocabulary in the booster (XGBoost < 3.0)" if vocab is None
                   else "is not a raw input column, so its fitted categories cannot be "
                   "enforced at the serving boundary"),
                "pass the categorical column to the model unchanged (pandas Categorical or "
                "Polars Enum) with XGBoost >= 3.0, or encode it (OrdinalEncoder) and fit with "
                "feature_types=['c', ...]",
            )  # fmt: skip
        if STRING_NULL in vocab:
            raise Unsupported(
                f"category {STRING_NULL!r} is skiln's reserved null token",
                "rename that category before fitting",
                DiagnosticCode.SCHEMA_ERROR,
            )
        ctx.require_categories(source, tuple(vocab))
        codes = g.op(
            "LabelEncoder",
            column.blocks[0].value,
            keys=np.array(vocab, dtype=object),
            values=np.arange(len(vocab), dtype=np.float64),
            default=math.nan,
        )
        if ctx.ftype is not DType.FLOAT64:
            codes = g.op("Cast", codes, to=ctx.ftype.value)
        parts.append(ctx.block(codes, [frame.names[j]], True))
    return Frame.concat(parts)


def _xgb_category_index(ctx: Context, x: Value, categorical: list[bool]) -> Value:
    """Categorical columns of float32-valued ``x`` as XGBoost reads them: ``floor(v)`` for
    ``0 <= v < 2**24``, NaN kept (``default_left``), anything else -1 (no category: left).
    ONNX Runtime may truncate an input to match a member, so only whole numbers reach it."""
    g = ctx.graph
    cols = g.const(np.array(categorical, dtype=bool))
    outside = g.op(
        "Or",
        g.op("Less", x, g.scalar(0.0, ctx.ftype)),
        g.op("GreaterOrEqual", x, g.scalar(float(XGB_MAX_CATEGORY), ctx.ftype)),
    )
    index = g.op("Where", outside, g.scalar(-1.0, ctx.ftype), g.op("Floor", x))
    return g.op("Where", cols, index, x)


# ============================================================================ LightGBM


def lgbm_model(est: Any) -> dict[str, Any]:
    """``dump_model()`` with the exact split thresholds of ``model_to_string()``.

    The JSON dump writes +-inf as +-1e+300 (a NaN-only split's ``threshold=inf`` would
    send +inf and values above 1e300 down the NaN branch); the text model keeps every
    threshold verbatim (``%.17g``, ``inf``).
    """
    booster = est.booster_
    model = dict(booster.dump_model())
    text = booster.model_to_string().split("\nend of trees")[0]
    blocks = text.split("\nTree=")[1:]
    for info, block in zip(model["tree_info"], blocks, strict=True):
        line = next((s for s in block.splitlines() if s.startswith("threshold=")), "threshold=")
        exact = [float(v) for v in line.removeprefix("threshold=").split()]
        stack = [info["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_value" in node:
                continue
            if node["decision_type"] == "<=":
                node["threshold"] = exact[int(node["split_index"])]
            stack += [node["left_child"], node["right_child"]]
    return model


def lgbm_threshold(t: float) -> float:
    """The ``x <= t`` threshold that routes like LightGBM, which reads ``|x| <= 1e-35`` as
    0.0 before comparing (``-1e-35`` goes right of ``t = -1e-35``): thresholds in
    ``[-1e-35, 0)`` become just below ``-1e-35``, those in ``[0, 1e-35]`` become ``1e-35``.
    """
    if -LGBM_ZERO <= t < 0.0:
        return float(np.nextafter(-LGBM_ZERO, -np.inf))
    if 0.0 <= t <= LGBM_ZERO:
        return LGBM_ZERO
    return t


def _lgbm_nodes(node: dict[str, Any], out: list[dict[str, Any]]) -> int:
    """Flatten a dumped tree depth-first; returns this node's index in ``out``."""
    index = len(out)
    out.append(node)
    if "leaf_value" not in node:
        node["_left"] = _lgbm_nodes(node["left_child"], out)
        node["_right"] = _lgbm_nodes(node["right_child"], out)
    return index


def _lightgbm(est: Any, frame: Frame, ctx: Context) -> Head:
    g = ctx.graph
    model = lgbm_model(est)
    objective, *args = str(model["objective"]).split()
    options = dict(a.split(":", 1) for a in args if ":" in a)
    identity = {"regression", "regression_l1", "huber", "fair", "quantile", "mape"}
    exp_link = {"poisson", "gamma", "tweedie"}
    if objective not in identity | exp_link | {"binary", "multiclass"}:
        raise Unsupported(
            f"LightGBM objective {objective!r} is not supported",
            f"use one of {sorted(identity | exp_link | {'binary', 'multiclass'})}",
        )
    k = int(model["num_tree_per_iteration"])
    forest = _Forest(k, ctx.ftype, mode=LEQ)
    zero_features: set[int] = set()
    types_by_feature: dict[int, set[str]] = {}
    n_trees = 0
    for i, info in enumerate(model["tree_info"]):
        nodes: list[dict[str, Any]] = []
        _lgbm_nodes(info["tree_structure"], nodes)
        is_leaf = np.array(["leaf_value" in n for n in nodes])
        if any("leaf_coeff" in n for n in nodes):
            raise Unsupported(
                "LightGBM linear trees are not supported", "fit with linear_tree=False"
            )
        feature = np.zeros(len(nodes), dtype=np.int64)
        threshold = np.zeros(len(nodes), dtype=np.float64)
        missing_left = np.zeros(len(nodes), dtype=np.int64)
        left = np.full(len(nodes), -1, dtype=np.int64)
        right = np.full(len(nodes), -1, dtype=np.int64)
        values = np.zeros(len(nodes), dtype=np.float64)
        for j, n in enumerate(nodes):
            if is_leaf[j]:
                values[j] = float(n["leaf_value"])
                continue
            if n["decision_type"] != "<=":
                raise Unsupported(
                    "LightGBM categorical splits are not supported",
                    "encode categories (OneHotEncoder/OrdinalEncoder) and fit without "
                    "categorical_feature",
                )
            f, t, kind = int(n["split_feature"]), float(n["threshold"]), n["missing_type"]
            if kind != "Zero":  # with "Zero", |x| <= 1e-35 is missing (below)
                t = lgbm_threshold(t)
            feature[j], threshold[j] = f, t
            left[j], right[j] = n["_left"], n["_right"]
            types_by_feature.setdefault(f, set()).add(kind)
            if kind == "None":  # NaN is read as 0.0
                missing_left[j] = int(t >= 0.0)
            elif kind in ("NaN", "Zero"):
                missing_left[j] = int(bool(n["default_left"]))
                if kind == "Zero":
                    zero_features.add(f)
            else:
                raise Unsupported(f"LightGBM missing_type {kind!r} is not supported")
        forest.add(
            left=left,
            right=right,
            is_leaf=is_leaf,
            feature=feature,
            threshold=threshold,
            missing_left=missing_left,
            leaf_value=values,
            target=i % k,
        )
        n_trees += 1
    mixed = sorted(f for f, kinds in types_by_feature.items() if "Zero" in kinds and len(kinds) > 1)
    if mixed:
        raise Unsupported(
            f"LightGBM features {mixed} mix missing_type 'Zero' with other missing types",
            "fit with zero_as_missing=False",
        )
    if not n_trees:
        raise Unsupported("LightGBM model has no trees")
    x = ctx.matrix(frame)
    if zero_features:  # LightGBM's IsZero: |x| <= 1e-35 (and NaN) take default_left
        width = int(x.shape[1]) if isinstance(x.shape[1], int) else 0
        cols = np.zeros(width, dtype=bool)
        cols[sorted(zero_features)] = True
        near_zero = g.op("LessOrEqual", g.op("Abs", x), g.scalar(LGBM_ZERO, ctx.ftype))
        x = g.op("Where", g.op("And", near_zero, g.const(cols)), g.scalar(math.nan, ctx.ftype), x)
    raw = g.op("TreeEnsemble", x, spec=forest.spec())
    if model.get("average_output"):
        raw = g.op("Div", raw, g.scalar(float(n_trees // k), ctx.ftype))
    if not hasattr(est, "classes_"):
        if objective in exp_link:
            raw = g.op("Exp", raw)
        return Regression(raw, squeeze=True)
    if objective == "binary":
        sigma = float(options.get("sigmoid", 1.0))
        p = g.op("Sigmoid", g.op("Mul", raw, g.scalar(sigma, ctx.ftype)))
        proba = g.op("Concat", g.op("Sub", g.scalar(1.0, ctx.ftype), p), p, axis=1)
        return label_head(ctx, g.op("ArgMax", proba, axis=1, keepdims=0), proba, est.classes_)
    if objective != "multiclass":
        raise Unsupported(f"LGBMClassifier objective {objective!r} is not supported")
    proba = g.op("Softmax", raw, axis=1)
    return label_head(ctx, g.op("ArgMax", proba, axis=1, keepdims=0), proba, est.classes_)
