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
"""

from __future__ import annotations

from typing import Any

import numpy as np

from skiln.frontends.frame import Context, Frame, Head, Regression, Unsupported, label_head
from skiln.ir.graph import LEQ, TreeEnsembleSpec, Value
from skiln.ir.types import DType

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


class _Forest:
    """Accumulates trees in ``TreeEnsembleSpec`` layout."""

    def __init__(self, n_targets: int, dtype: DType) -> None:
        self.n_targets = n_targets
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
    ) -> None:
        """Add one tree in scikit-learn layout (node 0 is the root, children by index)."""
        is_leaf = is_leaf.astype(bool)
        interior = np.flatnonzero(~is_leaf)
        leaves = np.flatnonzero(is_leaf)
        if not len(interior):  # a single-leaf tree: one node whose branches share the leaf
            self.roots.append(self.n_nodes)
            leaf = self.n_leaves
            self._push(
                featureids=[0], splits=[0.0], truenodeids=[leaf], trueleafs=[1],
                falsenodeids=[leaf], falseleafs=[1], missing=[0],
                targetids=[target], weights=[leaf_value[0]],
            )  # fmt: skip
            self.n_nodes += 1
            self.n_leaves += 1
            return
        node_id = np.full(len(is_leaf), -1, dtype=np.int64)
        node_id[interior] = self.n_nodes + np.arange(len(interior))
        leaf_id = np.full(len(is_leaf), -1, dtype=np.int64)
        leaf_id[leaves] = self.n_leaves + np.arange(len(leaves))
        lc, rc = left[interior].astype(np.int64), right[interior].astype(np.int64)
        self.roots.append(int(node_id[0]))
        self._push(
            featureids=feature[interior].astype(np.int64),
            splits=_splits(threshold[interior], self.np_dtype),
            truenodeids=np.where(is_leaf[lc], leaf_id[lc], node_id[lc]),
            trueleafs=is_leaf[lc].astype(np.int64),
            falsenodeids=np.where(is_leaf[rc], leaf_id[rc], node_id[rc]),
            falseleafs=is_leaf[rc].astype(np.int64),
            missing=missing_left[interior].astype(np.int64),
            targetids=np.full(len(leaves), target, dtype=np.int64),
            weights=leaf_value[leaves],
        )
        self.n_nodes += len(interior)
        self.n_leaves += len(leaves)

    def spec(self) -> TreeEnsembleSpec:
        cat = {k: np.concatenate(v) for k, v in self.parts.items()}
        n = len(cat["featureids"])
        return TreeEnsembleSpec(
            n_targets=self.n_targets,
            tree_roots=np.asarray(self.roots, dtype=np.int64),
            nodes_featureids=cat["featureids"].astype(np.int64),
            nodes_modes=np.full(n, LEQ, dtype=np.uint8),
            nodes_splits=cat["splits"].astype(self.np_dtype),
            nodes_truenodeids=cat["truenodeids"].astype(np.int64),
            nodes_trueleafs=cat["trueleafs"].astype(np.int64),
            nodes_falsenodeids=cat["falsenodeids"].astype(np.int64),
            nodes_falseleafs=cat["falseleafs"].astype(np.int64),
            nodes_missing_value_tracks_true=cat["missing"].astype(np.int64),
            leaf_targetids=cat["targetids"].astype(np.int64),
            leaf_weights=cat["weights"].astype(self.np_dtype),
        )


def _splits(threshold: np.ndarray[Any, Any], np_dtype: Any) -> np.ndarray[Any, Any]:
    t = np.asarray(threshold, dtype=np.float64)
    if np_dtype is np.float64:
        return t
    with np.errstate(over="ignore"):
        t32 = t.astype(np.float32)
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
