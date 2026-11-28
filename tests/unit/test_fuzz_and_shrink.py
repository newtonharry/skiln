"""Adversarial fuzzer, domain filtering, parity report, shrinker and step bisector.

Seeded bugs are planted in skiln's compiler (never in the fitted model) with
``monkeypatch``, so the verifier sees exactly what a real compiler bug would produce.
"""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    PowerTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeRegressor

import skiln
from skiln.frontends import sklearn_walker as walker
from skiln.ir.diagnostics import DiagnosticCode, Severity
from skiln.ir.graph import IRGraph
from skiln.ir.types import DType
from skiln.runtime.model import InputValidationError, PortableModel
from skiln.verify.fuzz import UNSEEN, generate, tree_splits

RNG = np.random.default_rng(7)
X = RNG.normal(size=(200, 3)) * [1.0, 10.0, 0.1] + [0.0, 5.0, -1.0]
Y = X @ [1.0, -0.2, 3.0]


def _schema(est: Any, sample: Any) -> Any:
    return skiln.export(est, sample, verify="none").manifest.input_schema


def _fuzz(est: Any, sample: Any) -> Any:
    return generate(est, sample, _schema(est, sample))


def _column(batch: Any, name: str) -> list[Any]:
    if isinstance(batch, pd.DataFrame):
        return list(batch[name])
    if isinstance(batch, pl.DataFrame):
        return batch[name].to_list()
    raise TypeError(type(batch))


# ============================================================================ fuzzer


def test_fuzzer_is_deterministic_bounded_and_covers_float_edges() -> None:
    est = LinearRegression().fit(X, Y)
    first, second = _fuzz(est, X), _fuzz(est, X)
    np.testing.assert_array_equal(first.rows, second.rows)  # NaN == NaN here
    assert first.kinds == second.kinds
    assert 40 <= first.n_rows <= 120
    col = first.rows[:, 0]
    assert np.isnan(col).any() and np.isposinf(col).any() and np.isneginf(col).any()
    assert ((col == 0) & np.signbit(col)).any() and ((col == 0) & ~np.signbit(col)).any()
    assert {X[:, 0].min(), X[:, 0].max(), 1e12, -1e12, 1e-12} <= set(col.tolist())
    assert col[np.isfinite(col)].max() > X[:, 0].max() + 5 * np.ptp(X[:, 0])  # far out of range
    assert np.isnan(first.rows).all(axis=1).any()  # an all-NaN row
    duplicates = [i for i, k in enumerate(first.kinds) if k == "duplicate"]
    assert len(duplicates) == 2
    np.testing.assert_array_equal(first.rows[duplicates[0]], first.rows[duplicates[1]])


def test_fuzzer_integer_bool_and_bounded_dtype_probes() -> None:
    df = pd.DataFrame(
        {
            "n": RNG.integers(5, 50, 100).astype(np.int64),
            "small": RNG.integers(-5, 5, 100).astype(np.int8),
            "flag": RNG.random(100) < 0.5,
            "flag2": RNG.random(100) < 0.5,
        }
    )
    est = StandardScaler().fit(df)
    fuzz = _fuzz(est, df)
    assert list(fuzz.rows.dtypes) == list(df.dtypes)
    n = set(_column(fuzz.rows, "n"))
    expected = {0, -1, 1, 2**31 - 1, -(2**31), 2**53 + 1, 2**63 - 1}
    assert expected | {int(df["n"].min()), int(df["n"].max())} <= n
    small = set(_column(fuzz.rows, "small"))
    assert {-128, 127, 0, -1, 1} <= small and all(-128 <= v <= 127 for v in small)
    kinds = set(fuzz.kinds)
    assert {"all_true", "all_false", "mixed_bool"} <= kinds
    rows = fuzz.rows[["flag", "flag2"]].to_numpy()
    assert rows.all(axis=1).any() and (~rows).all(axis=1).any() and (rows[:, 0] != rows[:, 1]).any()


@pytest.mark.parametrize("frame", ["pandas", "polars", "numpy"])
def test_fuzzer_string_probes_and_container_type(frame: str) -> None:
    states = np.array(["NSW", "VIC", "QLD"], dtype=object)[RNG.integers(0, 3, 120)]
    if frame == "numpy":
        sample: Any = states.reshape(-1, 1).astype(str)
        name = "x0"
    else:
        data = {"state": states, "km": RNG.gamma(2, 50, 120)}
        sample = pd.DataFrame(data) if frame == "pandas" else pl.DataFrame(data)
        name = "state"
    est = OneHotEncoder(handle_unknown="ignore").fit(sample)
    fuzz = _fuzz(est, sample)
    assert type(fuzz.rows) is type(sample)
    values = list(fuzz.rows[:, 0]) if frame == "numpy" else _column(fuzz.rows, name)
    assert {UNSEEN, "", "NSW", "VIC", "QLD"} <= set(v for v in values if isinstance(v, str))
    padded = [v for v in values if isinstance(v, str) and v != v.strip()]
    assert padded and all(v.startswith("  ") and v.endswith("\t") for v in padded)
    recased = [v for v in values if isinstance(v, str) and v.lower() in {"nsw", "vic", "qld"}]
    assert any(v not in {"NSW", "VIC", "QLD"} for v in recased)
    nulls = [v for v in values if v is None or (isinstance(v, float) and math.isnan(v))]
    if frame == "numpy":  # a fixed-width str array cannot hold a null
        assert not nulls and fuzz.rows.dtype.kind == "U"
    else:
        assert nulls and skiln.check(est, sample).ok


def test_fuzzer_white_box_probes_map_through_scalers() -> None:
    pipe = make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=4, random_state=0))
    pipe.fit(X, Y)
    fuzz = _fuzz(pipe, X)
    scaler, tree = pipe[0], pipe[-1]
    scaled = scaler.transform(fuzz.rows[[k == "threshold" for k in fuzz.kinds]])
    for _, feature, t in tree_splits(tree)[:3]:  # the busiest splits are probed on all sides
        z = scaled[:, feature]
        assert (np.abs(z - t) < 1e-9).any()
        assert ((z > t) & (z - t < 1e-6)).any() and ((z <= t) & (t - z < 1e-6)).any()
    assert "nan" in fuzz.kinds


def test_fuzzer_preprocessor_boundary_probes() -> None:
    df = pd.DataFrame(
        {
            "a": RNG.normal(size=300),
            "b": RNG.uniform(0, 10, 300),
            "c": RNG.uniform(1, 5, 300),
            "d": RNG.normal(size=300),
            "cat": np.array(["x"] * 280 + ["rare1"] * 10 + ["rare2"] * 10, dtype=object),
        }
    )
    ct = ColumnTransformer(
        [
            ("kb", KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="uniform"), ["a"]),
            ("sp", SplineTransformer(n_knots=4), ["b"]),
            ("pt", PowerTransformer(method="box-cox"), ["c"]),
            ("bz", Binarizer(threshold=0.25), ["d"]),
            ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=15), ["cat"]),
        ]
    ).fit(df)
    fuzz = _fuzz(ct, df)
    kinds = set(fuzz.kinds)
    assert {"bin_edge", "spline_knot", "power_domain", "binarizer_threshold", "category"} <= kinds
    edges = ct.named_transformers_["kb"].bin_edges_[0]
    a = np.array(_column(fuzz.rows, "a"), dtype=float)
    assert any((np.abs(a - e) <= 1e-11).any() for e in edges[1:-1])
    assert {"rare1", "rare2"} <= set(_column(fuzz.rows, "cat"))  # infrequent categories
    d = np.array(_column(fuzz.rows, "d"), dtype=float)
    assert (d == 0.25).any() and ((d > 0.25) & (d < 0.25 + 1e-11)).any()
    c = np.array(_column(fuzz.rows, "c"), dtype=float)
    assert ((c > 0) & (c < 1e-11)).any()  # Box-Cox near zero, inside its domain


# ============================================================================ domain filter


@pytest.mark.parametrize(
    "make",
    [
        lambda: LinearRegression().fit(X, Y),  # rejects NaN / inf
        lambda: make_pipeline(PowerTransformer(method="box-cox"), Ridge()).fit(np.abs(X) + 0.1, Y),
        lambda: LogisticRegression().fit(X, Y > 0),
    ],
)
def test_out_of_domain_rows_are_skipped_not_failed(make: Callable[[], Any]) -> None:
    est = make()
    sample = np.abs(X) + 0.1 if isinstance(est, Pipeline) else X
    model = skiln.export(est, sample)  # verify="adversarial"
    report = model.parity_report
    assert report is not None and report["passed"]
    assert report["fuzz_rows_skipped_domain"] > 0
    assert report["fuzz_rows_checked"] > 0
    assert report["fuzz_rows_generated"] == (
        report["fuzz_rows_checked"] + report["fuzz_rows_skipped_domain"]
    )


def test_unknown_categories_with_handle_unknown_error_are_out_of_domain() -> None:
    df = pd.DataFrame({"state": ["NSW", "VIC", "QLD"] * 30, "km": RNG.normal(size=90)})
    pipe = make_pipeline(
        ColumnTransformer(
            [("oh", OneHotEncoder(handle_unknown="error"), ["state"])], remainder="passthrough"
        ),
        Ridge(),
    ).fit(df, RNG.normal(size=90))
    report = skiln.check(pipe, df)
    assert report.ok, report.format()  # only the documented handle_unknown warning
    model = skiln.export(pipe, df)
    assert model.parity_report is not None
    assert model.parity_report["fuzz_rows_skipped_domain"] >= 3  # unseen, "", padded, ...


def test_compiled_model_failing_on_an_accepted_row_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    est = HistGradientBoostingRegressor(max_iter=5).fit(X, Y)  # accepts NaN
    original = PortableModel.predict

    def rejects_nan(self: PortableModel, data: Any) -> Any:
        if np.isnan(np.asarray(data, dtype=float)).any():
            raise InputValidationError("seeded: NaN rejected")
        return original(self, data)

    monkeypatch.setattr(PortableModel, "predict", rejects_nan)
    report = skiln.check(est, X)
    errors = [e for e in report.errors if "compiled model raised" in e.message]
    assert errors and all(e.code is DiagnosticCode.PARITY_FAILURE for e in errors)
    assert errors[0].counterexample is not None
    assert "nan" in errors[0].counterexample.values()


# ============================================================================ report


def test_parity_report_fields_by_mode() -> None:
    est = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, Y > 0)
    adversarial = skiln.export(est, X).parity_report
    assert adversarial is not None
    assert adversarial["mode"] == "adversarial" and adversarial["passed"]
    assert set(adversarial["batches"]) == {
        "sample", "single_row", "adversarial", "odd_batch_3", "odd_batch_7",
    }  # fmt: skip
    assert adversarial["batches"]["single_row"] == 1
    assert adversarial["rows_checked"] == sum(adversarial["batches"].values())
    assert adversarial["fuzz_rows_checked"] == adversarial["batches"]["adversarial"]
    for check in adversarial["checks"]:
        assert {"max_abs_error", "max_rel_error", "exact_match", "near_tie_rows"} <= set(check)
    labels = [c for c in adversarial["checks"] if c["name"].endswith(".predict")]
    assert all(c["exact_match"] for c in labels)

    sample = skiln.export(est, X, verify="sample").parity_report
    assert sample is not None and sample["mode"] == "sample"
    assert set(sample["batches"]) == {"sample", "single_row"}
    assert sample["fuzz_rows_generated"] == 0
    assert skiln.export(est, X, verify="none").parity_report is None


def test_near_tie_rows_are_reported_and_labels_still_checked() -> None:
    flip = np.random.default_rng(1).random(len(X)) < 0.2
    labels = np.array(["no", "yes"], dtype=object)[((Y > 0) ^ flip).astype(int)]
    est = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, labels)
    tied = est.predict_proba(X).max(axis=1) == 0.5
    assert tied.any()
    report = skiln.export(est, X).parity_report
    assert report is not None and report["passed"]
    sample_checks = {c["name"]: c for c in report["checks"]}
    assert sample_checks["sample.predict_proba"]["near_tie_rows"] == int(tied.sum())
    assert sample_checks["sample.predict"]["near_tie_rows"] == int(tied.sum())
    assert report["near_tie_rows"] >= int(tied.sum())


# ============================================================================ seeded bug 3


def _freight(n: int = 400) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "km": rng.gamma(2, 50, n),
            "weight": rng.normal(500, 100, n),
            "state": rng.choice(["NSW", "VIC", "QLD"], n).astype(object),
        }
    )
    df.loc[rng.random(n) < 0.1, "km"] = np.nan
    y = 0.5 * df["km"].fillna(100) + 0.01 * df["weight"] + 30 * (df["state"] == "NSW")
    return df, y


def _prep2(cols: Any) -> ColumnTransformer:
    oh_cols, num_cols = cols
    return ColumnTransformer(
        [
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), oh_cols),
            ("scale", StandardScaler(), num_cols),
        ]
    )


def _three_step(pandas_out: bool = True) -> tuple[Pipeline, pd.DataFrame]:
    df, y = _freight()
    prep1 = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), ["km", "weight"]),
            ("cat", SimpleImputer(strategy="most_frequent"), ["state"]),
        ],
        verbose_feature_names_out=False,
    )
    if pandas_out:
        prep1.set_output(transform="pandas")
        prep2 = _prep2((["state"], ["km", "weight"]))
    else:  # mixed object ndarray between the steps: select by position
        prep2 = _prep2(([2], [0, 1]))
    pipe = Pipeline([("prep1", prep1), ("prep2_buggy", prep2), ("est", Ridge())])
    return pipe.fit(df, y), df


def _strip_and_case_fold_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seeded bug: string category lookup ignores padding and case (scikit-learn does not)."""
    original = walker._encode_lookup

    def lookup(ctx: Any, column: Any, dtype: DType, keys: Any, values: Any, default: Any) -> Any:
        if dtype is DType.STRING:
            known = set(keys.tolist())
            extra = [
                (variant, value)
                for key, value in zip(keys, values, strict=True)
                for variant in {key.upper(), key.lower(), f"  {key}\t", f" {key} "}
                if variant not in known
            ]
            keys = np.array([*keys.tolist(), *(v for v, _ in extra)], dtype=object)
            values = np.concatenate([values, np.array([v for _, v in extra], dtype=values.dtype)])
        return original(ctx, column, dtype, keys, values, default)

    monkeypatch.setattr(walker, "_encode_lookup", lookup)


def _clipping_scaler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seeded bug: StandardScaler silently clips to mean +- 8 std before scaling."""
    original = walker._TRANSFORMERS["StandardScaler"]

    def clipped(est: Any, frame: Any, ctx: Any) -> Any:
        g = ctx.graph
        hi = walker._const(ctx, est.mean_ + 8 * est.scale_)
        lo = walker._const(ctx, est.mean_ - 8 * est.scale_)
        x = ctx.matrix(frame)
        x = g.op("Where", g.op("Greater", x, hi), hi, g.op("Where", g.op("Less", x, lo), lo, x))
        return original(est, ctx.block(x, frame.names, False), ctx)

    monkeypatch.setitem(walker._TRANSFORMERS, "StandardScaler", clipped)


SEEDED = {"strip": (_strip_and_case_fold_lookup, "state"), "numeric": (_clipping_scaler, "km")}


@pytest.mark.parametrize("bug", list(SEEDED))
def test_seeded_multi_step_bug_is_caught_bisected_and_shrunk(
    bug: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe, df = _three_step()
    assert skiln.check(pipe, df).ok  # the clean compiler passes verify="adversarial"
    plant, trigger = SEEDED[bug]
    plant(monkeypatch)
    assert skiln.check(pipe, df, verify="sample").ok  # the sample alone misses it
    report = skiln.check(pipe, df)
    (error,) = report.errors
    assert error.code is DiagnosticCode.PARITY_FAILURE and "adversarial" in error.message
    assert error.provenance is not None
    assert error.provenance.step_path == ("prep2_buggy",)
    assert error.provenance.estimator_type == "ColumnTransformer"
    cx = error.counterexample
    assert cx is not None
    assert cx["first_failing_step"] == "prep2_buggy (ColumnTransformer)"
    assert cx["trigger_columns"] == [trigger]
    assert set(cx["row"]) == {"km", "weight", "state"}
    assert cx["output"] == "predict" and cx["max_abs_error"] > 1e-3
    text = report.format()
    assert "first failing step: prep2_buggy (ColumnTransformer)" in text
    assert f'trigger columns: ["{trigger}"]' in text
    assert "1 row {" in text

    # the counterexample reproduces on its own: one row, buggy model vs scikit-learn
    row = pd.DataFrame({k: [v] for k, v in cx["row"].items()}).astype({"state": object})
    buggy = skiln.export(pipe, df, verify="none")
    assert abs(float(buggy.predict(row)[0]) - float(pipe.predict(row)[0])) > 1e-3
    assert float(pipe.predict(row)[0]) == pytest.approx(cx["expected"])
    assert float(buggy.predict(row)[0]) == pytest.approx(cx["actual"])


def test_bisection_inside_transformed_target_regressor(monkeypatch: pytest.MonkeyPatch) -> None:
    df, y = _freight()
    inner, _ = _three_step()
    ttr = TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)
    ttr.fit(df, y.clip(lower=0))
    _clipping_scaler(monkeypatch)
    (error,) = skiln.check(ttr, df).errors
    assert error.provenance is not None
    assert error.provenance.step_path == ("regressor", "prep2_buggy")
    assert error.counterexample is not None
    assert error.counterexample["trigger_columns"] == ["km"]


def test_shrinker_falls_back_when_steps_cannot_be_compiled_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prep1 outputs a mixed str/float ndarray: neither pipe[:1] nor prep2 alone compiles."""
    pipe, df = _three_step(pandas_out=False)
    assert skiln.check(pipe, df).ok
    _strip_and_case_fold_lookup(monkeypatch)
    (error,) = skiln.check(pipe, df).errors
    cx = error.counterexample
    assert cx is not None
    assert cx["first_failing_step"] is None
    assert "could not isolate one of the steps ['prep1', 'prep2_buggy']" in cx["bisection"]
    assert cx["trigger_columns"] == ["state"] and len(cx["row"]) == 3
    assert error.provenance is not None and error.provenance.step_path == ()


# ============================================================================ OOD + isolation


def test_export_never_imports_treelite() -> None:
    code = textwrap.dedent(
        """
        import sys
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        import skiln
        X = np.random.default_rng(0).normal(size=(80, 3))
        est = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, X[:, 0])
        model = skiln.export(est, X)
        assert model.parity_report["fuzz_rows_checked"] > 0
        print(sorted(m for m in sys.modules if m.split(".")[0] == "treelite"))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# ============================================================================ M1 cleanups


@pytest.mark.filterwarnings("ignore:Skipping features without any observed values")
def test_weighted_empty_branch_and_sibling_errors_are_collected() -> None:
    data = np.column_stack([X[:, :2], np.full(len(X), np.nan)])
    ct = ColumnTransformer(
        [("all_nan", SimpleImputer(), [2]), ("keep", StandardScaler(), [0, 1])],
        transformer_weights={"all_nan": 2.0, "keep": 0.5},
    ).fit(data)
    assert ct.transform(data).shape[1] == 2  # the all-NaN column is dropped
    assert skiln.check(ct, data).ok

    df = pd.DataFrame({"a": X[:, 0], "s": ["u", "v"] * 100})
    bad = ColumnTransformer(
        [
            ("weighted_strings", "passthrough", ["s"]),
            ("udf", FunctionTransformer(lambda v: v + 1), ["a"]),
        ]
    ).fit(df)
    bad.transformer_weights = {"weighted_strings": 2.0}  # strings reach the weight multiply
    codes = sorted(d.code for d in skiln.check(bad, df).errors)
    assert codes == [DiagnosticCode.UDF_REJECTED, DiagnosticCode.SCHEMA_ERROR]


@pytest.mark.parametrize("bound", [np.nan, True, np.bool_(False), "1.0", b"1.0", None])
def test_legalizer_rejects_non_numeric_clip_bounds(bound: Any) -> None:
    from skiln.backend.legalizer import legalize

    g = IRGraph()
    x = g.input("x", DType.FLOAT64, ("N", 1))
    g.output("y", g.op("Clip", x, min=bound, max=2.0))
    _, diagnostics = legalize(g, "onnx-strict")
    if bound is None:
        assert diagnostics == []
        return
    (diag,) = diagnostics
    assert diag.severity is Severity.ERROR and "Clip bound" in diag.message


@pytest.mark.parametrize("bound", ["0.5", b"0.5", np.str_("0.5"), 10**400])
def test_clip_bound_rejects_strings_and_overflow(bound: Any) -> None:
    ft = FunctionTransformer(np.clip, kw_args={"a_min": bound, "a_max": None}).fit(X)
    (error,) = skiln.check(ft, X, verify="none").errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "is not a number" in error.message


@pytest.mark.parametrize("missing", ["1.0", b"1.0", 10**400])
def test_missing_mask_rejects_strings_and_overflow(missing: Any) -> None:
    imputer = SimpleImputer().fit(X)
    imputer.missing_values = missing  # scikit-learn validates this at fit; probe the guard
    (error,) = skiln.check(imputer, X, verify="none").errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "cannot match numeric columns" in error.message
