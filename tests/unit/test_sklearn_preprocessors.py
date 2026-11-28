"""scikit-learn preprocessors and containers compile to graphs that match ``transform``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
)

import skiln
from skiln.ir.diagnostics import DiagnosticCode, Severity
from skiln.ir.types import STRING_NULL
from tests.parity import assert_close, dense, exports

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")  # unknown categories etc.
RNG = np.random.default_rng(42)
X = RNG.normal(size=(200, 3)) * [1.0, 10.0, 0.1] + [0.0, 5.0, -1.0]
X_NAN = np.where(RNG.random(X.shape) < 0.15, np.nan, X)
# probes: training rows, rows far outside the training range, a NaN row
PROBE = np.vstack([X_NAN[:40], X[:20] * 25, np.full((1, 3), np.nan)])


def _cats(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "city": rng.choice(
                ["syd", "mel", "bne", "per", "hob"], n, p=[0.4, 0.3, 0.2, 0.07, 0.03]
            ),
            "size": rng.choice([1, 2, 3, 40], n, p=[0.5, 0.3, 0.15, 0.05]),
            "w": rng.choice([0.5, 1.5, np.nan], n),
            "flag": rng.choice(["y", "n"], n),
        }
    ).astype({"city": object, "flag": object})
    df.loc[::13, "city"] = np.nan
    return df


CATS = _cats(400, 0)
CAT_PROBE = pd.concat(
    [
        _cats(60, 1),
        pd.DataFrame(
            {
                "city": ["zzz", None, "hob"],
                "size": [99, 1, 40],
                "w": [7.0, np.nan, 0.5],
                "flag": ["y", "?", "n"],
            }
        ).astype({"city": object, "flag": object}),
    ],
    ignore_index=True,
)


# --------------------------------------------------------------------------- scalers


@pytest.mark.parametrize(
    "est",
    [
        StandardScaler(),
        StandardScaler(with_mean=False),
        StandardScaler(with_std=False),
        MinMaxScaler(),
        MinMaxScaler(feature_range=(-1, 2), clip=True),
        RobustScaler(),
        RobustScaler(with_centering=False, quantile_range=(10, 90)),
        MaxAbsScaler(),
    ],
    ids=repr,
)
def test_scalers_preserve_nan_and_extrapolate(est: object) -> None:
    exports(est.fit(X_NAN), PROBE)  # type: ignore[attr-defined]


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalizer_including_zero_rows(norm: str) -> None:
    probe = np.vstack([X[:20], np.zeros((1, 3)), -X[:5]])
    exports(Normalizer(norm=norm).fit(X), probe)


def test_binarizer_is_exact() -> None:
    model = exports(
        Binarizer(threshold=0.1).fit(X), np.vstack([X[:30], [[0.1, 0.1, 0.1]]]), exact=True
    )
    assert model.parity_report is not None


# --------------------------------------------------------------------------- imputers


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant"])
@pytest.mark.parametrize("add_indicator", [False, True])
def test_simple_imputer_numeric(strategy: str, add_indicator: bool) -> None:
    data = np.round(X_NAN, 1)
    data[:, 2] = np.nan  # all-missing column: dropped unless strategy="constant"
    imp = SimpleImputer(strategy=strategy, fill_value=-7.0, add_indicator=add_indicator).fit(data)
    probe = np.vstack([np.round(PROBE, 1), [[np.nan, 3.0, 1.0]]])
    model = exports(imp, probe)
    n_out = imp.transform(probe).shape[1]
    assert model.manifest.output_schema.shape == ("N", n_out)


def test_simple_imputer_custom_missing_value_and_keep_empty() -> None:
    data = np.where(X > 1, -1.0, X)
    data[:, 1] = -1.0
    imp = SimpleImputer(missing_values=-1.0, keep_empty_features=True, add_indicator=True).fit(data)
    exports(imp, np.vstack([data[:30], [[-1.0, -1.0, 2.0]]]))


@pytest.mark.parametrize("strategy", ["most_frequent", "constant"])
def test_simple_imputer_strings_feeding_an_encoder(strategy: str) -> None:
    pipe = make_pipeline(
        SimpleImputer(strategy=strategy, add_indicator=True),
        ColumnTransformer(
            [("enc", OneHotEncoder(handle_unknown="ignore"), [0, 1])], remainder="passthrough"
        ),
    ).fit(CATS[["city", "flag"]])
    exports(pipe, CAT_PROBE[["city", "flag"]], exact=True)


def test_missing_indicator_all_features() -> None:
    exports(MissingIndicator(features="all").fit(X_NAN), PROBE, exact=True)
    exports(MissingIndicator().fit(X_NAN[:, :2]), PROBE[:, :2], exact=True)


# --------------------------------------------------------------------------- encoders


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"handle_unknown": "ignore"},
        {"drop": "first", "handle_unknown": "ignore"},
        {"drop": "if_binary", "handle_unknown": "ignore"},
        {"drop": np.array(["mel", 2, 1.5, "n"], dtype=object), "handle_unknown": "ignore"},
        {"handle_unknown": "infrequent_if_exist", "min_frequency": 30},
        {"handle_unknown": "infrequent_if_exist", "max_categories": 3, "drop": "first"},
        {"handle_unknown": "warn", "min_frequency": 0.1},
        {"handle_unknown": "ignore", "min_frequency": 30},
    ],
    ids=lambda kw: ",".join(f"{k}={v!r}" for k, v in kw.items()) or "default",
)
def test_one_hot_encoder(kwargs: dict[str, object]) -> None:
    enc = OneHotEncoder(sparse_output=False, **kwargs).fit(CATS)
    probe = CATS.iloc[:60] if kwargs.get("handle_unknown", "error") == "error" else CAT_PROBE
    exports(enc, probe, exact=True)


def test_one_hot_infrequent_categories_are_bucketed() -> None:
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)
    enc.fit(CATS[["city"]])
    assert enc.infrequent_categories_[0].tolist() == ["hob", "per"]
    probe = pd.DataFrame({"city": ["hob", "per", "never-seen", "syd", np.nan]}, dtype=object)
    model = exports(enc, probe, exact=True)
    out = model.transform(probe)
    infrequent_col = list(enc.get_feature_names_out()).index("city_infrequent_sklearn")
    assert out[:3, infrequent_col].tolist() == [1.0, 1.0, 1.0]


def test_one_hot_error_mode_warns_about_unknowns() -> None:
    report = skiln.check(OneHotEncoder().fit(CATS), CATS.iloc[:20])
    assert report.ok
    assert any("handle_unknown='error'" in w.message for w in report.warnings)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"handle_unknown": "use_encoded_value", "unknown_value": -1},
        {
            "handle_unknown": "use_encoded_value",
            "unknown_value": np.nan,
            "encoded_missing_value": -2,
        },
        {"handle_unknown": "use_encoded_value", "unknown_value": 99, "min_frequency": 30},
        {"handle_unknown": "use_encoded_value", "unknown_value": -1, "max_categories": 2},
    ],
    ids=str,
)
def test_ordinal_encoder(kwargs: dict[str, object]) -> None:
    enc = OrdinalEncoder(**kwargs).fit(CATS)
    exports(enc, CAT_PROBE, exact=True)


# --------------------------------------------------------------------------- numeric features


@pytest.mark.parametrize(
    "est",
    [
        PolynomialFeatures(2),
        PolynomialFeatures(3, include_bias=False),
        PolynomialFeatures(3, interaction_only=True),
        PolynomialFeatures((2, 3)),
    ],
    ids=repr,
)
def test_polynomial_features(est: PolynomialFeatures) -> None:
    exports(est.fit(X), np.vstack([X[:30], PROBE[40:45]]))


@pytest.mark.parametrize(
    "est",
    [
        KBinsDiscretizer(
            5, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"
        ),
        KBinsDiscretizer(4, encode="onehot-dense", strategy="uniform"),
        KBinsDiscretizer(3, encode="onehot", strategy="kmeans"),
    ],
    ids=lambda e: e.encode,
)
def test_kbins_discretizer(est: KBinsDiscretizer) -> None:
    est.fit(X)
    edges = np.array([e[1] for e in est.bin_edges_])  # probe exactly on a bin edge
    exports(est, np.vstack([X[:50], X[:10] * 100, edges[None, :]]), exact=True)


@pytest.mark.parametrize("standardize", [True, False])
def test_power_transformer_yeo_johnson(standardize: bool) -> None:
    pt = PowerTransformer(standardize=standardize).fit(X_NAN)
    pt.lambdas_ = np.array([0.0, 2.0, pt.lambdas_[2]])  # exercise both special-case branches
    exports(pt, np.vstack([PROBE, [[-0.5, -3.0, 1e-12]]]))


@pytest.mark.parametrize("standardize", [True, False])
def test_power_transformer_box_cox(standardize: bool) -> None:
    pos = np.abs(X_NAN) + 0.05
    pt = PowerTransformer(method="box-cox", standardize=standardize).fit(pos)
    pt.lambdas_ = np.array([0.0, pt.lambdas_[1], pt.lambdas_[2]])
    exports(pt, np.vstack([pos[:40], [[1e-6, 1e3, np.nan]]]))


@pytest.mark.parametrize("extrapolation", ["constant", "linear", "continue", "periodic"])
@pytest.mark.parametrize("include_bias", [True, False])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_spline_transformer(extrapolation: str, include_bias: bool, degree: int) -> None:
    spl = SplineTransformer(
        n_knots=5, degree=degree, extrapolation=extrapolation, include_bias=include_bias
    ).fit(X)
    lo, hi = X.min(axis=0), X.max(axis=0)
    probe = np.vstack([X[:40], lo, hi, lo - 3 * (hi - lo), hi + 2.5 * (hi - lo), X[:5] * 7])
    exports(spl, probe)


def test_linear_spline_reproduces_sklearn_degree_bump_across_features() -> None:
    """scikit-learn bumps its `degree` loop variable for degree<=1 linear extrapolation.

    From the second feature on, transform uses xmin = t[2] instead of t[1], so values just
    above the fitted minimum are extrapolated. The graph must reproduce the fitted
    pipeline, quirk included.
    """
    data = np.tile(np.linspace(0.0, 4.0, 9)[:, None], (1, 2))
    spl = SplineTransformer(n_knots=5, degree=1, extrapolation="linear").fit(data)
    probe = np.array([[0.5, 0.5], [-1.0, -1.0], [3.5, 3.5], [5.0, 5.0]])
    out = spl.transform(probe)
    n = out.shape[1] // 2
    assert not np.allclose(out[:, :n], out[:, n:])  # identical columns, different outputs
    exports(spl, probe)


def test_spline_missing_values_become_zeros() -> None:
    spl = SplineTransformer(n_knots=4, handle_missing="zeros", extrapolation="linear").fit(X_NAN)
    exports(spl, PROBE)


def test_periodic_spline_is_bit_exact_with_scipy() -> None:
    """Trees split on 1-ulp differences of symmetric spline values (OOD bike sharing)."""
    hours = np.arange(24.0)[:, None]
    spl = SplineTransformer(n_knots=7, degree=3, extrapolation="periodic").fit(hours)
    model = skiln.export(spl, hours)
    np.testing.assert_array_equal(model.transform(hours), spl.transform(hours))
    assert isinstance(spl.bsplines_[0], BSpline)


# --------------------------------------------------------------------------- FunctionTransformer

FUNCS = [
    np.log, np.log1p, np.log2, np.log10, np.exp, np.expm1, np.sqrt, np.cbrt, np.abs, np.fabs,
    np.square, np.sin, np.cos, np.tan, np.arcsin, np.arccos, np.arctan, np.floor, np.ceil,
    np.rint, np.sign, np.negative, np.reciprocal, np.tanh,
]  # fmt: skip


@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_function_transformer_numpy_functions(func: object) -> None:
    data = np.array([[0.0, 0.5, -0.5], [0.25, 3.0, -0.999], [np.nan, 1.0, 10.0], [-2.5, 1e-9, 2.5]])
    ft = FunctionTransformer(func).fit(data)
    with np.errstate(all="ignore"):
        model = skiln.export(ft, data, rtol=1e-6)  # float32-only kernels: ~1e-7 relative
        assert_close(model.transform(data), ft.transform(data), rtol=1e-6)


def test_function_transformer_identity_and_clip() -> None:
    exports(FunctionTransformer().fit(X_NAN), PROBE)
    clip = FunctionTransformer(np.clip, kw_args={"a_min": -0.5, "a_max": 2.0}).fit(X_NAN)
    exports(clip, PROBE)
    inverse = FunctionTransformer(np.log1p, inverse_func=np.expm1).fit(np.abs(X))
    exports(inverse, np.abs(X[:20]))


def _add_one(x: np.ndarray) -> np.ndarray:
    return x + 1


@pytest.mark.parametrize("func", [lambda x: x + 1, np.exp2, _add_one])
def test_opaque_callables_are_rejected_with_a_fix_hint(func: object) -> None:
    pipe = Pipeline([("prep", ColumnTransformer([("fn", FunctionTransformer(func), [0])]))])
    pipe.fit(np.abs(X) + 1)
    report = skiln.check(pipe, np.abs(X) + 1)
    (error,) = report.errors
    assert error.code is DiagnosticCode.UDF_REJECTED
    assert error.provenance is not None
    assert error.provenance.step_path == ("prep", "fn")
    assert error.provenance.estimator_type == "FunctionTransformer"
    assert (
        error.fix_hint is not None and "Polars" in error.fix_hint and "np.log1p" in error.fix_hint
    )
    with pytest.raises(skiln.PortabilityError, match="SKL004"):
        skiln.export(pipe, np.abs(X) + 1)


# --------------------------------------------------------------------------- containers


def test_column_transformer_selectors_drop_passthrough_and_weights() -> None:
    df = CATS.assign(a=RNG.normal(size=len(CATS)), b=RNG.normal(size=len(CATS)))
    ct = ColumnTransformer(
        [
            ("by_name", StandardScaler(), ["a"]),
            ("by_callable", MinMaxScaler(), make_column_selector(pattern="^b$")),
            ("by_slice", OneHotEncoder(handle_unknown="ignore"), slice(0, 1)),
            (
                "by_mask",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                [False, False, False, True, False, False],
            ),
            ("dropped", "drop", ["size"]),
            ("empty", StandardScaler(), []),
            ("kept", "passthrough", ["w"]),
        ],
        remainder="drop",
        transformer_weights={"by_name": 2.0, "by_slice": 0.5},
    ).fit(df)
    probe = pd.concat([CAT_PROBE.assign(a=1.0, b=-3.0), df.iloc[:30]], ignore_index=True)
    exports(ct, probe)


@pytest.mark.parametrize("remainder", ["passthrough", "scaler"])
def test_column_transformer_remainder_and_int_columns(remainder: str) -> None:
    rest = StandardScaler() if remainder == "scaler" else "passthrough"
    ct = ColumnTransformer([("first", RobustScaler(), [2, 0])], remainder=rest).fit(X_NAN)
    exports(ct, PROBE)


def test_feature_union_with_weights_drop_and_passthrough() -> None:
    fu = FeatureUnion(
        [
            ("scaled", StandardScaler()),
            ("poly", PolynomialFeatures(2, include_bias=False)),
            ("gone", "drop"),
            ("raw", "passthrough"),
        ],
        transformer_weights={"poly": 0.1, "raw": 3.0},
    ).fit(X)
    exports(fu, np.vstack([X[:30], X[:3] * 10]))


def test_pipeline_passthrough_steps_and_transform_only_slices() -> None:
    pipe = Pipeline(
        [
            ("impute", SimpleImputer()),
            ("noop", "passthrough"),
            ("none", None),
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]
    ).fit(X_NAN, X[:, 0])
    exports(pipe, PROBE)
    prep = exports(pipe[:-1], PROBE)
    assert prep.manifest.task == "transform"


def test_unsupported_step_reports_its_path_and_siblings_are_checked() -> None:
    ct = ColumnTransformer(
        [
            ("pca", PCA(1), [0, 1]),
            ("ok", StandardScaler(), [2]),
            ("fn", FunctionTransformer(lambda x: x), [0]),
        ]
    )
    pipe = make_pipeline(ct, LinearRegression()).fit(X, X[:, 0])
    report = skiln.check(pipe, X)
    assert not report.ok
    found = {(d.code, d.provenance.step_path[-1]) for d in report.errors if d.provenance}
    assert found == {
        (DiagnosticCode.UNSUPPORTED_ESTIMATOR, "pca"),
        (DiagnosticCode.UDF_REJECTED, "fn"),
    }
    assert all(d.severity is Severity.ERROR for d in report.errors)
    assert "columntransformer > pca (PCA)" in report.format()


def test_string_output_columns_are_rejected_for_transform_exports() -> None:
    report = skiln.check(
        SimpleImputer(strategy="most_frequent").fit(CATS[["city"]]), CATS[["city"]]
    )
    assert [d.code for d in report.errors] == [DiagnosticCode.SCHEMA_ERROR]


def test_nested_column_transformer_errors_are_reported_once() -> None:
    inner = ColumnTransformer([("pca", PCA(1), [0, 1])], remainder="passthrough")
    outer = ColumnTransformer(
        [("inner", inner, [0, 1, 2]), ("fn", FunctionTransformer(np.exp2), [0])]
    )
    outer.fit(X)
    report = skiln.check(outer, X)
    paths = sorted(d.provenance.step_path for d in report.errors if d.provenance)
    assert paths == [("fn",), ("inner", "pca")]


# --------------------------------------------------------------------------- review regressions


@pytest.mark.parametrize(
    "est",
    [
        StandardScaler(),
        OneHotEncoder(),
        make_pipeline(StandardScaler(), LinearRegression()),
        ColumnTransformer([("s", StandardScaler(), [0])]),
        TransformedTargetRegressor(LinearRegression()),
        LogisticRegression(),
        RandomForestRegressor(),
        FeatureUnion([("s", StandardScaler())]),
    ],
    ids=lambda e: type(e).__name__,
)
def test_unfitted_estimators_are_reported_not_raised(est: object) -> None:
    report = skiln.check(est, X)
    (error,) = report.errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert "is not fitted" in error.message
    assert error.fix_hint == "fit the pipeline before exporting"
    with pytest.raises(skiln.PortabilityError, match="not fitted"):
        skiln.export(est, X)


@pytest.mark.parametrize(
    "est",
    [
        FunctionTransformer(np.log1p),
        Binarizer(threshold=0.5),
        Normalizer(),
        make_pipeline(FunctionTransformer(np.abs), Normalizer()),
    ],
    ids=lambda e: type(e).__name__,
)
def test_stateless_steps_export_without_fit(est: object) -> None:
    exports(est, np.abs(X) + 0.1)


def _all_nan(n: int) -> np.ndarray:
    return np.full((n, 2), np.nan)


@pytest.mark.parametrize(
    ("est", "sample"),
    [
        (ColumnTransformer([("d", "drop", [0, 1, 2])]).fit(X), X),
        (FeatureUnion([("d", "drop")]).fit(X), X),
        (SimpleImputer(keep_empty_features=False).fit(_all_nan(5)), _all_nan(5)),
        (
            OneHotEncoder(drop="first").fit(pd.DataFrame({"c": ["a"] * 4})),
            pd.DataFrame({"c": ["a"] * 4}),
        ),
    ],
    ids=["column_transformer_drop", "feature_union_drop", "imputer_all_empty", "onehot_drop"],
)
def test_zero_width_transforms_are_schema_errors(est: object, sample: object) -> None:
    assert dense(est.transform(sample)).shape[1] == 0  # type: ignore[attr-defined]
    report = skiln.check(est, sample)
    assert [d.code for d in report.errors] == [DiagnosticCode.SCHEMA_ERROR]
    assert "no columns" in report.errors[0].message
    with pytest.raises(skiln.PortabilityError, match="no columns"):
        skiln.export(est, sample)


def test_one_hot_drop_first_with_a_single_category_column_keeps_other_columns() -> None:
    df = pd.DataFrame({"one": ["a"] * 6, "two": ["x", "y", "x", "y", "y", "x"]})
    model = exports(OneHotEncoder(drop="first").fit(df), df, exact=True)
    assert model.manifest.output_schema.names == ("two_y",)


def test_simple_imputer_with_pandas_na_missing_values() -> None:
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, 2.0, 2.0, 5.0]})
    exports(SimpleImputer(missing_values=pd.NA).fit(df), df)
    exports(SimpleImputer(missing_values=pd.NA, add_indicator=True).fit(df), df)


def test_simple_imputer_non_numeric_missing_value_on_numbers_is_unsupported() -> None:
    imp = SimpleImputer().fit(X_NAN).set_params(missing_values="?")
    report = skiln.check(imp, X_NAN)
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "cannot match numeric columns" in report.errors[0].message


def test_simple_imputer_non_string_fill_for_a_string_column_is_unsupported() -> None:
    df = pd.DataFrame({"c": pd.Series(["a", np.nan, "b"], dtype=object)})
    imp = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True).fit(df)
    assert imp.transform(df)[1, 0] == 0  # scikit-learn keeps the int, not "0"
    report = skiln.check(imp, df)
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "non-string values [0]" in report.errors[0].message


@pytest.mark.parametrize("data", [[None, None, None, "a", "b"], [None] * 5])
def test_simple_imputer_with_a_none_statistic_keeps_the_column_and_fails_closed(
    data: list[str | None],
) -> None:
    import warnings

    import polars as pl

    df = pl.DataFrame({"s": data}, schema={"s": pl.String})
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),  # missing_values=np.nan
            ("ohe", OneHotEncoder(sparse_output=False)),
        ]
    ).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "Skipping features" warning: the column stays
        assert pipe[0].transform(df).shape == (5, 1)
    assert pipe[0].statistics_.tolist() == [None]
    report = skiln.check(pipe, df)
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "non-string values [None]" in report.errors[0].message


@pytest.mark.parametrize("bounds", [{"a_min": [0.0, 0.0, 0.0]}, {"a_max": np.ones((1, 3))}])
def test_clip_with_array_bounds_is_rejected(bounds: dict[str, object]) -> None:
    ft = FunctionTransformer(np.clip, kw_args={"a_min": -1.0, "a_max": 1.0, **bounds}).fit(X)
    report = skiln.check(ft, X)
    assert [d.code for d in report.errors] == [DiagnosticCode.UNSUPPORTED_ESTIMATOR]
    assert "is not a scalar" in report.errors[0].message


def test_clip_with_numpy_scalar_bounds_matches_numpy() -> None:
    ft = FunctionTransformer(np.clip, kw_args={"a_min": np.float32(-0.5), "a_max": np.array(2.0)})
    exports(ft.fit(X_NAN), PROBE)


@pytest.mark.parametrize("encoder", [OneHotEncoder(handle_unknown="ignore"), OrdinalEncoder()])
def test_none_and_nan_as_separate_categories_are_rejected(encoder: object) -> None:
    df = pd.DataFrame({"c": pd.Series(["a", None, np.nan, "b"], dtype=object)})
    encoder.fit(df)  # type: ignore[attr-defined]
    assert len(encoder.categories_[0]) == 4  # type: ignore[attr-defined]
    report = skiln.check(encoder, df)
    assert [d.code for d in report.errors] == [DiagnosticCode.SCHEMA_ERROR]
    assert "more than one missing-value category" in report.errors[0].message


@pytest.mark.parametrize("encoder", [OneHotEncoder(handle_unknown="ignore"), OrdinalEncoder()])
def test_null_token_as_a_training_category_is_rejected(encoder: object) -> None:
    df = pd.DataFrame({"c": pd.Series(["a", STRING_NULL, np.nan], dtype=object)})
    report = skiln.check(encoder.fit(df), df)  # type: ignore[attr-defined]
    assert [d.code for d in report.errors] == [DiagnosticCode.SCHEMA_ERROR]
    assert "reserved null token" in report.errors[0].message


def test_feature_union_reports_every_failing_branch() -> None:
    union = FeatureUnion(
        [
            ("pca", PCA(1)),
            ("ok", StandardScaler()),
            ("fn", FunctionTransformer(lambda x: x)),
        ]
    ).fit(X)
    report = skiln.check(union, X)
    found = {(d.code, d.provenance.step_path) for d in report.errors if d.provenance}
    assert found == {
        (DiagnosticCode.UNSUPPORTED_ESTIMATOR, ("pca",)),
        (DiagnosticCode.UDF_REJECTED, ("fn",)),
    }


def test_spline_error_extrapolation_warns_that_the_graph_does_not_raise() -> None:
    est = SplineTransformer(extrapolation="error").fit(X)
    report = skiln.check(est, X)
    assert report.ok
    assert any("extrapolation='error'" in d.message for d in report.warnings)
    exports(est, X)
