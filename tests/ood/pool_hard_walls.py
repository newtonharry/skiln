"""OOD Pool 4: hard walls, and the escape hatches around them.

Six archetypes no single ONNX graph can hold. Each must fail closed under the tiers that
cannot express it (with the code and provenance of the step that blocks it) and pass
full adversarial parity under the tier that can:

1. a Polars ``map_elements`` Python UDF feeding a GBDT: ``SKL004``; ``split-auto`` keeps
   the UDF in Python and compiles the encoder + LightGBM model;
2. a Polars batch aggregate (``x - x.mean()``, ``.over()``): ``SKL003`` (the row output
   depends on the batch); ``split-auto`` runs it per batch in Python, exactly as the source;
3. raw pandas feature code + ``StandardScaler`` + estimator: ``SKL001``; ``split-auto``
   cuts after the pandas step;
4. ``skrub.TableVectorizer`` encoding a high-cardinality column with ``GapEncoder`` /
   ``MinHashEncoder``: ``SKL001`` naming the column and encoder; ``split-auto`` cuts
   after the vectorizer (``predict`` + ``predict_proba``);
5. unbounded string mutations (``str.slice``, ``str.replace_all``, ``str.strip_chars``
   keeping internal spaces, chains) plus locale date parsing (``%m/%d/%Y``,
   ``%d-%b-%Y``) and a non-UTC time zone: ``SKL005`` in ``onnx-strict`` (pointing at
   ``onnx-boundary``); ``onnx-boundary`` ships ``model.onnx`` + ``boundary.json``, passes
   adversarial parity and serves with zero forbidden imports in a fresh process;
6. null vs empty strings through the boundary: ``None`` and ``""`` never collide.

Probe rows leave the training distribution: nulls, empty and whitespace-only strings,
Unicode and emoji, regex metacharacters, invalid and leap-day dates, DST edges, values far
outside the training range.

Note on archetype 2: the plan text calls this ``SKL004``; skiln reports
``SKL003 BATCH_OP_REJECTED``, the code for "row output depends on other rows" (``SKL004``
is reserved for opaque Python callables). Both carry a ``split-auto`` hint.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from skiln import DiagnosticCode, PortableModel
from tests.ood.harness import (
    ATOL,
    RTOL,
    Builder,
    OodCase,
    print_result,
    run_case,
    serve_in_fresh_process,
)

pytestmark = pytest.mark.ood
WALLS = ("onnx-strict", "onnx-boundary")


class Stateless(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> Stateless:
        return self

    def __sklearn_is_fitted__(self) -> bool:  # stateless: Pipeline(...)[:k] may end here
        return True


def _split_shape(model: PortableModel, cut: int, suffix: list[str]) -> str:
    split = model.manifest.metadata["split"]
    assert split["cut"] == cut, split
    assert [s["name"] for s in split["suffix_steps"]] == suffix
    assert model.prefix is not None and model.manifest.target == "split-auto"
    card = split["scorecard"]
    return f"split-auto: cut {cut}, ONNX {card['steps_onnx']}/{card['steps_total']} steps"


# --------------------------------------------------------------------------- 1. UDF + GBDT


class UdfFeatures(Stateless):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            vowels=pl.col("name").map_elements(
                lambda s: float(sum(c in "aeiou" for c in s.lower())), return_dtype=pl.Float64
            ),
            log_amount=pl.col("amount").log1p(),
        ).select("vowels", "log_amount", "segment")


def _udf_data(n: int) -> pl.DataFrame:
    rng = np.random.default_rng(n)
    return pl.DataFrame(
        {
            "name": rng.choice(["alice", "BOB", "Eve", "oscar", "uma"], n),
            "amount": rng.gamma(2.0, 50.0, n),
            "segment": rng.choice(["a", "b", "c"], n),
        }
    )


def udf_gbdt() -> OodCase:
    df = _udf_data(300)
    y = (df["amount"] > 100).cast(pl.Int64).to_numpy() + (df["segment"] == "c").to_numpy()
    pipe = Pipeline(
        [
            ("udf", UdfFeatures()),
            (
                "ct",
                ColumnTransformer(
                    [("oe", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                      ["segment"])],
                    remainder="passthrough",
                ),
            ),
            ("model", lgb.LGBMClassifier(n_estimators=30, num_leaves=8, verbose=-1)),
        ]
    ).fit(df, y)  # fmt: skip
    probe = pl.DataFrame(
        {
            "name": ["", "AEIOUé", "zzz", "x" * 50],
            "amount": [0.0, 1e9, None, 3.5],
            "segment": ["a", "unseen", None, "c"],
        }
    )
    label = "Polars map_elements UDF -> OrdinalEncoder -> LGBMClassifier"
    return OodCase(
        4, label, pipe, probe, sample=df, target="split-auto",
        walls=WALLS, wall_code=DiagnosticCode.UDF_REJECTED, wall_step="udf",
    )  # fmt: skip


def test_polars_udf_then_gbdt() -> None:
    result = run_case(udf_gbdt())
    print_result(result, _split_shape(result.model, 1, ["ct", "model"]))


# --------------------------------------------------------------------------- 2. batch aggregate


class BatchFeatures(Stateless):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            centred=pl.col("x") - pl.col("x").mean(),
            group_share=pl.col("x") / pl.col("x").sum().over("g"),
            x=pl.col("x"),
        )


def batch_aggregate() -> OodCase:
    rng = np.random.default_rng(4)
    df = pl.DataFrame({"x": rng.gamma(2.0, 1.0, 200), "g": rng.choice(["p", "q", "r"], 200)})
    y = df["x"].to_numpy() * 3 + rng.normal(size=200)
    pipe = Pipeline([("batch", BatchFeatures()), ("sc", StandardScaler()), ("model", Ridge())]).fit(
        df, y
    )
    probe = pl.DataFrame({"x": [0.0, 1e6, 2.5, 7.0, 1e-9], "g": ["p", "p", "q", "zz", "r"]})
    label = "Polars x - x.mean(), x / x.sum().over(g) -> StandardScaler -> Ridge"
    return OodCase(
        4, label, pipe, probe, sample=df, target="split-auto",
        walls=WALLS, wall_code=DiagnosticCode.BATCH_OP_REJECTED, wall_step="batch",
    )  # fmt: skip


def test_polars_batch_aggregate_then_sklearn() -> None:
    result = run_case(batch_aggregate())
    print_result(result, _split_shape(result.model, 1, ["sc", "model"]))


# --------------------------------------------------------------------------- 3. raw pandas


class PandasRatios(Stateless):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["ratio"] = X["income"] / (X["debt"].abs() + 1.0)
        out["log_income"] = np.log1p(X["income"].clip(lower=0))
        out["age"] = X["age"]
        return out


def raw_pandas() -> OodCase:
    rng = np.random.default_rng(5)
    pdf = pd.DataFrame(
        {
            "income": rng.gamma(3.0, 2e4, 250),
            "debt": rng.normal(1e4, 5e3, 250),
            "age": rng.integers(18, 80, 250).astype(float),
        }
    )
    y = (pdf["income"] / 1e4 + rng.normal(size=250) > 6).astype(int)
    pipe = Pipeline(
        [
            ("pandas", PandasRatios()),
            ("sc", StandardScaler()),
            ("model", HistGradientBoostingClassifier(max_iter=30)),
        ]
    ).fit(pdf, y)
    probe = pd.DataFrame(
        {
            "income": [0.0, 1e9, -5.0, 3e4],
            "debt": [-1.0, 0.0, 1e7, np.nan],
            "age": [0, 200, 30, 45.0],
        }
    )
    label = "raw pandas transformer -> StandardScaler -> HistGradientBoostingClassifier"
    return OodCase(
        4, label, pipe, probe, sample=pdf, target="split-auto",
        walls=WALLS, wall_code=DiagnosticCode.UNSUPPORTED_ESTIMATOR, wall_step="pandas",
    )  # fmt: skip


def test_raw_pandas_transformer_scaler_estimator() -> None:
    result = run_case(raw_pandas())
    print_result(result, _split_shape(result.model, 1, ["sc", "model"]))


# --------------------------------------------------------------------------- 4. skrub text


def _tickets(n: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(n)
    words = ["refund", "late", "broken", "thanks", "invoice", "driver", "damaged", "quote"]
    notes = [
        " ".join(rng.choice(words, rng.integers(1, 5))) + f" #{rng.integers(0, 500)}"
        for _ in range(n)
    ]
    df = pd.DataFrame(
        {
            "notes": notes,
            "priority": rng.choice(["low", "high", "urgent"], n),
            "hours": rng.gamma(2.0, 3.0, n),
        }
    )
    y = np.array(["refund" in s for s in notes]).astype(int) + (df["priority"] == "urgent")
    return df, y.to_numpy() if hasattr(y, "to_numpy") else y


def skrub_text(encoder: Any) -> OodCase:
    df, y = _tickets(300)
    tv = skrub.TableVectorizer(high_cardinality=encoder, cardinality_threshold=20)
    pipe = make_pipeline(tv, HistGradientBoostingClassifier(max_iter=20)).fit(df, y)
    probe = pd.DataFrame(
        {
            "notes": ["", "refund refund refund", "ünseen \U0001f600 words", "late #9999"],
            "priority": ["low", "unseen", "urgent", "high"],
            "hours": [0.0, 1e6, np.nan, 2.0],
        }
    )
    label = f"skrub TableVectorizer({type(encoder).__name__}) -> HistGradientBoostingClassifier"
    return OodCase(
        4, label, pipe, probe, sample=df, target="split-auto",
        walls=WALLS, wall_code=DiagnosticCode.UNSUPPORTED_ESTIMATOR, wall_step="tablevectorizer",
        prep_parity=False,  # the prefix is all of pipe[:-1]: nothing left to compile alone
    )  # fmt: skip


@pytest.mark.parametrize("encoder", ["GapEncoder", "MinHashEncoder"])
def test_skrub_text_encoder_then_hgb(encoder: str) -> None:
    result = run_case(CASES[f"skrub_{encoder}"]())
    message = result.walls["onnx-strict"].errors[0].message
    assert "'notes'" in message and encoder in message
    print_result(result, _split_shape(result.model, 1, ["histgradientboostingclassifier"]))


# --------------------------------------------------------------------------- 5. boundary


class IngressFeatures(Stateless):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        code = (
            pl.col("suburb")
            .str.strip_chars()
            .str.to_lowercase()
            .str.replace_all(r"[\-./]+", " ")
            .str.slice(0, 6)
        )
        return df.select(
            code=code,
            tail=pl.col("ref").str.slice(-3),
            ref_digits=pl.col("ref").str.replace_all(r"[^0-9]", "", literal=False).str.len_chars(),
            padded=pl.col("suburb").str.strip_chars_end().str.len_chars().fill_null(-1),
            us_month=pl.col("us_date").str.strptime(pl.Date, "%m/%d/%Y", strict=False).dt.month(),
            eu_year=pl.col("eu_date").str.strptime(pl.Date, "%d-%b-%Y", strict=False).dt.year(),
            local_hour=pl.col("pickup").dt.convert_time_zone("Australia/Sydney").dt.hour(),
            local_weekday=pl.col("pickup").dt.convert_time_zone("Australia/Sydney").dt.weekday(),
            km=pl.col("km"),
        )


def _ingress_data(n: int) -> pl.DataFrame:
    rng = np.random.default_rng(n + 1)
    suburbs = ["  Surry-Hills ", "NEWTOWN", "st. kilda", "Bondi/Beach  ", "parramatta", "Glebe"]
    base = dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    pickups = [base + dt.timedelta(minutes=int(m)) for m in rng.integers(0, 525_600, n)]
    days = [base.date() + dt.timedelta(days=int(d)) for d in rng.integers(0, 3000, n)]
    return pl.DataFrame(
        {
            "suburb": rng.choice(suburbs, n),
            "ref": [f"REF-{rng.integers(0, 10**5):05d}x" for _ in range(n)],
            "us_date": [d.strftime("%m/%d/%Y") for d in days],
            "eu_date": [d.strftime("%d-%b-%Y") for d in days],
            "pickup": pickups,
            "km": rng.gamma(2.0, 5.0, n),
        }
    )


def _ingress_pipeline() -> tuple[Pipeline, pl.DataFrame]:
    df = _ingress_data(320)
    y = df["km"].to_numpy() * 2 + (df["suburb"].str.contains("NEW")).to_numpy() * 5
    pipe = Pipeline(
        [
            ("ingress", IngressFeatures()),
            (
                "ct",
                ColumnTransformer(
                    [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                      ["code", "tail"])],
                    remainder="passthrough",
                ),
            ),
            ("model", HistGradientBoostingRegressor(max_iter=40)),
        ]
    ).fit(df, y)  # fmt: skip
    return pipe, df


INGRESS_PROBE = pl.DataFrame(
    {
        "suburb": ["", None, "  ÄΣ \U0001f600--x ", "SURRY - HILLS", "  ", "a.b/c-d"],
        "ref": ["", None, "x", "REF-\U0001f60012", "123", "R$1(2)[3]"],
        "us_date": ["02/29/2020", "02/30/2021", "", None, "1/1/1", " 12/31/1999"],
        "eu_date": ["29-Feb-2020", "31-apr-2021", "01-JAN-1970", None, "1-Sept-2020", ""],
        "pickup": [
            dt.datetime(2020, 4, 4, 15, 30, tzinfo=dt.UTC),  # Sydney DST ends 03:00 local
            dt.datetime(2020, 10, 3, 16, 0, tzinfo=dt.UTC),  # Sydney DST starts
            None,
            dt.datetime(1969, 12, 31, 23, 59, tzinfo=dt.UTC),
            dt.datetime(2100, 3, 1, tzinfo=dt.UTC),
            dt.datetime(2020, 6, 1, tzinfo=dt.UTC),
        ],
        "km": [0.0, 1e6, None, 3.0, -1.0, 12.5],
    },
    schema_overrides={"pickup": pl.Datetime("us", "UTC")},
)


def ingress_boundary() -> OodCase:
    pipe, df = _ingress_pipeline()
    label = "str.strip/lower/replace_all/slice, %m/%d/%Y + %d-%b-%Y, Australia/Sydney -> HGB"
    return OodCase(
        4, label, pipe, INGRESS_PROBE, sample=df, target="onnx-boundary",
        walls=("onnx-strict",), wall_code=DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        wall_step="ingress",
    )  # fmt: skip


def test_unbounded_strings_locale_dates_and_time_zones_at_the_boundary(tmp_path: Path) -> None:
    case = ingress_boundary()
    result = run_case(case)
    strict, model = result.walls["onnx-strict"], result.model
    assert all(e.code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY for e in strict.errors)
    assert "target='onnx-boundary'" in (strict.errors[0].fix_hint or "")
    kinds = model.parity_report["fuzz_probe_kinds"]  # type: ignore[index]
    assert {"boundary_unicode", "boundary_date", "boundary_pattern"} <= set(kinds)
    steps = {(o.source, tuple(op["op"] for op in o.ops)) for o in model.boundary.outputs}
    assert ("suburb", ("strip_chars", "to_lowercase", "replace", "slice")) in steps
    assert ("pickup", ("convert_time_zone", "field")) in steps
    bundle = model.save(tmp_path / "boundary")
    assert sorted(p.name for p in bundle.iterdir()) == [
        "boundary.json", "manifest.json", "model.onnx", "parity_report.json",
    ]  # fmt: skip
    served, imported = serve_in_fresh_process(bundle, INGRESS_PROBE)
    np.testing.assert_allclose(served, case.pipe.predict(INGRESS_PROBE), atol=ATOL, rtol=RTOL)
    assert imported == []
    print_result(
        result,
        f"onnx-strict: {len(strict.errors)} x SKL005",
        f"onnx-boundary: {len(model.boundary.outputs)} boundary steps, fresh process imports []",
    )


# --------------------------------------------------------------------------- 6. null vs empty


class NullVsEmpty(Stateless):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            is_null=pl.col("note").is_null(),
            is_empty=(pl.col("note") == "").fill_null(False),
            blank=(pl.col("note").str.strip_chars() == "").fill_null(False),
            length=pl.col("note").str.len_chars().fill_null(-1),
            filled_len=pl.col("note").fill_null("<missing>").str.slice(0, 4).str.len_chars(),
            head_null=pl.col("note").str.head(1).is_null(),
            x=pl.col("x"),
        )


def null_vs_empty() -> OodCase:
    rng = np.random.default_rng(6)
    notes = rng.choice(np.array(["", None, " ", "ok", "\t", "fine thanks"], dtype=object), 240)
    df = pl.DataFrame({"note": notes.tolist(), "x": rng.normal(size=240)})
    y = np.array([0 if v is None else 1 if v == "" else 2 for v in notes])
    pipe = Pipeline(
        [("flags", NullVsEmpty()), ("model", HistGradientBoostingClassifier(max_iter=20))]
    ).fit(df, y)
    probe = pl.DataFrame({"note": [None, "", " ", " ", "x", None, ""], "x": [0.0] * 7})
    label = "is_null / == '' / len_chars / fill_null through the boundary"
    return OodCase(
        4, label, pipe, probe, sample=df, target="onnx-boundary",
        walls=("onnx-strict",), wall_code=DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        wall_step="flags",
    )  # fmt: skip


def test_null_and_empty_strings_stay_distinct_through_the_boundary() -> None:
    result = run_case(null_vs_empty())
    model, probe = result.model, result.case.probe
    assert model.predict(probe[:2]).tolist() == [0, 1]  # null and "" land in different classes
    transformed = model.boundary.run(model.graph_inputs(probe))
    lengths = transformed[
        next(
            o.name
            for o in model.boundary.outputs
            if o.ops[-1]["op"] == "len_chars" and len(o.ops) == 1
        )
    ]
    assert lengths[:2].tolist() == [-(2**63), 0]  # null stays null, "" has length 0
    print_result(result)


CASES: dict[str, Builder] = {
    "udf_gbdt": udf_gbdt,
    "batch_aggregate": batch_aggregate,
    "raw_pandas": raw_pandas,
    "skrub_GapEncoder": lambda: skrub_text(skrub.GapEncoder(n_components=4, random_state=0)),
    "skrub_MinHashEncoder": lambda: skrub_text(skrub.MinHashEncoder(n_components=6)),
    "ingress_boundary": ingress_boundary,
    "null_vs_empty": null_vs_empty,
}
