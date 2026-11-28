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
import subprocess
import sys
import textwrap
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

import skiln
from skiln import DiagnosticCode, PortableModel
from tests.ood.conftest import ATOL, RTOL, compare

pytestmark = pytest.mark.ood
FORBIDDEN = {
    "sklearn", "polars", "pandas", "pyarrow", "onnx", "spox", "xgboost", "lightgbm", "skrub",
    "scipy", "treelite",
}  # fmt: skip
RNG = np.random.default_rng(2026)


def _report(name: str, lines: list[Any]) -> None:
    print(f"\n[OOD pool 4] {name}")
    for line in lines:
        print(f"  {line}")


class Stateless(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> Stateless:
        return self

    def __sklearn_is_fitted__(self) -> bool:  # stateless: Pipeline(...)[:k] may end here
        return True


def _fails_closed(
    pipe: Any, sample: Any, targets: tuple[str, ...], code: DiagnosticCode, step: str
) -> list[str]:
    out = []
    for target in targets:
        report = skiln.check(pipe, sample, target=target, verify="none")  # type: ignore[arg-type]
        assert not report.ok, f"{target} should fail closed"
        error = report.errors[0]
        assert error.code is code, error.format()
        assert error.provenance is not None and step in error.provenance.step_path
        assert "split-auto" in (error.fix_hint or "") or code is (
            DiagnosticCode.INGRESS_REQUIRES_BOUNDARY
        )
        with pytest.raises(skiln.PortabilityError):
            skiln.export(pipe, sample, target=target, verify="none")  # type: ignore[arg-type]
        out.append(f"{target}: {error.code.value} at {error.provenance.format()}")
    return out


def _passes(pipe: Any, sample: Any, probe: Any, target: str) -> tuple[PortableModel, list[Any]]:
    model = skiln.export(pipe, sample, target=target, verify="adversarial", atol=ATOL, rtol=RTOL)  # type: ignore[arg-type]
    report = model.parity_report
    assert report is not None and report["passed"] and report["mode"] == "adversarial"
    assert report["fuzz_rows_checked"] > 0 and report["fuzz_white_box_error"] is None
    batches = report["batches"]
    assert batches["single_row"] == 1 and batches.get("odd_batch_3") == 3
    is_classifier = hasattr(pipe, "classes_")
    results: list[Any] = [
        compare("predict", pipe.predict(probe), model.predict(probe), exact=is_classifier)
    ]
    if is_classifier:
        results.append(
            compare("predict_proba", pipe.predict_proba(probe), model.predict_proba(probe))
        )
    results.append(f"{target}: {report['rows_checked']} rows, {report['fuzz_rows_checked']} fuzzed")
    return model, results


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


def test_polars_udf_then_gbdt() -> None:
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
    lines = _fails_closed(
        pipe, df, ("onnx-strict", "onnx-boundary"), DiagnosticCode.UDF_REJECTED, "udf"
    )
    probe = pl.DataFrame(
        {
            "name": ["", "AEIOUé", "zzz", "x" * 50],
            "amount": [0.0, 1e9, None, 3.5],
            "segment": ["a", "unseen", None, "c"],
        }
    )
    model, results = _passes(pipe, df, probe, "split-auto")
    _report("Polars map_elements UDF -> OrdinalEncoder -> LGBMClassifier", [
        *lines, _split_shape(model, 1, ["ct", "model"]), *results,
    ])  # fmt: skip


# --------------------------------------------------------------------------- 2. batch aggregate


class BatchFeatures(Stateless):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            centred=pl.col("x") - pl.col("x").mean(),
            group_share=pl.col("x") / pl.col("x").sum().over("g"),
            x=pl.col("x"),
        )


def test_polars_batch_aggregate_then_sklearn() -> None:
    rng = np.random.default_rng(4)
    df = pl.DataFrame({"x": rng.gamma(2.0, 1.0, 200), "g": rng.choice(["p", "q", "r"], 200)})
    y = df["x"].to_numpy() * 3 + rng.normal(size=200)
    pipe = Pipeline([("batch", BatchFeatures()), ("sc", StandardScaler()), ("model", Ridge())]).fit(
        df, y
    )
    lines = _fails_closed(
        pipe, df, ("onnx-strict", "onnx-boundary"), DiagnosticCode.BATCH_OP_REJECTED, "batch"
    )
    probe = pl.DataFrame({"x": [0.0, 1e6, 2.5, 7.0, 1e-9], "g": ["p", "p", "q", "zz", "r"]})
    model, results = _passes(pipe, df, probe, "split-auto")
    _report("Polars x - x.mean(), x / x.sum().over(g) -> StandardScaler -> Ridge", [
        *lines, _split_shape(model, 1, ["sc", "model"]), *results,
    ])  # fmt: skip


# --------------------------------------------------------------------------- 3. raw pandas


class PandasRatios(Stateless):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["ratio"] = X["income"] / (X["debt"].abs() + 1.0)
        out["log_income"] = np.log1p(X["income"].clip(lower=0))
        out["age"] = X["age"]
        return out


def test_raw_pandas_transformer_scaler_estimator() -> None:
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
    lines = _fails_closed(
        pipe, pdf, ("onnx-strict", "onnx-boundary"), DiagnosticCode.UNSUPPORTED_ESTIMATOR, "pandas"
    )
    probe = pd.DataFrame(
        {
            "income": [0.0, 1e9, -5.0, 3e4],
            "debt": [-1.0, 0.0, 1e7, np.nan],
            "age": [0, 200, 30, 45.0],
        }
    )
    model, results = _passes(pipe, pdf, probe, "split-auto")
    _report("raw pandas transformer -> StandardScaler -> HistGradientBoostingClassifier", [
        *lines, _split_shape(model, 1, ["sc", "model"]), *results,
    ])  # fmt: skip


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


@pytest.mark.parametrize(
    "encoder",
    [skrub.GapEncoder(n_components=4, random_state=0), skrub.MinHashEncoder(n_components=6)],
    ids=["GapEncoder", "MinHashEncoder"],
)
def test_skrub_text_encoder_then_hgb(encoder: Any) -> None:
    df, y = _tickets(300)
    tv = skrub.TableVectorizer(high_cardinality=encoder, cardinality_threshold=20)
    pipe = make_pipeline(tv, HistGradientBoostingClassifier(max_iter=20)).fit(df, y)
    lines = _fails_closed(
        pipe,
        df,
        ("onnx-strict", "onnx-boundary"),
        DiagnosticCode.UNSUPPORTED_ESTIMATOR,
        "tablevectorizer",
    )
    report = skiln.check(pipe, df, target="onnx-strict", verify="none")
    assert "'notes'" in report.errors[0].message
    assert type(encoder).__name__ in report.errors[0].message
    probe = pd.DataFrame(
        {
            "notes": ["", "refund refund refund", "ünseen \U0001f600 words", "late #9999"],
            "priority": ["low", "unseen", "urgent", "high"],
            "hours": [0.0, 1e6, np.nan, 2.0],
        }
    )
    model, results = _passes(pipe, df, probe, "split-auto")
    _report(f"skrub TableVectorizer({type(encoder).__name__}) -> HistGradientBoostingClassifier", [
        *lines, _split_shape(model, 1, ["histgradientboostingclassifier"]), *results,
    ])  # fmt: skip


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


def test_unbounded_strings_locale_dates_and_time_zones_at_the_boundary(tmp_path: Path) -> None:
    pipe, df = _ingress_pipeline()
    strict = skiln.check(pipe, df, target="onnx-strict", verify="none")
    assert not strict.ok
    assert all(e.code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY for e in strict.errors)
    assert "target='onnx-boundary'" in (strict.errors[0].fix_hint or "")
    with pytest.raises(skiln.PortabilityError, match="SKL005"):
        skiln.export(pipe, df, target="onnx-strict", verify="none")
    model, results = _passes(pipe, df, INGRESS_PROBE, "onnx-boundary")
    kinds = model.parity_report["fuzz_probe_kinds"]  # type: ignore[index]
    assert {"boundary_unicode", "boundary_date", "boundary_pattern"} <= set(kinds)
    steps = {(o.source, tuple(op["op"] for op in o.ops)) for o in model.boundary.outputs}
    assert ("suburb", ("strip_chars", "to_lowercase", "replace", "slice")) in steps
    assert ("pickup", ("convert_time_zone", "field")) in steps
    bundle = model.save(tmp_path / "boundary")
    assert sorted(p.name for p in bundle.iterdir()) == [
        "boundary.json", "manifest.json", "model.onnx", "parity_report.json",
    ]  # fmt: skip
    expected = pipe.predict(INGRESS_PROBE)
    code = textwrap.dedent(
        f"""
        import datetime, json, sys, zoneinfo
        import numpy as np
        import skiln
        model = skiln.load({str(bundle)!r})
        probe = {{
            "suburb": np.array({INGRESS_PROBE["suburb"].to_list()!r}, dtype=object),
            "ref": np.array({INGRESS_PROBE["ref"].to_list()!r}, dtype=object),
            "us_date": np.array({INGRESS_PROBE["us_date"].to_list()!r}, dtype=object),
            "eu_date": np.array({INGRESS_PROBE["eu_date"].to_list()!r}, dtype=object),
            "pickup": np.array({INGRESS_PROBE["pickup"].to_list()!r}, dtype=object),
            "km": np.array({[np.nan if v is None else v for v in INGRESS_PROBE["km"].to_list()]!r}),
        }}
        print(json.dumps(model.predict(probe).tolist()))
        banned = {FORBIDDEN!r}
        print(json.dumps(sorted({{m.split(".")[0] for m in sys.modules}} & banned)))
        """
    ).replace("nan", "float('nan')")
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    served, imported = result.stdout.strip().splitlines()
    np.testing.assert_allclose(np.array(eval(served)), expected, atol=ATOL, rtol=RTOL)
    assert imported == "[]"
    _report("str.strip/lower/replace_all/slice, %m/%d/%Y + %d-%b-%Y, Australia/Sydney -> HGB", [
        f"onnx-strict: {len(strict.errors)} x SKL005 (first at {strict.errors[0].provenance.format()})",  # type: ignore[union-attr]  # noqa: E501
        f"onnx-boundary: {len(model.boundary.outputs)} boundary steps, fresh process imports []",
        *results,
    ])  # fmt: skip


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


def test_null_and_empty_strings_stay_distinct_through_the_boundary() -> None:
    rng = np.random.default_rng(6)
    notes = rng.choice(np.array(["", None, " ", "ok", "\t", "fine thanks"], dtype=object), 240)
    df = pl.DataFrame({"note": notes.tolist(), "x": rng.normal(size=240)})
    y = np.array([0 if v is None else 1 if v == "" else 2 for v in notes])
    pipe = Pipeline(
        [("flags", NullVsEmpty()), ("model", HistGradientBoostingClassifier(max_iter=20))]
    ).fit(df, y)
    assert not skiln.check(pipe, df, target="onnx-strict", verify="none").ok
    probe = pl.DataFrame({"note": [None, "", " ", " ", "x", None, ""], "x": [0.0] * 7})
    model, results = _passes(pipe, df, probe, "onnx-boundary")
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
    _report("is_null / == '' / len_chars / fill_null through the boundary", results)
