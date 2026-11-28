"""``target="onnx-boundary"``: the boundary executor against Polars, the lifting of ingress
chains, the ``boundary.json`` bundle contract and serving isolation."""

from __future__ import annotations

import datetime as dt
import itertools
import json
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import polars as pl
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

import skiln
from skiln import BundleIntegrityError, DiagnosticCode, InputValidationError, Severity
from skiln.ir.types import STRING_NULL
from skiln.runtime import MANIFEST_JSON_SCHEMA_V1
from skiln.runtime import boundary as B
from tests.parity import assert_close

RNG = np.random.default_rng(7)
FORBIDDEN = (
    "sklearn", "polars", "pandas", "pyarrow", "onnx", "spox", "xgboost", "lightgbm", "skrub",
    "scipy", "treelite",
)  # fmt: skip

# ============================================================================ executor vs Polars

STRINGS = [
    "", " ", "abc", "  a b  ", "　x ", "héllo\U0001f600w", "ΑΣ",
    "ΑΣ Α", "aXbXc", "a.b.c", "x--y", "tab\tz\n", "İstanbul", "ß",
    "ǅ", "a$b", "12-34", "ab12cd34", "ﬀ", "ᲉꟋ\U00010d50", "\x1c a\x1c",
]  # fmt: skip
SERIES = pl.Series([*STRINGS, None], dtype=pl.String)


def _polars(expr: Any) -> list[Any]:
    return pl.select(expr(pl.lit(SERIES))).to_series().to_list()


def _ours(fn: Any) -> list[Any]:
    return B._map([*STRINGS, None], fn)


@pytest.mark.parametrize(
    ("offset", "length"), list(itertools.product([-10, -3, -1, 0, 2, 20], [None, 0, 1, 3, 9]))
)
def test_slice_matches_polars_on_unicode_and_negative_offsets(
    offset: int, length: int | None
) -> None:
    assert _ours(lambda s: B.slice_chars(s, offset, length)) == _polars(
        lambda c: c.str.slice(offset, length)
    )


@pytest.mark.parametrize("n", [-5, -1, 0, 1, 3, 10])
def test_head_and_tail_match_polars(n: int) -> None:
    assert _ours(lambda s: B.head_chars(s, n)) == _polars(lambda c: c.str.head(n))
    assert _ours(lambda s: B.tail_chars(s, n)) == _polars(lambda c: c.str.tail(n))


@pytest.mark.parametrize("chars", [None, " ", "xa", "-.", ""])
def test_strip_variants_match_polars_and_keep_internal_spaces(chars: str | None) -> None:
    assert _ours(lambda s: B.strip_chars(s, "both", chars)) == _polars(
        lambda c: c.str.strip_chars(chars)
    )
    assert _ours(lambda s: B.strip_chars(s, "start", chars)) == _polars(
        lambda c: c.str.strip_chars_start(chars)
    )
    assert _ours(lambda s: B.strip_chars(s, "end", chars)) == _polars(
        lambda c: c.str.strip_chars_end(chars)
    )
    assert B.strip_chars("  a b  ", "both", None) == "a b"


def test_case_mapping_matches_polars_on_every_code_point() -> None:
    chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    series = pl.Series(chars)
    lower, upper = series.str.to_lowercase().to_list(), series.str.to_uppercase().to_list()
    assert [B.to_lowercase(c) for c in chars] == lower
    assert [B.to_uppercase(c) for c in chars] == upper
    assert _ours(B.to_lowercase) == _polars(lambda c: c.str.to_lowercase())  # final sigma
    assert _ours(B.to_uppercase) == _polars(lambda c: c.str.to_uppercase())


def test_len_chars_counts_code_points() -> None:
    assert _ours(len) == _polars(lambda c: c.str.len_chars())


REPLACEMENTS = [
    ("X", "_", False), ("x*", "-", False), ("", "-", True), ("", "-", False),
    ("a|ab", "Z", False), (r"(\d)", "<$1a>", False), (r"(\d)", "<${1}a>", False),
    (r"\d+", "#", False), (r"[a-c]+", "[$0]", False), (r"\s+", " ", False), (r"^a", "A", False),
    (r"b$", "B", False), (r"(a)(b)?", "$2$1$$", False), (r".", "", False),
    ("Σ", "s", False), (r"[.\-]", "_", False), (r"\.", "!", False), ("a.b", "_", True),
    ("a.b", "_", False), (r"[^ab]", "", False), (r"a{2,}", "A", False), (r"x?y??", "-", False),
    ("$", "$", True), (r"(?:ab)+", "AB", False), ("a", "$0$$", False),
    (r"\x41|\x{3a3}", "?", False),
]  # fmt: skip


@pytest.mark.parametrize(("pattern", "value", "literal"), REPLACEMENTS)
@pytest.mark.parametrize("n", [-1, 1])
def test_replace_matches_polars_literal_and_regex(
    pattern: str, value: str, literal: bool, n: int
) -> None:
    def polars(c: pl.Expr) -> pl.Expr:
        if n == -1:
            return c.str.replace_all(pattern, value, literal=literal)
        return c.str.replace(pattern, value, literal=literal, n=n)

    assert _ours(lambda s: B.replace(s, pattern, value, literal, n)) == _polars(polars)


@pytest.mark.parametrize(
    "pattern",
    [r"\w+", r"\bx", "(?i)abc", "(?P<n>a)", "[[:alpha:]]", "[a&&b]", "a*+", "a{,3}", r"\p{L}"],
)
def test_regex_features_that_differ_between_engines_are_rejected(pattern: str) -> None:
    with pytest.raises(B.BoundaryError):
        B.translate_regex(pattern)


FORMATS = [
    "%m/%d/%Y", "%d-%b-%Y", "%d.%m.%Y", "%Y/%m/%d %I:%M %p", "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S%.f", "%d %B %Y", "%y%m%d", "%Y%m%d", "%Y-%j", "%d/%m/%Y %H:%M",
    "%Y-%m-%d %H:%M:%S%.3f", "%e/%m/%Y", "%D", "%F %T", "%d-%b-%y",
]  # fmt: skip
DATE_STRINGS = [
    "01/02/2020", "1/2/2020", " 01/02/2020", "01/ 02/2020", "01/02/2020 ", "13/01/2020",
    "02/30/2020", "02/29/2020", "02/29/2019", "1/2/20", "+1/02/2020", "01/02/-2020",
    "01/02/12345", " 01/02/2020", "", "05-Jan-2021", "05-jan-2021", "05-JANUARY-2021",
    "05-Sept-2021", "31.12.1999", "1.1.1", "2020/01/02 01:30 PM", "2020/01/02 12:30 am",
    "2020/01/02 13:30 PM", "2020/01/02 01:30PM", "2020-01-02 03:04:05.123456",
    "2020-01-02 03:04:05.1234567891", "2020-01-02 03:04:05.", "2020-12-31 23:59:60.5",
    "2020-01-02 24:00:00.0", "200102", "7P0102", "2a0108", "-10108", "-20200102", "2020-366",
    "2021-366", "05 March 2021", "05 marc 2021", "+262142-12-31", "262142-12-31",
    "-262143-01-01", "0000-02-29", "05-Jan-2/", "05-jan-2/", "١/02/2020", "１/02/2020",
]  # fmt: skip


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("unit", ["ns", "us", "ms", "d"])
def test_strptime_matches_polars_including_invalid_and_quirky_strings(fmt: str, unit: str) -> None:
    dtype = pl.Date if unit == "d" else pl.Datetime(unit)  # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Polars warns about %f
        expected = (
            pl.Series(DATE_STRINGS).str.strptime(dtype, fmt, strict=False).to_physical().to_list()
        )
    op = {
        "op": "strptime", "format": fmt, "to": "date" if unit == "d" else "datetime",
        "unit": unit, "time_zone": None, "strict": False, "ambiguous": "raise",
    }  # fmt: skip
    assert B._strptime(op, list(DATE_STRINGS)) == expected


@pytest.mark.parametrize("fmt", ["%z %Y", "%a %d %m %Y", "%%%Y-%m-%d", "%Y-%m-%d %H", "%I:%M %Y"])
def test_unsupported_or_invalid_formats_are_rejected(fmt: str) -> None:
    with pytest.raises(B.BoundaryError):
        B.parse_format(fmt)


ZONES = ["Europe/Berlin", "Australia/Sydney", "America/New_York", "Asia/Kolkata", "UTC"]
EPOCHS = [0, 1603587600000000, -(10**15), 1585443600000000, 1604192400000000, 951782400123456]


@pytest.mark.parametrize("zone", ZONES)
def test_local_fields_and_wall_clocks_match_polars(zone: str) -> None:
    utc = pl.Series(EPOCHS, dtype=pl.Int64).cast(pl.Datetime("us", "UTC"))
    local = utc.dt.convert_time_zone(zone)
    vtype = B.VType("datetime", "us", zone)
    for field in B.FIELDS:
        assert [B._field(v, vtype, field) for v in EPOCHS] == getattr(local.dt, field)().to_list()
    assert B._apply({"op": "date"}, vtype, list(EPOCHS)) == local.dt.date().to_physical().to_list()
    wall = {
        "op": "replace_time_zone",
        "time_zone": None,
        "ambiguous": "raise",
        "non_existent": "raise",
    }
    expected_wall = local.dt.replace_time_zone(None).to_physical().to_list()
    assert B._apply(wall, vtype, list(EPOCHS)) == expected_wall


@pytest.mark.parametrize("ambiguous", ["earliest", "latest", "null"])
def test_localising_dst_gaps_and_folds_matches_polars(ambiguous: str) -> None:
    walls = pl.Series(["2020-10-25 02:30", "2020-03-29 02:30", "2020-06-01 12:00"])
    naive = walls.str.to_datetime("%Y-%m-%d %H:%M")
    expected = naive.dt.replace_time_zone("Europe/Berlin", ambiguous=ambiguous, non_existent="null")
    op = {
        "op": "replace_time_zone", "time_zone": "Europe/Berlin", "ambiguous": ambiguous,
        "non_existent": "null",
    }  # fmt: skip
    raw = naive.to_physical().to_list()
    got = B._apply(op, B.VType("datetime", "us", None), raw)
    assert got == expected.to_physical().to_list()
    with pytest.raises(B.BoundaryInputError, match="non-existent"):
        B._apply({**op, "non_existent": "raise"}, B.VType("datetime", "us", None), raw)
    with pytest.raises(B.BoundaryInputError, match="ambiguous"):
        B._apply({**op, "ambiguous": "raise"}, B.VType("datetime", "us", None), raw[:1])


# ============================================================================ spec


def _spec() -> B.Boundary:
    return B.Boundary(
        {"s": B.VType("string"), "t": B.VType("datetime", "us", None)},
        [
            B.BoundaryOutput(
                "skiln:boundary/0",
                "s",
                (
                    {"op": "strip_chars", "side": "both", "characters": None},
                    {"op": "slice", "offset": -3, "length": None},
                ),
                B.VType("string"),
            ),
            B.BoundaryOutput(
                "skiln:boundary/1",
                "t",
                (
                    {
                        "op": "replace_time_zone",
                        "time_zone": "Europe/Berlin",
                        "ambiguous": "earliest",
                        "non_existent": "null",
                    },
                    {"op": "field", "field": "hour"},
                ),
                B.VType("int"),
            ),
        ],
    )


def test_spec_round_trips_and_validates_against_its_json_schema() -> None:
    spec = _spec()
    data = json.loads(spec.to_json())
    jsonschema.Draft202012Validator(B.BOUNDARY_JSON_SCHEMA_V1).validate(data)
    assert B.Boundary.from_dict(data).to_json() == spec.to_json()
    assert data["string_null"] == STRING_NULL and data["int_null"] == -(2**63)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(boundary_version="2.0"),
        lambda d: d["outputs"][0]["ops"].append({"op": "explode"}),
        lambda d: d["outputs"][0]["ops"].append({"op": "len_chars"}),  # declared type: string
        lambda d: d["outputs"][1]["ops"].insert(0, {"op": "to_lowercase"}),  # on a datetime
        lambda d: d["outputs"][0].update(source="nope"),
        lambda d: d["outputs"][0]["ops"][1].update(length=-1),
        lambda d: d.update(string_null="NULL"),
        lambda d: d["outputs"][0]["ops"].append(
            {"op": "replace", "pattern": r"\w", "value": "", "literal": False, "n": -1}
        ),
    ],
)
def test_malformed_specs_are_rejected(mutate: Any) -> None:
    data = json.loads(_spec().to_json())
    mutate(data)
    with pytest.raises(B.BoundaryError):
        B.Boundary.from_dict(data)


def test_executor_disambiguates_null_from_empty_and_rejects_the_null_token() -> None:
    spec = B.Boundary(
        {"s": B.VType("string")},
        [
            B.BoundaryOutput("n", "s", ({"op": "len_chars"},), B.VType("int")),
            B.BoundaryOutput("f", "s", ({"op": "fill_null", "value": "?"},), B.VType("string")),
        ],
    )
    out = spec.run({"s": np.array(["", STRING_NULL, "ab"], dtype=object)})
    assert out["n"].tolist() == [0, B.INT_NULL, 2]
    assert out["f"].tolist() == ["", "?", "ab"]
    evil = B.Boundary(
        {"s": B.VType("string")},
        [
            B.BoundaryOutput(
                "r",
                "s",
                (
                    {
                        "op": "replace",
                        "pattern": "x",
                        "value": STRING_NULL,
                        "literal": True,
                        "n": -1,
                    },
                ),
                B.VType("string"),
            )
        ],
    )
    with pytest.raises(B.BoundaryInputError, match="reserved null token"):
        evil.run({"s": np.array(["x"], dtype=object)})


# ============================================================================ end to end

N = 160
CITIES = ["  Sydney-North ", "melbourne", "BRISBANE--x", "perth", None, "", "Hobart  City"]


def _frame(n: int = N) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    months, days, years = rng.integers(1, 13, n), rng.integers(1, 29, n), rng.integers(0, 30, n)
    return pl.DataFrame(
        {
            "city": rng.choice(np.array(CITIES, dtype=object), n).tolist(),
            "d": [f"{m}/{d}/20{y:02d}" for m, d, y in zip(months, days, years, strict=True)],
            "x": rng.normal(size=n),
        }
    )


class Features:
    """A module-level feature function (picklable)."""

    @staticmethod
    def chained(d: Any) -> Any:
        return d.with_columns(
            code=pl.col("city")
            .str.strip_chars()
            .str.to_lowercase()
            .str.replace_all("-+", " ")
            .str.slice(0, 4),
            n=pl.col("city").str.len_chars().fill_null(-1),
            empty=(pl.col("city") == "").fill_null(False),
            isnull=pl.col("city").is_null(),
            month=pl.col("d").str.strptime(pl.Date, "%m/%d/%Y", strict=False).dt.month(),
        ).select("code", "n", "empty", "isnull", "month", "x")


def _chained_pipeline() -> tuple[Pipeline, pl.DataFrame]:
    df = _frame()
    y = RNG.integers(0, 2, N)
    pipe = Pipeline(
        [
            ("f", FunctionTransformer(Features.chained)),
            (
                "ct",
                ColumnTransformer(
                    [("oh", OneHotEncoder(handle_unknown="ignore"), ["code"])],
                    remainder="passthrough",
                ),
            ),
            ("m", HistGradientBoostingClassifier(max_iter=15)),
        ]
    ).fit(df, y)
    return pipe, df


PROBE = pl.DataFrame(
    {
        "city": ["  ÄΣ \U0001f600--a  ", None, "", " ", "PERTH", "a-b-c-d-e"],
        "d": ["02/29/2020", "02/30/2021", "", None, "1/1/1", " 12/31/1999"],
        "x": [0.1, -1.0, 2.0, 0.0, 5.0, -3.0],
    }
)


def test_strict_fails_closed_and_points_to_onnx_boundary() -> None:
    pipe, df = _chained_pipeline()
    report = skiln.check(pipe, df, target="onnx-strict", verify="none")
    (error,) = report.errors
    assert error.code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY
    assert "target='onnx-boundary'" in (error.fix_hint or "")
    assert error.provenance is not None and "column 'code'" in (error.provenance.expr_desc or "")


def test_chained_ingress_lifts_to_one_maximal_boundary_step_per_column() -> None:
    pipe, df = _chained_pipeline()
    report = skiln.check(pipe, df, target="onnx-boundary")
    assert report.ok, report.format()
    steps = report.details["boundary"]["outputs"]
    assert [(s["source"], s["ops"]) for s in steps] == [
        ("city", ["strip_chars", "to_lowercase", "replace", "slice"]),
        ("city", ["len_chars"]),
        ("d", ["strptime"]),
    ]
    infos = [d for d in report.diagnostics if d.severity is Severity.INFO]
    assert len(infos) == 3 and all("boundary step" in d.message for d in infos)


def test_boundary_export_matches_on_adversarial_and_unicode_rows(tmp_path: Path) -> None:
    pipe, df = _chained_pipeline()
    model = skiln.export(pipe, df, target="onnx-boundary", verify="adversarial")
    report = model.parity_report
    assert report is not None and report["passed"]
    assert report["fuzz_probe_kinds"].get("boundary_unicode", 0) > 0
    assert report["fuzz_probe_kinds"].get("boundary_date", 0) > 0
    assert_close(model.predict(PROBE), pipe.predict(PROBE), exact=True)
    assert_close(model.predict_proba(PROBE), pipe.predict_proba(PROBE))
    bundle = model.save(tmp_path / "b")
    assert sorted(p.name for p in bundle.iterdir()) == [
        "boundary.json", "manifest.json", "model.onnx", "parity_report.json",
    ]  # fmt: skip
    manifest = json.loads((bundle / "manifest.json").read_text())
    jsonschema.Draft202012Validator(MANIFEST_JSON_SCHEMA_V1).validate(manifest)
    assert manifest["target"] == "onnx-boundary"
    assert manifest["artifacts"]["boundary"]["path"] == "boundary.json"
    jsonschema.Draft202012Validator(B.BOUNDARY_JSON_SCHEMA_V1).validate(
        json.loads((bundle / "boundary.json").read_text())
    )
    loaded = skiln.load(bundle)
    assert_close(loaded.predict_proba(PROBE), pipe.predict_proba(PROBE))


def test_null_and_empty_strings_never_collide_end_to_end() -> None:
    def flags(d: Any) -> Any:
        return d.select(
            n=pl.col("s").str.len_chars().fill_null(-1),
            n2=pl.col("s").fill_null("<null>").str.slice(0, 3).str.len_chars(),
            empty=(pl.col("s").str.strip_chars_end() == "").fill_null(False),
            isnull=pl.col("s").str.head(2).is_null(),
        )

    df = pl.DataFrame({"s": ["", None, "a", " ", None, "", "xyz", " "] * 10})
    pipe = Pipeline([("f", FunctionTransformer(flags))]).fit(df)
    model = skiln.export(pipe, df, target="onnx-boundary")
    probe = pl.DataFrame({"s": [None, "", " ", "\U0001f600"]})
    out = model.transform(probe)
    assert out.tolist() == pipe.transform(probe).to_numpy().astype(float).tolist()
    assert out[:2].tolist() == [[-1.0, 3.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]


def test_time_zones_and_locale_dates_lift_and_verify() -> None:
    base = dt.datetime(2020, 1, 1)
    minutes = RNG.integers(0, 525_600, N)
    ts = [base + dt.timedelta(minutes=int(m)) for m in minutes]
    df = pl.DataFrame(
        {"t": ts, "s": [t.strftime("%d-%b-%Y %I:%M %p") for t in ts], "x": RNG.normal(size=N)}
    ).with_columns(u=pl.col("t").dt.replace_time_zone("UTC"))

    def feats(d: Any) -> Any:
        return d.select(
            h=pl.col("u").dt.convert_time_zone("Australia/Sydney").dt.hour(),
            local_day=pl.col("u").dt.convert_time_zone("America/New_York").dt.date().dt.day(),
            berlin=pl.col("t")
            .dt.replace_time_zone("Europe/Berlin", ambiguous="earliest", non_existent="null")
            .dt.epoch("s"),
            parsed=pl.col("s")
            .str.to_datetime("%d-%b-%Y %I:%M %p", time_zone="Europe/London", strict=False)
            .dt.hour(),
            x=pl.col("x"),
        )

    pipe = Pipeline(
        [("f", FunctionTransformer(feats)), ("m", HistGradientBoostingRegressor(max_iter=10))]
    ).fit(df, RNG.normal(size=N))
    strict = skiln.check(pipe, df, target="onnx-strict", verify="none")
    assert strict.errors[0].code is DiagnosticCode.INGRESS_REQUIRES_BOUNDARY
    model = skiln.export(pipe, df, target="onnx-boundary")
    assert model.parity_report is not None and model.parity_report["passed"]
    assert model.parity_report["fuzz_probe_kinds"].get("boundary_dst", 0) > 0
    assert len(model.boundary.outputs) == 4


def test_strict_strptime_raises_on_rows_polars_rejects() -> None:
    def parse(d: Any) -> Any:
        return d.select(y=pl.col("d").str.strptime(pl.Date, "%d.%m.%Y").dt.year())

    df = pl.DataFrame({"d": ["01.02.2020", "31.12.1999", None]})
    pipe = Pipeline([("f", FunctionTransformer(parse))]).fit(df)
    model = skiln.export(pipe, df, target="onnx-boundary")
    bad = pl.DataFrame({"d": ["30.02.2020"]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pipe.transform(bad)
    with pytest.raises(InputValidationError, match="does not match strptime format"):
        model.transform(bad)


def test_ops_onnx_already_handles_stay_in_the_graph() -> None:
    def norm(d: Any) -> Any:
        return d.with_columns(city=pl.col("city").str.strip_chars().str.to_lowercase())

    df = _frame()
    pipe = Pipeline(
        [
            ("f", FunctionTransformer(norm)),
            (
                "ct",
                ColumnTransformer(
                    [("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["city"])]
                ),
            ),
            ("m", HistGradientBoostingClassifier(max_iter=5)),
        ]
    ).fit(df, RNG.integers(0, 2, N))
    model = skiln.export(pipe, df, target="onnx-boundary")
    assert model.boundary is None and "boundary" not in model.manifest.metadata


def test_a_normalisation_reaching_a_non_vocabulary_step_is_lifted() -> None:
    def norm(d: Any) -> Any:
        return d.with_columns(city=pl.col("city").str.strip_chars().str.to_lowercase())

    df = _frame()
    pipe = Pipeline(
        [
            ("f", FunctionTransformer(norm)),
            (
                "ct",
                ColumnTransformer(
                    [
                        (
                            "imp",
                            Pipeline(
                                [
                                    (
                                        "i",
                                        SimpleImputer(
                                            missing_values=None, strategy="most_frequent"
                                        ),
                                    ),
                                    ("oh", OneHotEncoder(handle_unknown="ignore")),
                                ]
                            ),
                            ["city"],
                        )
                    ]
                ),
            ),
        ]
    ).fit(df)
    assert not skiln.check(pipe, df, target="onnx-strict", verify="none").ok
    model = skiln.export(pipe, df, target="onnx-boundary")
    assert [o.ops for o in model.boundary.outputs] == [
        (
            {"op": "strip_chars", "side": "both", "characters": None},
            {"op": "to_lowercase"},
        )
    ]


def test_ingress_chains_continue_across_polars_steps() -> None:
    def step1(d: Any) -> Any:
        return d.with_columns(city=pl.col("city").str.strip_chars())

    def step2(d: Any) -> Any:
        return d.select(c=pl.col("city").str.slice(0, 3), x=pl.col("x"))

    df = _frame()
    pipe = Pipeline(
        [
            ("a", FunctionTransformer(step1)),
            ("b", FunctionTransformer(step2)),
            ("ct", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), ["c"])])),
        ]
    ).fit(df)
    model = skiln.export(pipe, df, target="onnx-boundary")
    ((source, ops),) = [(o.source, [op["op"] for op in o.ops]) for o in model.boundary.outputs]
    assert (source, ops) == ("city", ["strip_chars", "slice"])


# ============================================================================ fail closed


FAIL_CLOSED = {
    "udf": (
        lambda d: d.select(z=pl.col("city").map_elements(len, return_dtype=pl.Int64)),
        DiagnosticCode.UDF_REJECTED,
    ),
    "batch_mean": (
        lambda d: d.select(z=pl.col("x") - pl.col("x").mean()),
        DiagnosticCode.BATCH_OP_REJECTED,
    ),
    "batch_over": (
        lambda d: d.select(z=pl.col("x").sum().over("city")),
        DiagnosticCode.BATCH_OP_REJECTED,
    ),
    "not_ingress_concat": (
        lambda d: d.select(z=pl.concat_str("city", "d").str.slice(0, 2) == "ab"),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
    "not_ingress_when": (
        lambda d: d.select(
            z=pl.when(pl.col("x") > 0).then(pl.col("city")).otherwise(pl.col("d")).str.slice(1)
            == "a"
        ),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
    "unicode_word_regex": (
        lambda d: d.select(z=pl.col("city").str.replace_all(r"\w+", "") == ""),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
    "offset_format": (
        lambda d: d.select(z=pl.col("d").str.strptime(pl.Datetime, "%m/%d/%Y %z").dt.hour()),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
    "inexact_strptime": (
        lambda d: d.select(z=pl.col("d").str.strptime(pl.Date, "%m/%d/%Y", exact=False).dt.day()),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
    "titlecase": (
        lambda d: d.select(z=pl.col("city").str.to_titlecase() == "A"),
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    ),
}


@pytest.mark.parametrize("case", list(FAIL_CLOSED))
def test_non_liftable_ops_fail_closed_with_a_split_auto_hint(case: str) -> None:
    fn, code = FAIL_CLOSED[case]
    report = skiln.check(FunctionTransformer(fn), _frame(), target="onnx-boundary")
    assert not report.ok
    error = report.errors[0]
    assert error.code is code, error.format()
    assert "split-auto" in (error.fix_hint or ""), error.format()
    assert error.provenance is not None and error.provenance.estimator_type == "FunctionTransformer"


def test_boundary_ops_after_a_fitted_step_fail_closed() -> None:
    def slice_after(d: Any) -> Any:
        return d.select(z=pl.col("city").str.slice(0, 2) == "ab")

    df = _frame().with_columns(pl.col("city").fill_null("?"))
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="polars")
    pipe = Pipeline(
        [
            ("ct", ColumnTransformer([("i", imputer, ["city"])]).set_output(transform="polars")),
            ("f", FunctionTransformer(slice_after)),
        ]
    ).fit(df)
    report = skiln.check(pipe, df, target="onnx-boundary", verify="none")
    assert not report.ok
    assert report.errors[0].code in (
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        DiagnosticCode.UNSUPPORTED_ESTIMATOR,
    )
    assert "split-auto" in (report.errors[0].fix_hint or "")


# ============================================================================ bundle integrity


@pytest.fixture(scope="module")
def boundary_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pipe, df = _chained_pipeline()
    return skiln.export(pipe, df, target="onnx-boundary").save(tmp_path_factory.mktemp("b") / "b")


def _copy(src: Path, dst: Path) -> Path:
    dst.mkdir()
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    return dst


def test_tampered_boundary_json_is_rejected(boundary_bundle: Path, tmp_path: Path) -> None:
    bundle = _copy(boundary_bundle, tmp_path / "t")
    spec = json.loads((bundle / "boundary.json").read_text())
    spec["outputs"][0]["ops"][-1]["length"] = 5
    (bundle / "boundary.json").write_text(json.dumps(spec))
    with pytest.raises(BundleIntegrityError, match=r"boundary\.json"):
        skiln.load(bundle)


def test_missing_boundary_json_is_rejected(boundary_bundle: Path, tmp_path: Path) -> None:
    bundle = _copy(boundary_bundle, tmp_path / "m")
    (bundle / "boundary.json").unlink()
    with pytest.raises(BundleIntegrityError, match="missing"):
        skiln.load(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    del manifest["artifacts"]["boundary"]  # hide it from the hash list too
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="declares boundary steps"):
        skiln.load(bundle)


def test_invalid_boundary_json_with_a_matching_hash_is_rejected(
    boundary_bundle: Path, tmp_path: Path
) -> None:
    import hashlib

    bundle = _copy(boundary_bundle, tmp_path / "i")
    spec = json.loads((bundle / "boundary.json").read_text())
    spec["outputs"][0]["ops"].append({"op": "explode"})
    data = json.dumps(spec).encode()
    (bundle / "boundary.json").write_bytes(data)
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["artifacts"]["boundary"] |= {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match=r"invalid boundary\.json"):
        skiln.load(bundle)


def test_boundary_bundle_serves_with_zero_forbidden_imports(boundary_bundle: Path) -> None:
    code = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        import skiln
        model = skiln.load({str(boundary_bundle)!r})
        X = {{
            "city": np.array(["  Sydney-North ", None, ""], dtype=object),
            "d": np.array(["01/02/2020", "bad", None], dtype=object),
            "x": np.array([0.1, 0.2, 0.3]),
        }}
        print(model.predict_proba(X).shape)
        banned = {set(FORBIDDEN)!r}
        print(sorted(m for m in sys.modules if m.split(".")[0] in banned))
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    shape, imported = result.stdout.strip().splitlines()
    assert shape == "(3, 2)" and imported == "[]"
