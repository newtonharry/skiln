"""Pure-ONNX polyfills against NumPy/Polars, through legalize -> emit -> ONNX Runtime."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import onnxruntime as ort
import polars as pl
import pytest
from sklearn.preprocessing import FunctionTransformer

import skiln
from skiln.backend import polyfills
from skiln.backend.emitter import emit
from skiln.backend.legalizer import legalize
from skiln.frontends.frame import Fold
from skiln.frontends.polars_reader import fold_pattern
from skiln.ir.diagnostics import DiagnosticCode, Severity
from skiln.ir.graph import IRGraph, Value
from skiln.ir.types import STRING_NULL, DType

NULL = polyfills.INT64_MIN


def run(
    build: Callable[..., Value], **feeds: tuple[DType, np.ndarray]
) -> tuple[np.ndarray, list[Any], int]:
    """Build a one-output IR graph over 1-D inputs, lower it and run it in ONNX Runtime."""
    g = IRGraph()
    inputs = {name: g.input(name, dtype, ("N",)) for name, (dtype, _) in feeds.items()}
    g.output("out", build(g, **inputs))
    legal, diagnostics = legalize(g, "onnx-strict")
    assert not [d for d in diagnostics if d.severity is Severity.ERROR], diagnostics
    session = ort.InferenceSession(emit(legal)[0], providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {k: v for k, (_, v) in feeds.items()})
    return out, diagnostics, len(legal.nodes)


def strings(values: list[str]) -> tuple[DType, np.ndarray]:
    return DType.STRING, np.array(values, dtype=object)


# ============================================================================ atan family

RNG = np.random.default_rng(0)
UNIT = np.concatenate(
    [RNG.uniform(-1, 1, 300_000), np.linspace(-1, 1, 20_001), 1 - np.geomspace(1e-16, 1, 2000)]
)
EDGES = np.array([-1.0, 1.0, -0.0, 0.0, np.nan, 1 + 1e-15, -2.0, np.inf, -np.inf, 1e-300, 0.5])


@pytest.mark.parametrize(
    ("op", "ref", "domain"),
    [
        ("Asin", np.arcsin, UNIT),
        ("Acos", np.arccos, UNIT),
        (
            "Atan",
            np.arctan,
            np.concatenate(
                [UNIT, RNG.standard_cauchy(200_000), np.geomspace(1e-300, 1e300, 20_000)]
            ),
        ),
    ],
)
def test_inverse_trig_is_float64_accurate_with_ieee_edges(
    op: str, ref: Callable[..., np.ndarray], domain: np.ndarray
) -> None:
    x = np.concatenate([domain, -domain, EDGES])
    got, diagnostics, n_nodes = run(lambda g, x: g.op(op, x), x=(DType.FLOAT64, x))
    with np.errstate(invalid="ignore"):
        expected = ref(x)
    assert not diagnostics  # no SKL006: no float32 fallback any more
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))  # NaN in, |x| > 1
    ok = ~np.isnan(expected)
    assert np.abs(got[ok] - expected[ok]).max() < 1e-14
    zeros = ok & (expected == 0)
    np.testing.assert_array_equal(np.signbit(got[zeros]), np.signbit(expected[zeros]))
    assert n_nodes < 60


def test_atan2_quadrants_axes_signed_zeros_and_infinities() -> None:
    special = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-300, -1e300]
    ys, xs = np.meshgrid(special, special)
    y = np.concatenate(
        [ys.ravel(), RNG.normal(size=200_000) * 10.0 ** RNG.integers(-8, 8, 200_000)]
    )
    x = np.concatenate(
        [xs.ravel(), RNG.normal(size=200_000) * 10.0 ** RNG.integers(-8, 8, 200_000)]
    )
    got, diagnostics, _ = run(
        lambda g, y, x: g.op("Atan2", y, x), y=(DType.FLOAT64, y), x=(DType.FLOAT64, x)
    )
    expected = np.arctan2(y, x)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    ok = ~np.isnan(expected)
    assert np.abs(got[ok] - expected[ok]).max() < 1e-14
    np.testing.assert_array_equal(np.signbit(got[ok]), np.signbit(expected[ok]))
    assert not diagnostics


def test_atan2_float32_inputs() -> None:
    y, x = RNG.normal(size=1000).astype(np.float32), RNG.normal(size=1000).astype(np.float32)
    got, _, _ = run(lambda g, y, x: g.op("Atan2", y, x), y=(DType.FLOAT32, y), x=(DType.FLOAT32, x))
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, np.arctan2(y, x), rtol=1e-6)


# ============================================================================ calendar

FIELDS = ["year", "month", "day", "hour", "minute", "second", "weekday", "ordinal_day"]
CALENDAR_EDGES = [
    datetime(1969, 12, 31, 23, 59, 59),
    datetime(1970, 1, 1),
    datetime(1900, 2, 28, 12),
    datetime(1900, 3, 1),
    datetime(2000, 2, 29, 6),
    datetime(2000, 12, 31, 23, 59, 59),
    datetime(2024, 2, 29, 23, 59, 59),
    datetime(2024, 3, 1),
    datetime(2100, 2, 28),
    datetime(2100, 3, 1),
    datetime(1678, 1, 1),
    datetime(2262, 4, 10),
]


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
def test_calendar_fields_match_polars_before_1970_and_on_leap_days(unit: str) -> None:
    seconds = RNG.integers(-9_000_000_000, 9_000_000_000, 50_000)
    s = pl.Series([*CALENDAR_EDGES]).cast(pl.Datetime(unit))
    scale = {"ns": 10**9, "us": 10**6, "ms": 10**3}[unit]
    epochs = np.concatenate(
        [s.cast(pl.Int64).to_numpy(), seconds * scale + RNG.integers(0, scale, len(seconds))]
    )
    series = pl.Series(epochs).cast(pl.Datetime(unit))
    for field in FIELDS:
        got, _, _ = run(
            lambda g, t, f=field: g.op("CalendarField", t, unit=unit, field=f),
            t=(DType.INT64, epochs),
        )
        expected = getattr(series.dt, field)().to_numpy().astype(np.int64)
        np.testing.assert_array_equal(got, expected, err_msg=f"{unit} {field}")


def test_iso_weekday_and_date_fields() -> None:
    days = np.arange(-800_000, 800_000, 997, dtype=np.int64)
    series = pl.Series(days.astype(np.int32)).cast(pl.Date)
    for field in ("year", "month", "day", "weekday", "ordinal_day"):
        got, _, _ = run(
            lambda g, t, f=field: g.op("CalendarField", t, unit="d", field=f),
            t=(DType.INT64, days),
        )
        np.testing.assert_array_equal(got, getattr(series.dt, field)().to_numpy(), err_msg=field)
    monday = (datetime(2024, 1, 1) - datetime(1970, 1, 1)).days  # 2024-01-01 is a Monday
    got, _, _ = run(
        lambda g, t: g.op("CalendarField", t, unit="d", field="weekday"),
        t=(DType.INT64, np.arange(monday, monday + 7, dtype=np.int64)),
    )
    assert got.tolist() == [1, 2, 3, 4, 5, 6, 7]  # ISO: Monday = 1 ... Sunday = 7


def test_days_from_civil_inverts_civil_from_days() -> None:
    days = np.arange(-1_000_000, 1_000_000, 7919, dtype=np.int64)
    parts = {
        f: run(
            lambda g, t, f=f: g.op("CalendarField", t, unit="d", field=f), t=(DType.INT64, days)
        )[0]
        for f in ("year", "month", "day")
    }
    got, _, _ = run(
        lambda g, y, m, d: g.op("DaysFromCivil", y, m, d),
        y=(DType.INT64, parts["year"]),
        m=(DType.INT64, parts["month"]),
        d=(DType.INT64, parts["day"]),
    )
    np.testing.assert_array_equal(got, days)


# ============================================================================ strings

SPLIT_CASES = ["a/b/c", "x", "", "p//q", "/lead", "trail/", STRING_NULL, "a/b/c/d/e"]


@pytest.mark.parametrize("index", [0, 1, 2, 3, -1, -2])
def test_string_split_get_matches_polars_list_get(index: int) -> None:
    got, _, _ = run(
        lambda g, s: g.op("StringSplitGet", s, delimiter="/", index=index), s=strings(SPLIT_CASES)
    )
    source = pl.Series([None if v == STRING_NULL else v for v in SPLIT_CASES])
    expected = source.str.split("/").list.get(index, null_on_oob=True).to_list()
    assert [None if v == STRING_NULL else v for v in got] == expected


@pytest.mark.parametrize("delimiter", [":", "skiln", "\x1f", "n", "l"])
@pytest.mark.parametrize("index", [0, 1, -1])
def test_string_split_get_of_the_null_token_is_null(delimiter: str, index: int) -> None:
    got, _, _ = run(
        lambda g, s: g.op("StringSplitGet", s, delimiter=delimiter, index=index),
        s=strings([STRING_NULL, f"a{delimiter}b"]),
    )
    assert got[0] == STRING_NULL and got[1] == ("a" if index == 0 else "b")


def test_float_parse_on_an_empty_batch() -> None:
    got, _, _ = run(lambda g, s: g.op("ParseNumber", s, to=DType.FLOAT64.value), s=strings([]))
    assert got.shape == (0,)


def test_string_split_get_on_an_empty_batch() -> None:
    got, _, _ = run(lambda g, s: g.op("StringSplitGet", s, delimiter="/", index=2), s=strings([]))
    assert got.shape == (0,)


NUMBERS = [
    "42",
    "  42.5  ",
    " ",
    "",
    "abc",
    "1e400",
    "1.8e308",
    "-1.8e308",
    "1e-320",
    "0x1p3",
    "0x10",
    "+5",
    "-0",
    ".5",
    "5.",
    "1_000",
    "nan",
    "-NaN",
    "inf",
    "Infinity",
    "1e",
    "4.9e-324",
    "1" + "0" * 400,
    "-" + "9" * 320,
    "0." + "0" * 400 + "1",
    "1e-400",
    "-0e999",
    "1e99999999999999999999",
    "1.7976931348623157e307",
    "2.2250738585072014e-308",
    "123456789012345678901234567890",
    # every syntax-valid string parses: long significands against any exponent
    "1" + "0" * 305,
    "1" + "0" * 308,
    "-1" + "0" * 308,
    "0." + "0" * 310 + "1",
    "1" + "0" * 150 + "e-100",
    "0." + "0" * 150 + "1e100",
    "0." + "0" * 400 + "1e400",
    "1" + "0" * 400 + "e-400",
    "-" + "0" * 500 + "1e-1",
    "000" + "9" * 400 + ".5e-390",
    "1e+0000000000000000000000005",
    "1e-99999999999999999999999",
    "17976931348623157e292",
    "1797693134862315807e290",
    "1.7976931348623159e308",
    "2.2250738585072011e-308",
    "4.9406564584124654e-324",
    "-1e-400",
    ".5",
    "5.",
    "-.5E3",
    "+5.e-3",
    STRING_NULL,
    *(repr(v) for v in RNG.normal(size=500) * 10.0 ** RNG.integers(-30, 30, 500)),
    *(
        f"{sign}{'0' * z}{digits}.{'0' * f}{digits[::-1]}e{e}"
        for sign, z, digits, f, e in zip(
            RNG.choice(["", "-", "+"], 300),
            RNG.integers(0, 3, 300),
            ("".join(RNG.choice(list("0123456789"), n)) or "0" for n in RNG.integers(0, 60, 300)),
            RNG.choice([0, 1, 5, 120, 340], 300),
            RNG.integers(-700, 700, 300),
            strict=True,
        )
    ),
]


@pytest.mark.parametrize(
    ("to", "dtype"), [(DType.FLOAT64, pl.Float64), (DType.FLOAT32, pl.Float32)]
)
def test_guarded_float_cast_matches_polars_and_never_crashes(to: DType, dtype: Any) -> None:
    values, _, _ = run(lambda g, s: g.op("ParseNumber", s, to=to.value), s=strings(NUMBERS))
    valid, _, _ = run(
        lambda g, s: g.op("RegexFullMatch", s, pattern=polyfills.number_pattern(to)),
        s=strings(NUMBERS),
    )
    expected = pl.Series(NUMBERS).cast(dtype, strict=False)
    np.testing.assert_array_equal(valid, ~expected.is_null().to_numpy())
    ref = expected.to_numpy()[valid]
    got = values[valid]
    same = ((got == ref) & (np.signbit(got) == np.signbit(ref))) | (np.isnan(got) & np.isnan(ref))
    assert same.all(), [
        n for n, s in zip(np.array(NUMBERS, dtype=object)[valid], same, strict=True) if not s
    ]
    assert values[NUMBERS.index("1e400")] == np.inf
    assert (
        values[NUMBERS.index("1.8e308")] == np.inf and values[NUMBERS.index("-1.8e308")] == -np.inf
    )
    assert not valid[NUMBERS.index("0x1p3")] and not valid[NUMBERS.index("  42.5  ")]
    assert not valid[NUMBERS.index(" ")] and not valid[NUMBERS.index("")]
    if to is DType.FLOAT64:
        assert values[NUMBERS.index("1e-320")] == pytest.approx(1e-320, rel=1e-3)


@pytest.mark.parametrize(
    ("lo", "hi", "dtype"),
    [
        (-(2**63), 2**63 - 1, pl.Int64),
        (-(2**31), 2**31 - 1, pl.Int32),
        (0, 255, pl.UInt8),
        (-128, 127, pl.Int8),
    ],
)
def test_guarded_int_cast_matches_polars(lo: int, hi: int, dtype: Any) -> None:
    cases = [
        "0",
        "-0",
        "+0",
        "007",
        "127",
        "128",
        "-128",
        "-129",
        "255",
        "256",
        "2147483647",
        "2147483648",
        "-2147483649",
        "9223372036854775807",
        "9223372036854775808",
        "-9223372036854775808",
        "-9223372036854775809",
        "1.0",
        "1e3",
        " 1",
        "",
        "abc",
        "9" * 30,
        *(str(v) for v in RNG.integers(-(2**63), 2**63 - 1, 300)),
    ]
    values, _, _ = run(
        lambda g, s: g.op("ParseNumber", s, to="int64", lo=lo, hi=hi), s=strings(cases)
    )
    valid, _, _ = run(
        lambda g, s: g.op(
            "RegexFullMatch", s, pattern=polyfills.number_pattern(DType.INT64, lo, hi)
        ),
        s=strings(cases),
    )
    expected = pl.Series(cases).cast(dtype, strict=False)
    np.testing.assert_array_equal(valid, ~expected.is_null().to_numpy())
    np.testing.assert_array_equal(values[valid], expected.drop_nulls().to_numpy().astype(np.int64))


DATES = [
    "-2024-\n01-01",
    "-2024-01-\n01",
    "2024-02-29",
    "2023-02-29",
    "2024-02-30",
    "2024-13-01",
    "2024-00-10",
    "2024-1-5",
    "2024-01-05 ",
    "24-01-05",
    "2100-02-29",
    "2000-02-29",
    "1969-12-31",
    "0001-01-01",
    "2024-04-31",
    "2024-01-00",
    "+2024-01-01",
    "",
    "\t2024-01-05",
    "2024- 1-05",
    "+12345-01-01",
    "-1-01-01",
    "+262142-12-31",
    "+262143-01-01",
    "12345-01-01",
    "abc",
    "2024/01/05",
    STRING_NULL,
]
TIMES = [
    "-2024-01-01\n12:00:00",
    "2024-01-0112:\n00:00",
    "-2024-01-0112:\n00:\n00",
    "2024-01-011:\n00:00",
    "2024-02-29 23:59:59",
    "2024-02-29 24:00:00",
    "2024-02-29 23:60:00",
    "2024-02-29 23:59:60",
    "2024-02-29 1:02:03",
    "2024-01-0501:02:03",
    "2024-01-051:02:03",
    "2024-01-05  01:02:03",
    "2024-01-05 \t1:02:03",
    "2024-12-31 23:59:60",
    "-1-01-01 00:00:00",
    "1969-12-31 23:59:59",
    "2024-02-30 10:00:00",
    "2024-13-01 00:00:00",
    "2024-01-05 01:02:03Z",
    "2024-01-05T01:02:03",
]


@pytest.mark.parametrize(
    ("fmt", "cases"),
    [
        ("%Y-%m-%d", DATES),
        ("%Y-%m-%d %H:%M:%S", TIMES),
        ("%Y-%m-%dT%H:%M:%S", [t.replace(" ", "T", 1) for t in TIMES]),
        ("%Y-%m-%d %H:%M:%SZ", [t + "Z" for t in TIMES]),
        ("%Y-%m-%dT%H:%M:%SZ", [t.replace(" ", "T", 1) + "Z" for t in TIMES]),
    ],
)
def test_fixed_iso_strptime_matches_polars_including_invalid_dates(
    fmt: str, cases: list[str]
) -> None:
    units = [("d", pl.Date)] if fmt == "%Y-%m-%d" else []
    for unit, dtype in [
        *units,
        ("us", pl.Datetime("us")),
        ("ns", pl.Datetime("ns")),
        ("ms", pl.Datetime("ms")),
    ]:
        got, _, _ = run(
            lambda g, s, u=unit: g.op("ParseDatetime", s, format=fmt, unit=u), s=strings(cases)
        )
        source = pl.Series([None if c == STRING_NULL else c for c in cases])
        expected = source.str.strptime(dtype, fmt, strict=False)
        null = expected.is_null().to_numpy()
        np.testing.assert_array_equal(got == NULL, null, err_msg=f"{fmt} {unit}")
        np.testing.assert_array_equal(got[~null], expected.cast(pl.Int64).to_numpy()[~null])


def test_strptime_rejects_impossible_calendar_dates() -> None:
    got, _, _ = run(
        lambda g, s: g.op("ParseDatetime", s, format="%Y-%m-%d", unit="d"),
        s=strings(["2024-02-30", "2023-02-29", "2024-13-01", "2100-02-29", "2000-02-29"]),
    )
    assert (got[:4] == NULL).all() and got[4] == (datetime(2000, 2, 29) - datetime(1970, 1, 1)).days


# ---------------------------------------------------------------------------- predicates


def test_contains_starts_with_ends_with_match_polars() -> None:
    values = ["Apple pie", "apple", "pineapple", "", None, "a.b", "axb", "x\napple", "APPLE"]
    df = pl.DataFrame({"s": values}, schema={"s": pl.String})
    step = FunctionTransformer(
        lambda d: d.select(
            lit=pl.col("s").str.contains("a.b", literal=True),
            regex=pl.col("s").str.contains("a.b"),
            pre=pl.col("s").str.starts_with("app"),
            suf=pl.col("s").str.ends_with("le"),
            multi=pl.col("s").str.contains("ple$"),
        )
    )
    model = skiln.export(step, df)
    expected = step.transform(df).to_numpy().astype(float)
    np.testing.assert_array_equal(model.transform(df), expected)


# ---------------------------------------------------------------------------- folds

TRICKY = [
    "red",
    " Red\t",
    "RED",
    "\u00a0red\u3000",
    "r\u00e9d",
    "rEd ",
    "re d",
    "\x1fred",
    "red\u200b",
    "Stra\u00dfe",
    "STRASSE",
    "strasse",
    "\u212aelvin",
    "kelvin",
    "\u017fun",
    "sun",
    "SUN",
    "\u0130stanbul",
    "istanbul",
    "",
]


@pytest.mark.parametrize("case", ["lower", "upper"])
def test_bounded_vocab_fold_patterns_agree_with_polars(case: str) -> None:
    fold = Fold(strip=True, strip_chars=None, case=case)  # type: ignore[arg-type]
    normalised = pl.Series(TRICKY).str.strip_chars()
    normalised = normalised.str.to_lowercase() if case == "lower" else normalised.str.to_uppercase()
    vocab = sorted(set(normalised.to_list()))
    for value in vocab:
        pattern = fold_pattern(fold, value)
        assert pattern is not None
        got, _, _ = run(
            lambda g, s, p=pattern: g.op("RegexFullMatch", s, pattern=p), s=strings(TRICKY)
        )
        np.testing.assert_array_equal(got, normalised.to_numpy() == value, err_msg=repr(value))


def test_fold_patterns_reject_values_no_string_normalises_to() -> None:
    lower = Fold(strip=True, case="lower")
    assert fold_pattern(lower, "Red") is None  # nothing lowercases to an uppercase letter
    assert fold_pattern(lower, " red") is None  # nothing strips to a leading space


# ============================================================================ TableLookup


def test_table_lookup_single_key_unmatched_goes_to_sentinel() -> None:
    keys = np.array(["a", "b", "c"], dtype=object)
    got, diagnostics, _ = run(
        lambda g, k: g.op("TableLookup", k, keys=(keys,)), k=strings(["c", "zz", "a", STRING_NULL])
    )
    assert got.tolist() == [2, 3, 0, 3]
    assert not diagnostics


def test_table_lookup_composite_keys() -> None:
    k1 = np.array(["a", "a", "b"], dtype=object)
    k2 = np.array([1, 2, 1], dtype=np.int64)
    got, _, _ = run(
        lambda g, a, b: g.op("TableLookup", a, b, keys=(k1, k2)),
        a=strings(["a", "b", "b", "a", "q"]),
        b=(DType.INT64, np.array([2, 1, 2, 1, 1])),
    )
    assert got.tolist() == [1, 2, 3, 0, 3]


def test_table_lookup_warns_above_100k_rows() -> None:
    table = np.arange(150_000, dtype=np.int64)
    got, diagnostics, _ = run(
        lambda g, k: g.op("TableLookup", k, keys=(table,)),
        k=(DType.INT64, np.array([5, -1, 149_999])),
    )
    assert got.tolist() == [5, 150_000, 149_999]
    (warning,) = diagnostics
    assert warning.code is DiagnosticCode.LOOKUP_TABLE_SIZE and warning.severity is Severity.WARNING


def test_static_join_and_replace_with_unseen_and_null_keys() -> None:
    table = pl.DataFrame({"zone": ["A", "B", "C"], "w": [1.5, None, 3.0], "n": [10, 20, 30]})
    df = pl.DataFrame({"zone": ["A", "Z", None, "C", "B"], "k": [1, 2, None, 4, 1]})
    step = FunctionTransformer(
        lambda d: d.join(table, on="zone", how="left").select(
            "w", "n", r=pl.col("k").replace_strict({1: 0.5, 2: 0.25}, default=-1.0)
        )
    )
    model = skiln.export(step, df)
    expected = step.transform(df).to_numpy().astype(float)
    np.testing.assert_array_equal(model.transform(df), expected)


def test_naive_and_utc_epochs_agree() -> None:
    naive = datetime(1969, 7, 20, 20, 17, 40)
    aware = naive.replace(tzinfo=UTC)
    assert (naive - datetime(1970, 1, 1)) == (aware - datetime(1970, 1, 1, tzinfo=UTC))
    assert timedelta(0) == aware.utcoffset()
