"""Pure ``ai.onnx:21`` / ``ai.onnx.ml:5`` lowerings for ops ONNX Runtime has no kernel for.

Every rule here takes one high-level IR node and emits standard ops only (no custom or
contrib domains). The rules are registered with the legalizer (``RULES``).

**float64 inverse trigonometry.** ONNX Runtime's CPU provider implements ``Asin``,
``Acos`` and ``Atan`` for float32 only, and has no ``Atan2`` at all. One float64 kernel
serves all four: ``atan`` reduces ``|x|`` to ``u`` in ``[-tan(pi/8), tan(pi/8)]``
(``1/|x|`` above 1, then ``(t - 1) / (t + 1)`` above ``tan(pi/8)``) and evaluates the
Remez minimax polynomial ``u + u z P(z)``, ``z = u^2`` (``spikes/remez_atan.py``:
relative error 3.5e-17 before rounding). Then ``asin(x) = atan(x / sqrt((1-x)(1+x)))``,
``acos(x) = 2 atan(sqrt((1-x)/(1+x)))`` and ``atan2`` picks the quadrant from the sign
bits of ``y`` and ``x`` (signed zeros included), all with IEEE edge cases (NaN, +-inf,
``|x| > 1`` -> NaN, ``atan2(+-0, -0) = +-pi``, ``atan2(+-inf, -inf) = +-3pi/4``, ...).

**UTC calendar.** Integer floor division and Howard Hinnant's ``civil_from_days`` /
``days_from_civil`` (proleptic Gregorian, any int64 epoch), matching Polars on naive and
UTC datetimes, before 1970 included. Weekday is ISO (1 = Monday ... 7 = Sunday).

**Strings (``ai.onnx`` 20 ops).** ONNX Runtime's ``Cast(string -> number)`` is
``std::stod``/``std::stoll``: it parses a *prefix*, accepts hex floats, ignores trailing
garbage and throws (failing the whole batch) on overflow, subnormals or an empty string.
So every string cast is guarded: ``RegexFullMatch`` decides which rows Polars accepts,
the others are replaced by a harmless literal before ``Cast``, and magnitudes ``Cast``
cannot take are computed separately (the exact decimal exponent from ``StringSplit``
digit counts decides +-inf / +-0 or a rescaled parse).
``str.strptime`` mirrors chrono's grammar for fixed ISO formats (ASCII whitespace before
numeric fields, 1-2 digit fields, signed years, leap second 60) and checks the calendar
date (``2024-02-30`` and month 13 are rejected) with integer arithmetic.

**TableLookup.** ``LabelEncoder`` per key column, a mixed-radix code for composite keys,
then one ``LabelEncoder`` to the table row (``len(table)`` when unmatched).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from skiln.ir.diagnostics import DiagnosticCode
from skiln.ir.graph import TIME_UNITS, IRNode, Value, _broadcast
from skiln.ir.types import STRING_NULL, DType

if TYPE_CHECKING:
    from skiln.backend.legalizer import _Lowering

# ============================================================================ constants

ATAN_COEFFS = (
    -3.3333333333330150807e-1,
    1.9999999999088967383e-1,
    -1.4285714195262205853e-1,
    1.1111106653621327803e-1,
    -9.0907824132014677715e-2,
    7.6900683100150495193e-2,
    -6.6411212645502029641e-2,
    5.6925393197830862545e-2,
    -4.3590960474496017356e-2,
    2.125985232299363103e-2,
)
"""P(z) in ``atan(u) = u + u z P(z)`` on ``|u| <= tan(pi/8)`` (``spikes/remez_atan.py``)."""
TAN_PI_8 = 0.41421356237309503
PI_HI, PI_LO = 3.141592653589793, 1.2246467991473532e-16
PI_2_HI, PI_2_LO = 1.5707963267948966, 6.123233995736766e-17
PI_4_HI, PI_4_LO = 0.7853981633974483, 3.061616997868383e-17

INT64_MIN = int(np.iinfo(np.int64).min)
LOOKUP_ROWS_WARNING = 100_000
LOOKUP_BYTES_WARNING = 10 * 2**20

WS = r"[\t\n\v\f\r ]"
"""ASCII whitespace: what chrono skips before a numeric field and ``Cast`` skips too.

# shortcut: chrono also skips non-ASCII Unicode whitespace (U+00A0, U+2000, ...) before
date fields; ``Cast`` cannot, so such strings parse as null. Upgrade if real data has
them (a per-character ``StringSplit`` chain would strip them).
"""

# ============================================================================ helpers


class _B:
    """Terse emission of legal nodes inside one lowering rule."""

    def __init__(self, lw: _Lowering) -> None:
        self.lw = lw

    def __call__(self, op: str, *inputs: Value, dtype: DType | None = None, **attrs: Any) -> Value:
        ref = [v for v in (inputs[1:] if op == "Where" else inputs) if v.name]
        shape = _broadcast(*(v.shape for v in inputs)) if inputs else ()
        return self.lw.emit(
            op, list(inputs), attrs or None, dtype=dtype or ref[0].dtype, shape=shape
        )

    def c(self, value: Any, dtype: DType) -> Value:
        return self.lw.const(value, dtype)

    def f(self, value: float) -> Value:
        return self.c(value, DType.FLOAT64)

    def i(self, value: int) -> Value:
        return self.c(value, DType.INT64)

    def s(self, value: str) -> Value:
        return self.lw.out.const(np.array(value, dtype=object))

    def cast(self, x: Value, dtype: DType) -> Value:
        return self.lw.cast(x, dtype)

    def bool_(self, op: str, *inputs: Value, **attrs: Any) -> Value:
        return self(op, *inputs, dtype=DType.BOOL, **attrs)

    def where(self, cond: Value, a: Value, b: Value) -> Value:
        return self("Where", cond, a, b)

    def all_(self, *conds: Value) -> Value:
        out = conds[0]
        for c in conds[1:]:
            out = self.bool_("And", out, c)
        return out

    def any_(self, *conds: Value) -> Value:
        out = conds[0]
        for c in conds[1:]:
            out = self.bool_("Or", out, c)
        return out

    def match(self, s: Value, pattern: str) -> Value:
        return self.bool_("RegexFullMatch", s, pattern=pattern)

    def floor_div(self, a: Value, b: int) -> Value:
        """``a // b`` for int64 ``a`` and a positive constant ``b`` (Python floor semantics)."""
        bb = self.i(b)
        return self("Div", self("Sub", a, self("Mod", a, bb, fmod=0)), bb)

    def squeeze1(self, x: Value) -> Value:
        return self.lw.emit("Squeeze", [x, self.lw.ints([1])], shape=x.shape[:1])

    def unsqueeze1(self, x: Value) -> Value:
        return self.lw.emit("Unsqueeze", [x, self.lw.ints([1])], shape=(*x.shape, 1))


def _out(lw: _Lowering, node: IRNode, value: Value) -> None:
    """Bind ``value`` to the node's declared output (one ``Identity``)."""
    lw.emit("Identity", [value], out=node.outputs[0])


# ============================================================================ atan family


def atan64(b: _B, x: Value) -> Value:
    """float64 ``atan(x)``; ``atan(-0.0) = -0.0`` and ``atan(+-inf) = +-pi/2``."""
    return b("Mul", _atan_abs(b, b("Abs", x)), _sign(b, x))


def _atan_abs(b: _B, a: Value) -> Value:
    """``atan(a)`` for ``a >= 0`` (or NaN)."""
    one = b.f(1.0)
    big = b.bool_("Greater", a, one)
    t = b.where(big, b("Div", one, a), a)
    mid = b.bool_("Greater", t, b.f(TAN_PI_8))
    u = b.where(mid, b("Div", b("Sub", t, one), b("Add", t, one)), t)
    z = b("Mul", u, u)
    p = b.f(ATAN_COEFFS[-1])
    for coeff in ATAN_COEFFS[-2::-1]:
        p = b("Add", b("Mul", p, z), b.f(coeff))
    r = b("Add", u, b("Mul", u, b("Mul", z, p)))
    r = b.where(mid, b("Add", b.f(PI_4_HI), b("Add", b.f(PI_4_LO), r)), r)
    return b.where(big, b("Sub", b.f(PI_2_HI), b("Sub", r, b.f(PI_2_LO))), r)


def _sign_bit(b: _B, x: Value) -> Value:
    """``x < 0`` or ``x == -0.0`` (``1 / -0.0 = -inf``)."""
    zero = b.f(0.0)
    neg_zero = b.all_(b.bool_("Equal", x, zero), b.bool_("Less", b("Div", b.f(1.0), x), zero))
    return b.any_(b.bool_("Less", x, zero), neg_zero)


def _sign(b: _B, x: Value) -> Value:
    """-1.0 where ``x`` has its sign bit set, else 1.0.

    Signs are applied by multiplication: ONNX Runtime's ``Where`` returns +0.0 when it
    selects a -0.0.
    """
    return b.where(_sign_bit(b, x), b.f(-1.0), b.f(1.0))


def atan2_64(b: _B, y: Value, x: Value) -> Value:
    ay, ax = b("Abs", y), b("Abs", x)
    theta = _atan_abs(b, b("Div", ay, ax))  # 0/0 and inf/inf are NaN: fixed below
    both_inf = b.all_(b.bool_("IsInf", ay), b.bool_("IsInf", ax))
    zero = b.f(0.0)
    both_zero = b.all_(b.bool_("Equal", ay, zero), b.bool_("Equal", ax, zero))
    theta = b.where(both_inf, b.f(PI_4_HI), b.where(both_zero, zero, theta))
    theta = b.where(_sign_bit(b, x), b("Sub", b.f(PI_HI), b("Sub", theta, b.f(PI_LO))), theta)
    return b("Mul", theta, _sign(b, y))


def _in_float64(
    lw: _Lowering, node: IRNode, compute: Callable[[_B, Sequence[Value]], Value]
) -> None:
    """Run ``compute`` in float64 (float32 inputs are widened and the result narrowed)."""
    b = _B(lw)
    dtype = node.inputs[0].dtype
    xs = [v if v.dtype is DType.FLOAT64 else b.cast(v, DType.FLOAT64) for v in node.inputs]
    y = compute(b, xs)
    if dtype is not DType.FLOAT64:
        y = b.cast(y, dtype)
    _out(lw, node, y)


def _inverse_trig(lw: _Lowering, node: IRNode) -> None:
    (x,) = node.inputs
    if x.dtype is DType.FLOAT32:  # ONNX Runtime has float32 kernels
        lw.emit(node.op, [x], out=node.outputs[0])
        return

    def compute(b: _B, xs: Sequence[Value]) -> Value:
        (v,) = xs
        one = b.f(1.0)
        if node.op == "Atan":
            return atan64(b, v)
        if node.op == "Asin":
            den = b("Sqrt", b("Mul", b("Sub", one, v), b("Add", one, v)))
            return atan64(b, b("Div", v, den))
        ratio = b("Div", b("Sub", one, v), b("Add", one, v))
        return b("Mul", b.f(2.0), atan64(b, b("Sqrt", ratio)))

    _in_float64(lw, node, compute)


def _atan2(lw: _Lowering, node: IRNode) -> None:
    _in_float64(lw, node, lambda b, xs: atan2_64(b, xs[0], xs[1]))


# ============================================================================ calendar


def civil_from_days(b: _B, days: Value) -> tuple[Value, Value, Value]:
    """(year, month, day) of int64 days since 1970-01-01 (Hinnant's algorithm)."""
    z = b("Add", days, b.i(719468))
    era = b.floor_div(z, 146097)
    doe = b("Sub", z, b("Mul", era, b.i(146097)))  # [0, 146096]
    yoe = b(
        "Div",
        b(
            "Sub",
            b("Add", b("Sub", doe, b("Div", doe, b.i(1460))), b("Div", doe, b.i(36524))),
            b("Div", doe, b.i(146096)),
        ),
        b.i(365),
    )
    doy = b(
        "Sub",
        doe,
        b("Sub", b("Add", b("Mul", yoe, b.i(365)), b("Div", yoe, b.i(4))), b("Div", yoe, b.i(100))),
    )
    mp = b("Div", b("Add", b("Mul", doy, b.i(5)), b.i(2)), b.i(153))
    day = b(
        "Add", b("Sub", doy, b("Div", b("Add", b("Mul", mp, b.i(153)), b.i(2)), b.i(5))), b.i(1)
    )
    month = b("Add", mp, b.where(b.bool_("Less", mp, b.i(10)), b.i(3), b.i(-9)))
    early = b.cast(b.bool_("LessOrEqual", month, b.i(2)), DType.INT64)
    year = b("Add", b("Add", yoe, b("Mul", era, b.i(400))), early)
    return year, month, day


def days_from_civil(b: _B, year: Value, month: Value, day: Value) -> Value:
    """int64 days since 1970-01-01 of a valid (year, month, day)."""
    y = b("Sub", year, b.cast(b.bool_("LessOrEqual", month, b.i(2)), DType.INT64))
    era = b.floor_div(y, 400)
    yoe = b("Sub", y, b("Mul", era, b.i(400)))
    mp = b("Add", month, b.where(b.bool_("Greater", month, b.i(2)), b.i(-3), b.i(9)))
    doy = b(
        "Add", b("Div", b("Add", b("Mul", mp, b.i(153)), b.i(2)), b.i(5)), b("Sub", day, b.i(1))
    )
    doe = b(
        "Add",
        b("Sub", b("Add", b("Mul", yoe, b.i(365)), b("Div", yoe, b.i(4))), b("Div", yoe, b.i(100))),
        doy,
    )
    return b("Sub", b("Add", b("Mul", era, b.i(146097)), doe), b.i(719468))


def _calendar_field(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    (t,), field, unit = node.inputs, node.attrs["field"], node.attrs["unit"]
    per_day = TIME_UNITS[unit]
    days = t if per_day == 1 else b.floor_div(t, per_day)
    if field in ("hour", "minute", "second"):
        if per_day == 1:
            raise _unsupported(f"a Date has no {field}")
        of_day = b("Sub", t, b("Mul", days, b.i(per_day)))  # [0, per_day)
        per = per_day // {"hour": 24, "minute": 1440, "second": 86400}[field]
        value = b("Div", of_day, b.i(per))
        result = value if field == "hour" else b("Mod", value, b.i(60), fmod=0)
    elif field == "days":
        result = days
    elif field == "weekday":
        result = b("Add", b("Mod", b("Add", days, b.i(3)), b.i(7), fmod=0), b.i(1))
    else:
        year, month, day = civil_from_days(b, days)
        if field == "ordinal_day":
            jan1 = days_from_civil(b, year, b.i(1), b.i(1))
            result = b("Add", b("Sub", days, jan1), b.i(1))
        else:
            result = {"year": year, "month": month, "day": day}[field]
    _out(lw, node, result)


def _days_from_civil(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    _out(lw, node, days_from_civil(b, *node.inputs))


def _unsupported(message: str, fix_hint: str | None = None) -> Exception:
    from skiln.backend.legalizer import _Unsupported

    return _Unsupported(message, fix_hint)


# ============================================================================ strings


def _regex_full_match(lw: _Lowering, node: IRNode) -> None:
    lw.emit(
        "RegexFullMatch", list(node.inputs), {"pattern": node.attrs["pattern"]}, out=node.outputs[0]
    )


def _string_concat(lw: _Lowering, node: IRNode) -> None:
    lw.emit("StringConcat", list(node.inputs), out=node.outputs[0])


def split_get(b: _B, s: Value, delimiter: str, index: int) -> Value:
    """``s.split(delimiter)[index]`` (Python semantics), ``STRING_NULL`` if out of range."""
    lw = b.lw
    n = s.shape[0] if s.shape else None
    parts, count = _split_parts(b, s, delimiter)
    # ONNX Runtime splits "" into no parts; Python (and Polars) into [""]
    count = b.where(b.bool_("Equal", s, b.s("")), b.i(1), count)
    width = max(index + 1, 1)
    padded = _pad_columns(b, s, parts, "", width)
    k = b.i(index) if index >= 0 else b("Add", count, b.i(index))  # broadcasts to [N]
    ok = b.all_(
        b.bool_("Not", b.bool_("Equal", s, b.s(STRING_NULL))),  # ":" splits the null token
        b.bool_("GreaterOrEqual", k, b.i(0)),
        b.bool_("Less", k, count),
    )
    safe = b.where(ok, k, b.i(0))
    got = lw.emit("GatherElements", [padded, b.unsqueeze1(safe)], {"axis": 1}, shape=(n, 1))
    return b.where(ok, b.squeeze1(got), b.s(STRING_NULL))


def _string_split_get(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    _out(lw, node, split_get(b, node.inputs[0], node.attrs["delimiter"], node.attrs["index"]))


# ---------------------------------------------------------------------------- numbers

FLOAT_SYNTAX = r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|(?i:nan|inf|infinity))"
"""Every string Polars' ``cast(Float64, strict=False)`` accepts (no whitespace, no hex)."""
_SPECIAL = r"[+-]?(?i:nan|inf|infinity)"
_ZERO = r"[+-]?(?:0+\.?0*|0*\.0+)(?:[eE][+-]?\d+)?"
_EXPONENT_CLAMP = 10**18
"""Exponents beyond this (a string of ~10**18 digits could compensate) saturate."""
_HI_EDGE = float(Fraction(2**1024 - 2**970, 10))
"""round(M / 10), M the smallest value that rounds to +inf: v / 10 rounding below it
proves v finite."""
_LO_EDGE = float(Fraction(2) ** -1022 * 10**20)
"""round(DBL_MIN * 1e20): v * 1e20 rounding above it proves v normal."""


def int_pattern(lo: int, hi: int) -> str:
    """Strings Polars' ``cast(Int*, strict=False)`` accepts for the range ``[lo, hi]``."""
    pos = rf"\+?0*{_le_digits(str(hi))}"
    if lo >= 0:
        return pos
    return rf"(?:{pos}|-0*{_le_digits(str(-lo))})"


def _le_digits(bound: str) -> str:
    """Digit strings (no leading zeros required) whose value is ``<= bound``."""
    k = len(bound)
    alts = [rf"\d{{1,{k - 1}}}"] if k > 1 else []
    for i, ch in enumerate(bound):
        d = int(ch)
        lo = 1 if i == 0 else 0
        if d > lo:
            rest = rf"\d{{{k - i - 1}}}" if k - i - 1 else ""
            alts.append(f"{bound[:i]}[{lo}-{d - 1}]{rest}")
    alts.append(bound)
    if k == 1:
        alts = [f"[0-{bound}]"]
    return "(?:" + "|".join(alts) + ")"


def number_pattern(to: DType, lo: int | None = None, hi: int | None = None) -> str:
    """The rows ``ParseNumber(to=...)`` turns into a value (others are null in Polars)."""
    if to in (DType.FLOAT64, DType.FLOAT32):
        return FLOAT_SYNTAX
    assert lo is not None and hi is not None
    return int_pattern(lo, hi)


def parse_float(b: _B, s: Value) -> Value:
    """float64 of the Polars-valid float strings in ``s`` (NaN elsewhere).

    ``Cast`` (``std::stod``) is correctly rounded but throws outside the normal range, so
    the decimal exponent ``T`` of the leading significant digit is computed exactly first
    (digit counts by ``StringSplit``, any number of digits and zeros): ``|T| <= 307`` casts
    the string itself, ``T >= 309`` is +-inf and ``T <= -325`` is +-0. ``T = 308`` and
    ``-324 <= T <= -308`` cast the string when a rescaled parse ``q`` proves it in range,
    else return ``q`` scaled back. # shortcut: that fallback rounds twice (<= 1 ulp off
    Polars within an ulp of the float64 maximum, at or just above DBL_MIN, and for
    subnormals).
    """
    lit = b.s
    neg = b.match(s, "-(?s:.*)")
    special = b.match(s, _SPECIAL)
    zero = b.match(s, _ZERO)
    number = b.all_(b.match(s, FLOAT_SYNTAX), b.bool_("Not", special), b.bool_("Not", zero))
    src = b.where(number, s, lit("1"))  # non-zero, no special: [+-]I[.F][(e|E)X]
    mant = split_get(b, split_get(b, src, "e", 0), "E", 0)
    lower, upper = b.match(src, ".*e.*"), b.match(src, ".*E.*")
    expo = b.where(lower, split_get(b, src, "e", 1), split_get(b, src, "E", -1))
    expo = b.where(b.any_(lower, upper), expo, lit("0"))
    clamp = b.where(b.match(expo, "-.*"), lit(f"-{_EXPONENT_CLAMP}"), lit(f"{_EXPONENT_CLAMP}"))
    e = b.cast(b.where(b.match(expo, r"[+-]?0*\d{1,18}"), expo, clamp), DType.INT64)
    unsigned = split_get(b, split_get(b, mant, "-", -1), "+", -1)
    dotted = b("StringConcat", unsigned, lit("."))  # "12" -> "12." so field 1 always exists
    int_part, frac = split_get(b, dotted, ".", 0), split_get(b, dotted, ".", 1)
    has_int = b.bool_("Not", b.match(int_part, "0*"))
    one = lit("1")
    int_lead = b(
        "Sub",
        _digit_count(b, int_part),
        b("Add", _leading_zeros(b, b.where(has_int, int_part, one)), b.i(1)),
    )
    frac_lead = b("Neg", b("Add", _leading_zeros(b, b.where(has_int, one, frac)), b.i(1)))
    lead = b.where(has_int, int_lead, frac_lead)  # mant = r * 10**lead, 1 <= |r| < 10
    t = b("Add", lead, e)

    def between(lo: int, hi: int) -> Value:
        return b.all_(b.bool_("GreaterOrEqual", t, b.i(lo)), b.bool_("LessOrEqual", t, b.i(hi)))

    hi_edge, lo_edge = b.bool_("Equal", t, b.i(308)), between(-324, -308)
    # q = v / 10 (T = 308), v * 1e20 (lo edge) or r (elsewhere): always a normal float
    shift = b.where(hi_edge, b.i(307), b.where(lo_edge, b("Add", t, b.i(20)), b.i(0)))
    q_exp = b.cast(b("Sub", shift, lead), DType.STRING)
    q = b.cast(b("StringConcat", b("StringConcat", mant, lit("e")), q_exp), DType.FLOAT64)
    aq = b("Abs", q)
    castable = b.any_(
        between(-307, 307),
        b.all_(hi_edge, b.bool_("Less", aq, b.f(_HI_EDGE))),
        b.all_(lo_edge, b.bool_("Greater", aq, b.f(_LO_EDGE))),
    )
    castable = b.any_(b.all_(number, castable), special)
    direct = b("Abs", b.cast(b.where(castable, s, lit("0")), DType.FLOAT64))
    out_of_range = b.where(b.bool_("Greater", t, b.i(0)), b.f(math.inf), b.f(0.0))
    rescaled = b.where(hi_edge, b("Mul", aq, b.f(10.0)), b("Mul", aq, b.f(1e-20)))
    magnitude = b.where(b.any_(hi_edge, lo_edge), rescaled, out_of_range)
    magnitude = b.where(castable, direct, b.where(number, magnitude, b.f(math.nan)))
    magnitude = b.where(zero, b.f(0.0), magnitude)
    return b("Mul", magnitude, b.where(neg, b.f(-1.0), b.f(1.0)))  # Where drops -0.0's sign


def _split_parts(b: _B, s: Value, delimiter: str) -> tuple[Value, Value]:
    """``StringSplit``: ``[N, W]`` parts (padded with "") and ``[N]`` counts."""
    lw = b.lw
    n = s.shape[0] if s.shape else None
    parts = lw.out.fresh_value(DType.STRING, (n, None))
    count = lw.out.fresh_value(DType.INT64, s.shape)
    lw.emit_multi("StringSplit", [s], {"delimiter": delimiter}, [parts, count])
    return parts, count


def _digit_count(b: _B, digits: Value) -> Value:
    """``len(digits)`` of a digit string: one more part per occurrence of each digit."""
    total = b.i(-10)
    for d in "0123456789":
        total = b("Add", total, _split_parts(b, digits, d)[1])
    return b.where(b.bool_("Equal", digits, b.s("")), b.i(0), total)  # "" has no parts


def _leading_zeros(b: _B, digits: Value) -> Value:
    """Leading "0"s of a digit string holding a non-zero digit: the index of the first
    non-empty part of ``split("0")``."""
    parts, _ = _split_parts(b, digits, "0")
    padded = _pad_columns(b, digits, parts, "x", 1)  # never [N, 0]
    filled = b.cast(b.bool_("Not", b.bool_("Equal", padded, b.s(""))), DType.INT32)
    return b.lw.emit(
        "ArgMax", [filled], {"axis": 1, "keepdims": 0}, dtype=DType.INT64, shape=digits.shape
    )


def _pad_columns(b: _B, s: Value, parts: Value, fill: str, width: int) -> Value:
    """``parts`` (``[N, W]``, one row per ``s``) with ``width`` ``fill`` columns appended."""
    lw = b.lw
    n = s.shape[0] if s.shape else None
    shape = lw.emit(
        "Concat",
        [lw.emit("Shape", [s], dtype=DType.INT64, shape=(1,)), lw.ints([width])],
        {"axis": 0},
        shape=(2,),
    )
    pad = lw.emit(
        "Expand", [lw.out.const(np.full((1, width), fill, dtype=object)), shape], shape=(n, width)
    )
    return lw.emit("Concat", [parts, pad], {"axis": 1}, shape=(n, None))


def _parse_number(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    (s,), to = node.inputs, DType(node.attrs["to"])
    if to is DType.INT64:
        valid = b.match(s, int_pattern(node.attrs["lo"], node.attrs["hi"]))
        out = b.cast(b.where(valid, s, b.s("0")), DType.INT64)
    else:
        out = parse_float(b, s)
        if to is DType.FLOAT32:
            out = b.cast(out, DType.FLOAT32)
    _out(lw, node, out)


# ---------------------------------------------------------------------------- datetimes

_YEAR = rf"{WS}*(?:[+-]0*\d{{1,7}}|\d{{1,4}})"
_FIELD = rf"{WS}*\d{{1,2}}"
_DATE = rf"{_YEAR}-{_FIELD}-"
_DAY_HOUR = rf"(?:{WS}*\d{{1,2}}{WS}+\d{{1,2}}|{WS}*\d\d\d{{1,2}})"
_HMS = rf"{_FIELD}:{_FIELD}:{_FIELD}"
DATETIME_FORMATS: dict[str, str] = {
    "%Y-%m-%d": rf"{_DATE}{_FIELD}",
    "%Y-%m-%d %H:%M:%S": rf"{_DATE}{_DAY_HOUR}:{_FIELD}:{_FIELD}",
    "%Y-%m-%dT%H:%M:%S": rf"{_DATE}{_FIELD}T{_HMS}",
    "%Y-%m-%d %H:%M:%SZ": rf"{_DATE}{_DAY_HOUR}:{_FIELD}:{_FIELD}Z",
    "%Y-%m-%dT%H:%M:%SZ": rf"{_DATE}{_FIELD}T{_HMS}Z",
}
"""Supported ``str.strptime`` formats -> the chrono grammar they accept (as RE2)."""
_DUMMY = {
    "%Y-%m-%d": "1970-01-01",
    "%Y-%m-%d %H:%M:%S": "1970-01-01 00:00:00",
    "%Y-%m-%dT%H:%M:%S": "1970-01-01T00:00:00",
    "%Y-%m-%d %H:%M:%SZ": "1970-01-01 00:00:00Z",
    "%Y-%m-%dT%H:%M:%SZ": "1970-01-01T00:00:00Z",
}
YEAR_RANGE = (-262143, 262142)
"""chrono's ``NaiveDate`` range: Polars returns null outside it."""
_MONTH_DAYS = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)


def parse_datetime(b: _B, s: Value, fmt: str, unit: str) -> Value:
    """int64 epoch in ``unit`` of ``s`` parsed with ``fmt``; ``INT64_MIN`` if invalid."""
    pattern = DATETIME_FORMATS[fmt]
    ok = b.match(s, pattern)
    src = b.where(ok, s, b.s(_DUMMY[fmt]))
    has_time = "%H" in fmt
    if "T" in fmt:
        date_src, time_src = split_get(b, src, "T", 0), split_get(b, src, "T", 1)
    else:
        date_src = time_src = src
    neg = b.match(date_src, rf"{WS}*-(?s:.*)")

    def dash(i: int) -> Value:  # the i-th field after the year (a negative year adds a "-")
        return b.where(neg, split_get(b, date_src, "-", i + 1), split_get(b, date_src, "-", i))

    def to_int(tok: Value) -> Value:  # Cast parses a prefix (stoll): "05 01" -> 5
        return b.cast(tok, DType.INT64)

    year, month = to_int(date_src), to_int(dash(1))
    day_tok = dash(2)
    day = to_int(day_tok)
    zero = b.i(0)
    hour = minute = second = zero
    if has_time:
        minute = to_int(split_get(b, time_src, ":", 1))
        second = to_int(split_get(b, time_src, ":", 2))
        if "T" in fmt:
            hour = to_int(time_src)
        else:  # "<day><ws+><hour>" or adjacent digits "dhh"/"ddhh" (chrono's greedy %d)
            adj4 = b.match(day_tok, rf"{WS}*\d{{4}}(?s:.*)")
            adj3 = b.match(day_tok, rf"{WS}*\d{{3}}:(?s:.*)")
            hour_tok = split_get(b, day_tok, ":", 0)
            for ch in " \t\n\v\f\r":
                hour_tok = split_get(b, hour_tok, ch, -1)
            spaced_hour = to_int(hour_tok)
            day = b.where(adj4, b("Div", day, b.i(100)), b.where(adj3, b("Div", day, b.i(10)), day))
            v = to_int(day_tok)
            hour = b.where(
                adj4,
                b("Mod", v, b.i(100), fmod=0),
                b.where(adj3, b("Mod", v, b.i(10), fmod=0), spaced_hour),
            )
    leap = b.any_(
        b.all_(
            b.bool_("Equal", b("Mod", year, b.i(4), fmod=0), zero),
            b.bool_("Not", b.bool_("Equal", b("Mod", year, b.i(100), fmod=0), zero)),
        ),
        b.bool_("Equal", b("Mod", year, b.i(400), fmod=0), zero),
    )
    month_ok = b.all_(
        b.bool_("GreaterOrEqual", month, b.i(1)), b.bool_("LessOrEqual", month, b.i(12))
    )
    safe_month = b.where(month_ok, month, zero)
    dim = b("Gather", b.lw.const(_MONTH_DAYS, DType.INT64), safe_month, axis=0)
    dim = b("Add", dim, b.cast(b.all_(leap, b.bool_("Equal", month, b.i(2))), DType.INT64))
    valid = b.all_(
        ok,
        month_ok,
        b.bool_("GreaterOrEqual", day, b.i(1)),
        b.bool_("LessOrEqual", day, dim),
        b.bool_("LessOrEqual", hour, b.i(23)),
        b.bool_("LessOrEqual", minute, b.i(59)),
        b.bool_("LessOrEqual", second, b.i(60)),
        b.bool_("GreaterOrEqual", year, b.i(YEAR_RANGE[0])),
        b.bool_("LessOrEqual", year, b.i(YEAR_RANGE[1])),
    )
    safe_day = b.where(valid, day, b.i(1))
    days = days_from_civil(b, year, b.where(valid, month, b.i(1)), safe_day)
    per_day = TIME_UNITS[unit]
    total = days if per_day == 1 else b("Mul", days, b.i(per_day))
    if has_time and per_day > 1:
        secs = b(
            "Add",
            b("Add", b("Mul", hour, b.i(3600)), b("Mul", minute, b.i(60))),
            second,
        )
        total = b("Add", total, b("Mul", secs, b.i(per_day // 86400)))
    return b.where(valid, total, b.i(INT64_MIN))


def _parse_datetime(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    fmt = node.attrs["format"]
    if fmt not in DATETIME_FORMATS:
        raise _unsupported(f"strptime format {fmt!r} is not supported")
    _out(lw, node, parse_datetime(b, node.inputs[0], fmt, node.attrs["unit"]))


# ============================================================================ TableLookup


def _table_lookup(lw: _Lowering, node: IRNode) -> None:
    b = _B(lw)
    tables: tuple[np.ndarray[Any, Any], ...] = node.attrs["keys"]
    n = len(tables[0])
    payload = int(node.attrs.get("payload_bytes", 0)) + sum(_nbytes(t) for t in tables)
    if n > LOOKUP_ROWS_WARNING or payload > LOOKUP_BYTES_WARNING:
        lw.warn(
            DiagnosticCode.LOOKUP_TABLE_SIZE,
            f"embedded lookup table has {n} rows (~{payload / 2**20:.1f} MiB); it is stored "
            "inside model.onnx and loaded with every session",
            "keep static join/replace tables small (< 100,000 rows, < 10 MiB), or join "
            "large tables before calling the model",
        )
    if len(tables) == 1:
        (key,) = node.inputs
        _out(lw, node, _encode(b, key, tables[0], np.arange(n, dtype=np.int64), n))
        return
    combined = np.zeros(n, dtype=np.int64)
    code = None
    stride = 1
    for key, table in zip(node.inputs, tables, strict=True):
        uniq = _unique(table)
        index = {v: i for i, v in enumerate(uniq.tolist())}
        radix = len(uniq) + 1
        part = _encode(b, key, uniq, np.arange(len(uniq), dtype=np.int64), len(uniq))
        term = part if stride == 1 else b("Mul", part, b.i(stride))
        code = term if code is None else b("Add", code, term)
        combined += np.array([index[v] for v in table.tolist()], dtype=np.int64) * stride
        stride *= radix
        if stride > 2**62:
            raise _unsupported("composite lookup key space is too large", "join on fewer keys")
    assert code is not None
    _out(lw, node, _encode(b, code, combined, np.arange(n, dtype=np.int64), n))


def _unique(table: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    seen = dict.fromkeys(table.tolist())
    return np.array(list(seen), dtype=table.dtype)


def _nbytes(arr: np.ndarray[Any, Any]) -> int:
    if arr.dtype == object:
        return sum(len(str(v).encode()) + 8 for v in arr.tolist())
    return int(arr.nbytes)


def _encode(
    b: _B, key: Value, keys: np.ndarray[Any, Any], values: np.ndarray[Any, Any], default: int
) -> Value:
    keys = keys.astype(object) if key.dtype is DType.STRING else keys.astype(np.int64)
    attrs = {
        "keys_tensor": keys,
        "values_tensor": values.astype(np.int64),
        "default_tensor": np.array([default], dtype=np.int64),
    }
    return b.lw.emit("LabelEncoder", [key], attrs, dtype=DType.INT64)


def _sort_rows(lw: _Lowering, node: IRNode) -> None:
    (x,) = node.inputs
    width = x.shape[1]
    assert isinstance(width, int)  # IR type rule
    indices = lw.out.fresh_value(DType.INT64, x.shape)
    k = lw.ints([width])
    lw.emit_multi(
        "TopK", [x, k], {"axis": -1, "largest": 0, "sorted": 1}, [node.outputs[0], indices]
    )


# ============================================================================ registry

RULES: dict[str, Callable[[_Lowering, IRNode], None]] = {
    "Asin": _inverse_trig,
    "Acos": _inverse_trig,
    "Atan": _inverse_trig,
    "Atan2": _atan2,
    "CalendarField": _calendar_field,
    "DaysFromCivil": _days_from_civil,
    "RegexFullMatch": _regex_full_match,
    "StringConcat": _string_concat,
    "StringSplitGet": _string_split_get,
    "ParseNumber": _parse_number,
    "ParseDatetime": _parse_datetime,
    "TableLookup": _table_lookup,
    "SortRows": _sort_rows,
}
