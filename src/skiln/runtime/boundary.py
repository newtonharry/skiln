"""The ingress boundary: string and datetime ops that run before the ONNX graph.

``target="onnx-boundary"`` lifts Polars string mutations ONNX has no op for
(``str.slice``, ``str.replace``, ``str.strip_chars_start``, ``str.len_chars``, ...),
arbitrary-format ``str.strptime`` and time-zone conversions out of the graph. Each lifted
chain reads one raw input column and becomes one extra graph input, computed here from a
declarative spec (``boundary.json``, schema ``BOUNDARY_JSON_SCHEMA_V1``)::

    {"boundary_version": "1.0",
     "string_null": "\\u001fskiln:null\\u001f", "int_null": -9223372036854775808,
     "inputs":  [{"name": "city", "type": "string"}],
     "outputs": [{"name": "skiln:boundary/0", "source": "city", "type": "string",
                  "ops": [{"op": "strip_chars", "side": "both", "characters": null},
                          {"op": "to_lowercase"},
                          {"op": "slice", "offset": 0, "length": 3}]}]}

Value types: ``string`` (graph dtype string, null = ``string_null``), ``int``,
``datetime`` (int64 epoch in ``unit``, UTC-based, with an optional ``time_zone`` for
calendar fields) and ``date`` (int64 days since 1970-01-01); the int64 types use
``int_null`` (``INT64_MIN``) for null. Ops (semantics of Polars 1.44, Rust ``char``
indexing and Unicode 16 case mapping):

======================  ===================  ================================================
op                      type                 parameters
======================  ===================  ================================================
``fill_null``           string -> string     ``value``
``strip_chars``         string -> string     ``side`` (both/start/end), ``characters`` (null:
                                             Unicode ``White_Space``)
``to_lowercase``        string -> string     (full mapping, final sigma)
``to_uppercase``        string -> string
``slice``               string -> string     ``offset`` (negative: from the end), ``length``
``head`` / ``tail``     string -> string     ``n`` (negative: all but ``|n|``)
``replace``             string -> string     ``pattern``, ``value``, ``literal``, ``n`` (-1:
                                             all); regex = the Rust ``regex`` subset that
                                             ``translate_regex`` accepts, ``$1``/``${1}``
                                             replacement references
``len_chars``           string -> int
``strptime``            string -> datetime   ``format`` (chrono), ``to`` (datetime/date),
                        / date               ``unit``, ``time_zone``, ``strict``,
                                             ``ambiguous``
``replace_time_zone``   datetime -> datetime ``time_zone``, ``ambiguous``, ``non_existent``
``convert_time_zone``   datetime -> datetime ``time_zone`` (the instant is unchanged)
``field``               datetime/date -> int ``field``: year, month, day, hour, minute,
                                             second, weekday (ISO), ordinal_day (local time)
``date``                datetime -> date     (local date)
======================  ===================  ================================================

Serving-runtime module: standard library and numpy only.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from skiln.ir.types import STRING_NULL

BOUNDARY_VERSION = "1.0"
INT_NULL = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
WHITESPACE = "".join(
    chr(c)
    for c in (
        *range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
        0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
    )
)  # fmt: skip
"""Unicode ``White_Space`` = Rust's ``char::is_whitespace`` (``str.strip_chars()``)."""
UNITS_PER_SECOND = {"ns": 10**9, "us": 10**6, "ms": 10**3}
FIELDS = ("year", "month", "day", "hour", "minute", "second", "weekday", "ordinal_day")
AMBIGUOUS = ("raise", "earliest", "latest", "null")
NON_EXISTENT = ("raise", "null")


class BoundaryError(ValueError):
    """A boundary spec is malformed, or uses an op the executor cannot reproduce exactly."""


class BoundaryInputError(ValueError):
    """An input row the boundary rejects (as Polars would raise on it)."""


# ============================================================================ case mapping

# Rust (Polars 1.44) maps case with Unicode 16; Python 3.11-3.13 ship Unicode 14-15.1.
# These are the Unicode 16 lowercase pairs Python does not know (all one-to-one).
_LOWER_16 = {
    0x1C89: 0x1C8A, 0xA7CB: 0x264, 0xA7CC: 0xA7CD, 0xA7CE: 0xA7CF, 0xA7D2: 0xA7D3,
    0xA7D4: 0xA7D5, 0xA7DA: 0xA7DB, 0xA7DC: 0x19B,
    **{c: c + 0x20 for c in range(0x10D50, 0x10D66)},
    **{c: c + 0x1B for c in range(0x16EA0, 0x16EB9)},
}  # fmt: skip
_LOWER_TABLE = {k: chr(v) for k, v in _LOWER_16.items()}
_UPPER_TABLE = {v: chr(k) for k, v in _LOWER_16.items()}


def to_lowercase(s: str) -> str:
    return s.lower() if s.isascii() else s.translate(_LOWER_TABLE).lower()


def to_uppercase(s: str) -> str:
    return s.upper() if s.isascii() else s.translate(_UPPER_TABLE).upper()


# ============================================================================ strings


def slice_chars(s: str, offset: int, length: int | None) -> str:
    """Polars ``str.slice``: a negative offset counts from the end; the window is clipped."""
    n = len(s)
    start = offset if offset >= 0 else n + offset
    end = n if length is None else start + length
    start, end = min(max(start, 0), n), min(max(end, 0), n)
    return s[start:end] if start < end else ""


def head_chars(s: str, n: int) -> str:
    return s[:n] if n >= 0 else s[: max(len(s) + n, 0)]


def tail_chars(s: str, n: int) -> str:
    if n >= 0:
        return s[max(len(s) - n, 0) :]
    return s[min(-n, len(s)) :]


def strip_chars(s: str, side: str, characters: str | None) -> str:
    chars = WHITESPACE if characters is None else characters
    if side == "start":
        return s.lstrip(chars)
    if side == "end":
        return s.rstrip(chars)
    return s.strip(chars)


_REGEX_META = frozenset("\\.+*?()|[]{}^$#&-~")
"""``regex_syntax::is_meta_character``: Polars treats a pattern without any as literal."""


def is_literal_pattern(pattern: str) -> bool:
    return not any(c in _REGEX_META for c in pattern)


_DIGITS_16 = "".join(
    f"{chr(lo)}-{chr(lo + n - 1)}"
    for lo, n in (
        (0x10D40, 10), (0x116D0, 20), (0x11BF0, 10), (0x16130, 10), (0x16D70, 10),
        (0x1CCF0, 10), (0x1E5F1, 10),
    )
)  # fmt: skip
"""Unicode 16 ``Nd`` digits that Python 3.11-3.13 (Unicode 14-15.1) ``\\d`` misses."""
_ESCAPED_CONTROL = {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "a": "\a"}
_HEX = re.compile(r"[0-9A-Fa-f]{2}")
_HEX_BRACED = re.compile(r"\{([0-9A-Fa-f]{1,6})\}")
_REPEAT = re.compile(r"\{([0-9]+)(,([0-9]*))?\}")
MAX_REPEAT = 1000
"""Larger counts can exceed Rust ``regex``'s compiled-size limit (Polars then rejects the
pattern) and make an untrusted ``boundary.json`` expensive to run."""


def _unsupported_regex(pattern: str, what: str) -> BoundaryError:
    return BoundaryError(
        f"regex {pattern!r} uses {what}, which skiln does not reproduce exactly outside "
        "Polars (Rust regex); supported: literals, ., [...] classes and ranges, \\d, \\s, "
        "anchors ^ $, groups ( ) (?: ), |, * + ? {n,m} (lazy too)"
    )


def translate_regex(pattern: str) -> str:
    """A Python ``re`` pattern that matches exactly like Rust ``regex`` reads ``pattern``.

    Only a common subset is accepted; anything whose meaning differs between the two
    engines (``\\w``, ``\\b``, inline flags, named groups, Unicode classes, nested or
    set-operation classes, possessive quantifiers) raises ``BoundaryError``.
    """
    out: list[str] = []
    i = 0
    quantifiable = False  # the previous token can take a quantifier
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            piece, i = _escape(pattern, i, in_class=False)
            out.append(piece)
            quantifiable = True
        elif c == "[":
            piece, i = _char_class(pattern, i)
            out.append(piece)
            quantifiable = True
        elif c == "(":
            if pattern.startswith("(?:", i):
                out.append("(?:")
                i += 3
            elif pattern.startswith("(?", i):
                raise _unsupported_regex(pattern, "inline flags or named groups ('(?')")
            else:
                out.append("(")
                i += 1
            quantifiable = False
        elif c in "*+?{":
            if not quantifiable:
                raise _unsupported_regex(pattern, f"a quantifier {c!r} with nothing to repeat")
            if c == "{":
                m = _REPEAT.match(pattern, i)
                if m is None:
                    raise _unsupported_regex(pattern, "a '{' that is not {n}, {n,} or {n,m}")
                if any(int(g) > MAX_REPEAT for g in (m[1], m[3]) if g):
                    raise _unsupported_regex(pattern, f"a repeat count above {MAX_REPEAT}")
                out.append(m[0])
                i = m.end()
            else:
                out.append(c)
                i += 1
            if pattern.startswith("?", i):  # lazy
                out.append("?")
                i += 1
            if i < len(pattern) and pattern[i] in "*+?{":
                raise _unsupported_regex(pattern, "stacked or possessive quantifiers")
            quantifiable = False
        elif c == "^":
            out.append(r"\A")
            i += 1
            quantifiable = False
        elif c == "$":  # Rust: end of text only (Python's $ also matches before a final \n)
            out.append(r"\Z")
            i += 1
            quantifiable = False
        elif c in ".|)":
            out.append(c)
            i += 1
            quantifiable = c != "|"
        else:
            out.append(re.escape(c))
            i += 1
            quantifiable = True
    translated = "".join(out)
    try:
        re.compile(translated)
    except re.error as exc:
        raise BoundaryError(f"regex {pattern!r} is not valid: {exc}") from None
    return translated


def _escape(pattern: str, i: int, *, in_class: bool) -> tuple[str, int]:
    """Translate the escape at ``pattern[i] == '\\\\'``; returns (python, next index)."""
    if i + 1 >= len(pattern):
        raise _unsupported_regex(pattern, "a trailing backslash")
    c = pattern[i + 1]
    if c in _REGEX_META:
        return re.escape(c), i + 2
    if c in _ESCAPED_CONTROL:
        return re.escape(_ESCAPED_CONTROL[c]), i + 2
    if c == "x":
        m = _HEX_BRACED.match(pattern, i + 2) or _HEX.match(pattern, i + 2)
        if m is None:
            raise _unsupported_regex(pattern, "a malformed \\x escape")
        code = int(m[1] if m.re is _HEX_BRACED else m[0], 16)
        if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
            raise _unsupported_regex(pattern, "an invalid code point escape")
        return re.escape(chr(code)), m.end()
    if c == "d" or (c == "D" and not in_class):  # Unicode decimal digits (category Nd)
        body = "\\d" + _DIGITS_16
        return (body if in_class else f"[{'^' if c == 'D' else ''}{body}]"), i + 2
    if c == "s":
        body = "".join(re.escape(ch) for ch in WHITESPACE)
        return (body if in_class else f"[{body}]"), i + 2
    if c == "S" and not in_class:
        return "[^" + "".join(re.escape(ch) for ch in WHITESPACE) + "]", i + 2
    raise _unsupported_regex(pattern, f"the escape \\{c}")


def _char_class(pattern: str, i: int) -> tuple[str, int]:
    """Translate the class starting at ``pattern[i] == '['``."""
    out = ["["]
    j = i + 1
    if pattern.startswith("^", j):
        out.append("^")
        j += 1
    first = True
    while True:
        if j >= len(pattern):
            raise _unsupported_regex(pattern, "an unterminated character class")
        c = pattern[j]
        if c == "]" and not first:
            out.append("]")
            return "".join(out), j + 1
        if c == "[":
            raise _unsupported_regex(pattern, "nested or POSIX classes ('[' inside [...])")
        if pattern.startswith(("&&", "--", "~~", "||"), j):
            raise _unsupported_regex(pattern, "class set operations (&&, --, ~~)")
        if c == "\\":
            piece, j = _escape(pattern, j, in_class=True)
            out.append(piece)
        elif c == "-":
            # a range dash between two items, or a literal at either end
            literal = first or pattern.startswith("]", j + 1)
            out.append(re.escape("-") if literal else "-")
            j += 1
        else:
            out.append(re.escape(c))
            j += 1
        first = False


def rust_matches(rx: re.Pattern[str], s: str, limit: int = -1) -> Iterator[re.Match[str]]:
    """Rust ``regex::find_iter``: an empty match where the previous match ended is skipped
    (Python's ``re.sub`` would report it)."""
    pos, last_end, found = 0, -1, 0
    while pos <= len(s) and found != limit:
        m = rx.search(s, pos)
        if m is None:
            return
        if m.start() == m.end() == last_end:
            pos = m.end() + 1
            continue
        yield m
        found += 1
        last_end = m.end()
        pos = m.end() if m.end() > m.start() else m.end() + 1


_CAP_LETTER = re.compile(r"[0-9A-Za-z_]+")


def expand_replacement(m: re.Match[str], value: str) -> str:
    """Rust ``Captures::expand``: ``$$``, ``$name``/``${name}`` (longest ``[0-9A-Za-z_]+``
    run; unknown or non-participating groups expand to ``""``), a lone ``$`` is literal."""
    out: list[str] = []
    i = 0
    while True:
        j = value.find("$", i)
        if j < 0:
            out.append(value[i:])
            return "".join(out)
        out.append(value[i:j])
        if value.startswith("$$", j):
            out.append("$")
            i = j + 2
            continue
        if value.startswith("${", j):
            close = value.find("}", j + 2)
            if close < 0:
                out.append("$")
                i = j + 1
                continue
            name, i = value[j + 2 : close], close + 1
        else:
            cap = _CAP_LETTER.match(value, j + 1)
            if cap is None:
                out.append("$")
                i = j + 1
                continue
            name, i = cap[0], cap.end()
        if name.isascii() and name.isdigit():
            index = int(name)
            group = m.group(index) if index <= (m.re.groups or 0) else None
            out.append(group or "")
        # named groups are rejected by translate_regex: a name expands to ""


def replace(s: str, pattern: str, value: str, literal: bool, n: int) -> str:
    if literal or is_literal_pattern(pattern):
        return s.replace(pattern, value, n)
    rx = _compiled(pattern)
    out: list[str] = []
    last = 0
    for m in rust_matches(rx, s, n):
        out.append(s[last : m.start()])
        out.append(expand_replacement(m, value))
        last = m.end()
    out.append(s[last:])
    return "".join(out)


@lru_cache(maxsize=256)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(translate_regex(pattern))


# ============================================================================ calendar


def days_from_civil(y: int, m: int, d: int) -> int:
    """Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant)."""
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def civil_from_days(z: int) -> tuple[int, int, int]:
    z += 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return yoe + era * 400 + (m <= 2), m, d


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _days_in_month(y: int, m: int) -> int:
    return (31, 29 if _leap(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m - 1]


_MIN_YEAR, _MAX_YEAR = -262143, 262142
"""chrono's ``NaiveDate`` range (Polars rejects dates outside it)."""


def _wrap64(v: int) -> int:
    """Two's-complement int64 wrap-around (Polars overflows nanosecond epochs silently)."""
    return (v + 2**63) % 2**64 - 2**63


# ============================================================================ time zones


def _zone(name: str) -> _dt.tzinfo:
    if name == "UTC":
        return _dt.UTC
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise BoundaryError(f"unknown time zone {name!r}") from exc


_EPOCH_UTC = _dt.datetime(1970, 1, 1, tzinfo=_dt.UTC)
_TZ_RULES_END = 4_102_444_800 - 1
"""Last second of 2099 (UTC). chrono-tz (Polars) stores each zone's transitions up to
2099 and keeps the last offset forever after; Python's zoneinfo applies DST rules on."""
_TZ_RULES_START = -62_135_596_800 + 86_400
"""0001-01-02 UTC: every zone is on a fixed (LMT) offset well before this."""


def _offset_at(utc_seconds: int, zone: str | None) -> int:
    """UTC offset (seconds) of ``zone`` at an instant, as chrono-tz reports it."""
    if zone in (None, "UTC"):
        return 0
    clamped = min(max(utc_seconds, _TZ_RULES_START), _TZ_RULES_END)
    local = (_EPOCH_UTC + _dt.timedelta(seconds=clamped)).astimezone(_zone(zone))
    offset = local.utcoffset()
    assert offset is not None
    return int(offset.total_seconds())


def _localize(wall_seconds: int, zone: str, ambiguous: str, non_existent: str) -> int | None:
    """UTC seconds of a wall-clock time in ``zone`` (Polars ``replace_time_zone``)."""
    if zone == "UTC":
        return wall_seconds
    # a wall time maps to UTC through an offset in force a day before or after it
    offsets = {_offset_at(wall_seconds + d, zone) for d in (-86_400, 86_400)}
    candidates = sorted(
        wall_seconds - o for o in offsets if _offset_at(wall_seconds - o, zone) == o
    )
    if not candidates:
        if non_existent == "null":
            return None
        raise BoundaryInputError(
            f"datetime {_wall(wall_seconds)} is non-existent in time zone {zone!r}"
        )
    if len(candidates) == 1:
        return candidates[0]
    if ambiguous == "earliest":
        return candidates[0]
    if ambiguous == "latest":
        return candidates[-1]
    if ambiguous == "null":
        return None
    raise BoundaryInputError(f"datetime {_wall(wall_seconds)} is ambiguous in time zone {zone!r}")


def _wall(seconds: int) -> str:
    try:
        return str(_dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=seconds))
    except OverflowError:
        return f"(epoch second {seconds})"


# ============================================================================ strptime


@dataclass(frozen=True)
class _Item:
    kind: str
    """``lit``, ``space``, ``num`` (``field``, ``width``, ``signed``), ``month_name``
    (``long``), ``ampm``, ``frac`` (``width``: 0 = 1-9+ digits; ``dot``; ``optional``)."""
    text: str = ""
    field: str = ""
    width: int = 0
    signed: bool = False
    dot: bool = False
    optional: bool = False


_NUMERIC = {
    "Y": ("year", 4, True), "y": ("year_mod_100", 2, False), "m": ("month", 2, False),
    "d": ("day", 2, False), "e": ("day", 2, False), "j": ("ordinal", 3, False),
    "H": ("hour", 2, False), "k": ("hour", 2, False), "I": ("hour12", 2, False),
    "l": ("hour12", 2, False), "M": ("minute", 2, False), "S": ("second", 2, False),
    "f": ("nanosecond_raw", 9, False),
}  # fmt: skip
_COMPOSITE = {"T": "%H:%M:%S", "D": "%m/%d/%y", "F": "%Y-%m-%d", "R": "%H:%M"}
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_LONG_SUFFIX = (
    "uary", "ruary", "ch", "il", "", "e", "y", "ust", "tember", "ober", "ember", "ember",
)  # fmt: skip


@lru_cache(maxsize=64)
def parse_format(fmt: str) -> tuple[_Item, ...]:
    """chrono ``StrftimeItems`` for the specifiers skiln reproduces; ``BoundaryError`` for
    any other (``%z``, ``%a``, ``%%``, ...) or a format Polars itself rejects."""
    items: list[_Item] = []
    expanded = fmt
    for k, v in _COMPOSITE.items():
        expanded = expanded.replace(f"%{k}", v)
    i = 0
    while i < len(expanded):
        c = expanded[i]
        if c != "%":
            if c in WHITESPACE:
                while i < len(expanded) and expanded[i] in WHITESPACE:
                    i += 1
                items.append(_Item("space"))
                continue
            j = i
            while j < len(expanded) and expanded[j] != "%" and expanded[j] not in WHITESPACE:
                j += 1
            items.append(_Item("lit", text=expanded[i:j]))
            i = j
            continue
        spec = expanded[i + 1 : i + 3]
        if spec.startswith(".") and spec[1:2] == "f":
            items.append(_Item("frac", width=0, dot=True, optional=True))
            i += 3
        elif spec.startswith(".") and expanded[i + 2 : i + 4] in ("3f", "6f", "9f"):
            items.append(_Item("frac", width=int(expanded[i + 2]), dot=True, optional=True))
            i += 4
        elif spec in ("3f", "6f", "9f"):
            items.append(_Item("frac", width=int(spec[0])))
            i += 3
        elif spec[:1] in _NUMERIC:
            field, width, signed = _NUMERIC[spec[0]]
            items.append(_Item("num", field=field, width=width, signed=signed))
            i += 2
        elif spec[:1] in ("b", "h", "B"):
            items.append(_Item("month_name", signed=spec[0] == "B"))
            i += 2
        elif spec[:1] in ("p", "P"):
            items.append(_Item("ampm"))
            i += 2
        elif spec[:1] in ("n", "t"):
            items.append(_Item("space"))
            i += 2
        else:
            raise BoundaryError(
                f"strptime format {fmt!r}: %{spec[:1]} is not supported at the boundary "
                "(supported: %Y %y %m %d %e %j %H %k %I %l %M %S %f %.f %.3f %.6f %.9f "
                "%3f %6f %9f %p %P %b %h %B %T %D %F %R %n %t)"
            )
    fields = [it.field for it in items if it.kind == "num"]
    has = set(fields)
    hour = bool(has & {"hour", "hour12"})
    if hour != ("minute" in has):
        raise BoundaryError(f"strptime format {fmt!r} must have both hour and minute, or neither")
    if ("hour12" in has) != any(it.kind == "ampm" for it in items):
        raise BoundaryError(f"strptime format {fmt!r}: a 12-hour field and %p go together")
    if "year" in has and "year_mod_100" in has:
        raise BoundaryError(f"strptime format {fmt!r} has both %Y and %y")
    if not has & {"year", "year_mod_100"}:
        raise BoundaryError(f"strptime format {fmt!r} has no year")
    month = "month" in has or any(it.kind == "month_name" for it in items)
    if not ((month and "day" in has) or "ordinal" in has):
        raise BoundaryError(f"strptime format {fmt!r} needs a month and day, or %j")
    if ("second" in has or any(it.kind == "frac" for it in items)) and not hour:
        raise BoundaryError(f"strptime format {fmt!r} has seconds without hour and minute")
    if len(fields) != len(has) or sum(it.kind == "month_name" for it in items) > 1:
        raise BoundaryError(f"strptime format {fmt!r} repeats a field")
    return tuple(items)


def _number(s: str, lo: int, hi: int) -> tuple[int, str] | None:
    j = 0
    while j < len(s) and j < hi and "0" <= s[j] <= "9":
        j += 1
    return None if j < lo else (int(s[:j]), s[j:])


_RANGES = {
    "month": (1, 12), "day": (1, 31), "ordinal": (1, 366), "hour": (0, 23),
    "hour12": (1, 12), "minute": (0, 59), "second": (0, 60),
    "nanosecond_raw": (0, 999_999_999), "year_mod_100": (0, 99),
}  # fmt: skip


def strptime(s: str, items: tuple[_Item, ...]) -> tuple[int, int] | None:
    """``(days, nanoseconds of the day)`` of ``s`` read like chrono, or None if invalid.

    The nanoseconds may reach 86_400e9 + (a leap second ``:60`` is the next second).
    """
    f: dict[str, int] = {}
    for it in items:
        if it.kind == "lit":
            if not s.startswith(it.text):
                return None
            s = s[len(it.text) :]
        elif it.kind == "space":
            s = s.lstrip(WHITESPACE)
        elif it.kind == "num":
            s = s.lstrip(WHITESPACE)
            if it.signed and s[:1] in ("+", "-"):
                read = _number(s[1:], 1, 10**9)
                if read is None:
                    return None
                v, s = (-read[0] if s[0] == "-" else read[0]), read[1]
            else:
                read = _number(s, 1, it.width)
                if read is None:
                    return None
                v, s = read
            lo, hi = _RANGES.get(it.field, (-(2**31), 2**31 - 1))
            if not lo <= v <= hi:
                return None
            f[it.field] = v
        elif it.kind == "month_name":
            head = s[:3]
            if len(head) < 3 or not head.isascii() or head.lower() not in _MONTHS:
                return None
            month0 = _MONTHS.index(head.lower())
            s = s[3:]
            suffix = _LONG_SUFFIX[month0]
            window = s[: len(suffix)]
            if it.signed and suffix and window.isascii() and window.lower() == suffix:
                s = s[len(suffix) :]
            f["month"] = month0 + 1
        elif it.kind == "ampm":
            pair = s[:2]
            if len(pair) < 2 or not pair.isascii() or pair.lower() not in ("am", "pm"):
                return None
            f["pm"] = int(pair.lower() == "pm")
            s = s[2:]
        else:  # frac
            if it.dot:
                if not s.startswith("."):
                    continue  # optional
                s = s[1:]
            if it.width:
                read = _number(s, it.width, it.width)
                if read is None:
                    return None
                f["nanosecond"] = read[0] * 10 ** (9 - it.width)
                s = read[1]
            else:
                read = _number(s, 1, 9)
                if read is None:
                    return None
                digits = len(s) - len(read[1])
                f["nanosecond"] = read[0] * 10 ** (9 - digits)
                s = read[1].lstrip("0123456789")
    if s:
        return None
    return _resolve(f)


def _resolve(f: dict[str, int]) -> tuple[int, int] | None:
    if "year" in f:
        year = f["year"]
    else:
        yy = f["year_mod_100"]
        year = yy + (2000 if yy < 70 else 1900)
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        return None
    days = None
    if "month" in f and "day" in f:
        if f["day"] > _days_in_month(year, f["month"]):
            return None
        days = days_from_civil(year, f["month"], f["day"])
    if "ordinal" in f:
        if f["ordinal"] > (366 if _leap(year) else 365):
            return None
        from_ordinal = days_from_civil(year, 1, 1) + f["ordinal"] - 1
        if days is not None and days != from_ordinal:
            return None
        days = from_ordinal
    assert days is not None  # parse_format requires month+day or ordinal
    if "hour" not in f and "hour12" not in f:
        return days, 0
    if "hour12" in f:
        hour = f["hour12"] % 12 + 12 * f["pm"]
    else:
        hour = f["hour"]
        if "pm" in f and f["pm"] != hour // 12:
            return None
    second = f.get("second", 0)
    nano = f.get("nanosecond", f.get("nanosecond_raw", 0))
    if ("nanosecond" in f or "nanosecond_raw" in f) and "second" not in f:
        return None
    return days, ((hour * 60 + f["minute"]) * 60 + second) * 10**9 + nano


@lru_cache(maxsize=64)
def _fast_len(fmt: str) -> int | None:
    """Polars' ``strptime::fmt_len``: the byte length of a fixed-width format, or None."""
    widths = {"Y": 4, "y": 2, "d": 2, "m": 2, "b": 3, "H": 2, "M": 2, "S": 2}
    raw = fmt.encode()
    n = i = 0
    while i < len(raw):
        if raw[i] != ord("%"):
            n, i = n + 1, i + 1
            continue
        spec = chr(raw[i + 1]) if i + 1 < len(raw) else ""
        if spec in ("9", "6", "3"):
            if raw[i + 2 : i + 3] != b"f":
                return None
            n, i = n + int(spec), i + 3
            continue
        if spec not in widths:
            return None
        n, i = n + widths[spec], i + 2
    return n


def _digits(b: bytes) -> int | None:
    return int(b) if b and all(48 <= c <= 57 for c in b) else None


def _fast_strptime(s: str, fmt: str) -> tuple[int, int] | None:
    """Polars' fixed-width ``StrpTimeState::parse`` (tried before chrono); None: fall back.

    It differs from chrono in two places: a leading ``-`` with a ``%Y`` first is a
    negative year, and ``%y`` takes ``"2a"`` as 2 and ``"-1"`` as -1 (year 1999).
    """
    width = _fast_len(fmt)
    if width is None:
        return None
    val, f = s.encode(), fmt.encode()
    offset, negative = 0, False
    if val.startswith(b"-") and f.startswith(b"%Y"):
        offset, negative = 1, True
    if len(val) - offset != width:
        return None
    year, month, day, hour, minute, second, nano = 1, 1, 1, 0, 0, 0, 0
    i = 0
    while i < len(f):
        if f[i] != ord("%"):
            if val[offset] != f[i]:
                return None
            offset, i = offset + 1, i + 1
            continue
        spec = chr(f[i + 1])
        i += 3 if spec in "963" else 2  # %9f / %6f / %3f
        if spec == "y":
            b0, b1 = val[offset : offset + 1], val[offset + 1 : offset + 2]
            if b0.isdigit():
                decade = int(b0 + b1) if b1.isdigit() else int(b0)
            elif b0 == b"-" and b1.isdigit():
                decade = -int(b1)
            else:
                return None
            year = decade + (2000 if decade < 70 else 1900)
            offset += 2
            continue
        if spec == "b":
            abbrev = val[offset : offset + 3].decode("latin-1")
            if abbrev.lower() not in _MONTHS or abbrev != abbrev.title():  # "Jan" only
                return None
            month = _MONTHS.index(abbrev.lower()) + 1
            offset += 3
            continue
        size = 4 if spec == "Y" else 2 if spec in "mdHMS" else int(spec)
        v = _digits(val[offset : offset + size])
        if v is None:
            return None
        offset += size
        if spec == "Y":
            year = -v if negative else v
        elif spec == "m":
            if v > 12:
                return None
            month = v
        elif spec == "d":
            day = v
        elif spec == "H":
            hour = v
        elif spec == "M":
            minute = v
        elif spec == "S":
            second = v
        else:  # %9f / %6f / %3f
            nano = v * 10 ** (9 - size)
    if offset != len(val):
        return None
    if not (_MIN_YEAR <= year <= _MAX_YEAR and 1 <= month <= 12):
        return None
    if not 1 <= day <= _days_in_month(year, month) or hour > 23 or minute > 59 or second > 59:
        return None
    return days_from_civil(year, month, day), ((hour * 60 + minute) * 60 + second) * 10**9 + nano


def parse_datetime(s: str, fmt: str) -> tuple[int, int] | None:
    """Polars ``str.strptime(exact=True)`` of one string: ``(days, nanoseconds of day)``."""
    return _fast_strptime(s, fmt) or strptime(s, parse_format(fmt))


# ============================================================================ spec


_TYPES = ("string", "int", "datetime", "date")


@dataclass(frozen=True)
class VType:
    """A value type flowing through boundary ops."""

    kind: str
    unit: str | None = None
    time_zone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.kind}
        if self.kind == "datetime":
            out |= {"unit": self.unit, "time_zone": self.time_zone}
        return out

    @property
    def is_int64(self) -> bool:
        return self.kind != "string"


def check_op(op: Mapping[str, Any], vtype: VType) -> VType:
    """Validate one op against its input type; returns the output type."""
    name = op.get("op")
    params = {k: v for k, v in op.items() if k != "op"}

    def need(*kinds: str) -> None:
        if vtype.kind not in kinds:
            raise BoundaryError(f"op {name!r} needs a {'/'.join(kinds)} input, got {vtype.kind}")

    def keys(*expected: str) -> None:
        if set(params) != set(expected):
            raise BoundaryError(f"op {name!r} takes {sorted(expected)}, got {sorted(params)}")

    def is_int(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    def zone(v: Any, *, nullable: bool = True) -> None:
        if v is None and nullable:
            return
        if not isinstance(v, str):
            raise BoundaryError(f"op {name!r}: time_zone must be a string")
        _zone(v)

    if name == "fill_null":
        need("string")
        keys("value")
        if not isinstance(params["value"], str) or params["value"] == STRING_NULL:
            raise BoundaryError("fill_null value must be a string")
        return vtype
    if name == "strip_chars":
        need("string")
        keys("side", "characters")
        if params["side"] not in ("both", "start", "end"):
            raise BoundaryError("strip_chars side must be both, start or end")
        if params["characters"] is not None and not isinstance(params["characters"], str):
            raise BoundaryError("strip_chars characters must be a string or null")
        return vtype
    if name in ("to_lowercase", "to_uppercase", "len_chars"):
        need("string")
        keys()
        return VType("int") if name == "len_chars" else vtype
    if name == "slice":
        need("string")
        keys("offset", "length")
        length = params["length"]
        if not is_int(params["offset"]) or not (length is None or (is_int(length) and length >= 0)):
            raise BoundaryError("slice needs an int offset and a length >= 0 (or null)")
        return vtype
    if name in ("head", "tail"):
        need("string")
        keys("n")
        if not is_int(params["n"]):
            raise BoundaryError(f"{name} needs an int n")
        return vtype
    if name == "replace":
        need("string")
        keys("pattern", "value", "literal", "n")
        if not (isinstance(params["pattern"], str) and isinstance(params["value"], str)):
            raise BoundaryError("replace pattern and value must be strings")
        if not isinstance(params["literal"], bool) or not is_int(params["n"]):
            raise BoundaryError("replace needs a bool literal and an int n")
        if params["n"] == 0 or params["n"] < -1:
            raise BoundaryError("replace n must be -1 (all) or >= 1")
        if not (params["literal"] or is_literal_pattern(params["pattern"])):
            translate_regex(params["pattern"])
        return vtype
    if name == "strptime":
        need("string")
        keys("format", "to", "unit", "time_zone", "strict", "ambiguous")
        if not isinstance(params["format"], str):
            raise BoundaryError("strptime format must be a string")
        parse_format(params["format"])
        if not isinstance(params["strict"], bool) or params["ambiguous"] not in AMBIGUOUS:
            raise BoundaryError("strptime needs a bool strict and a valid ambiguous")
        if params["to"] == "date":
            if params["unit"] != "d" or params["time_zone"] is not None:
                raise BoundaryError("strptime to a date has unit 'd' and no time_zone")
            return VType("date")
        if params["to"] != "datetime" or params["unit"] not in UNITS_PER_SECOND:
            raise BoundaryError("strptime to must be datetime (ns/us/ms) or date")
        zone(params["time_zone"])
        return VType("datetime", params["unit"], params["time_zone"])
    if name == "replace_time_zone":
        need("datetime")
        keys("time_zone", "ambiguous", "non_existent")
        zone(params["time_zone"])
        if params["ambiguous"] not in AMBIGUOUS or params["non_existent"] not in NON_EXISTENT:
            raise BoundaryError("replace_time_zone needs a valid ambiguous and non_existent")
        return VType("datetime", vtype.unit, params["time_zone"])
    if name == "convert_time_zone":
        need("datetime")
        keys("time_zone")
        zone(params["time_zone"], nullable=False)
        if vtype.time_zone is None:
            raise BoundaryError("convert_time_zone needs a time-zone-aware datetime")
        return VType("datetime", vtype.unit, params["time_zone"])
    if name == "field":
        need("datetime", "date")
        keys("field")
        if params["field"] not in FIELDS:
            raise BoundaryError(f"field must be one of {list(FIELDS)}")
        if vtype.kind == "date" and params["field"] in ("hour", "minute", "second"):
            raise BoundaryError(f"a date has no {params['field']}")
        return VType("int")
    if name == "date":
        need("datetime")
        keys()
        return VType("date")
    raise BoundaryError(f"unknown boundary op {name!r}")


@dataclass(frozen=True)
class BoundaryOutput:
    name: str
    source: str
    ops: tuple[dict[str, Any], ...]
    vtype: VType

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            **self.vtype.to_dict(),
            "ops": [dict(op) for op in self.ops],
        }


class Boundary:
    """A validated ``boundary.json``: the extra graph inputs computed from raw columns."""

    def __init__(self, inputs: Mapping[str, VType], outputs: Sequence[BoundaryOutput]) -> None:
        self.inputs = dict(inputs)
        self.outputs = tuple(outputs)
        names = [o.name for o in self.outputs]
        if len(set(names)) != len(names) or set(names) & set(self.inputs):
            raise BoundaryError(f"boundary output names must be unique and new: {names}")
        for out in self.outputs:
            if out.source not in self.inputs:
                raise BoundaryError(f"output {out.name!r} reads unknown input {out.source!r}")
            vtype = self.inputs[out.source]
            for op in out.ops:
                vtype = check_op(op, vtype)
            if vtype != out.vtype:
                raise BoundaryError(
                    f"output {out.name!r} declares {out.vtype.to_dict()} but its ops produce "
                    f"{vtype.to_dict()}"
                )

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.outputs)

    # ------------------------------------------------------------------ serialization

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary_version": BOUNDARY_VERSION,
            "string_null": STRING_NULL,
            "int_null": INT_NULL,
            "inputs": [{"name": n, **t.to_dict()} for n, t in self.inputs.items()],
            "outputs": [o.to_dict() for o in self.outputs],
        }

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, 2-space indent, UTF-8, trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: Any) -> Boundary:
        """Strictly parse a spec dict (mirrors ``BOUNDARY_JSON_SCHEMA_V1``)."""
        if not isinstance(data, dict):
            raise BoundaryError("boundary spec must be a JSON object")
        if data.get("boundary_version") != BOUNDARY_VERSION:
            raise BoundaryError(
                f"unsupported boundary_version {data.get('boundary_version')!r}; this skiln "
                f"reads {BOUNDARY_VERSION!r}"
            )
        expected = {"boundary_version", "string_null", "int_null", "inputs", "outputs"}
        if set(data) != expected:
            raise BoundaryError(f"boundary spec must have exactly the keys {sorted(expected)}")
        if data["string_null"] != STRING_NULL or type(data["int_null"]) is not int:
            raise BoundaryError("boundary null encodings do not match this skiln")
        if data["int_null"] != INT_NULL:
            raise BoundaryError("boundary null encodings do not match this skiln")
        if not isinstance(data["inputs"], list) or not isinstance(data["outputs"], list):
            raise BoundaryError("boundary inputs and outputs must be arrays")
        inputs: dict[str, VType] = {}
        for raw in data["inputs"]:
            if not isinstance(raw, dict) or not _name(raw.get("name")):
                raise BoundaryError("each boundary input needs a non-empty string name")
            if raw["name"] in inputs:
                raise BoundaryError(f"boundary input {raw['name']!r} is declared twice")
            inputs[raw["name"]] = _vtype({k: v for k, v in raw.items() if k != "name"})
        outputs = []
        for raw in data["outputs"]:
            if not isinstance(raw, dict):
                raise BoundaryError("each boundary output must be an object")
            fixed = {"name", "source", "ops"}
            if not fixed <= set(raw):
                raise BoundaryError(f"boundary outputs need {sorted(fixed)}")
            if not _name(raw["name"]) or not _name(raw["source"]):
                raise BoundaryError("boundary output name and source must be non-empty strings")
            if not isinstance(raw["ops"], list) or not all(isinstance(o, dict) for o in raw["ops"]):
                raise BoundaryError("boundary output ops must be an array of objects")
            vtype = _vtype({k: v for k, v in raw.items() if k not in fixed})
            outputs.append(
                BoundaryOutput(
                    raw["name"], raw["source"], tuple(dict(o) for o in raw["ops"]), vtype
                )
            )
        return cls(inputs, outputs)

    @classmethod
    def from_json(cls, text: str) -> Boundary:
        try:
            return cls.from_dict(json.loads(text))
        except json.JSONDecodeError as exc:
            raise BoundaryError(f"boundary spec is not valid JSON: {exc}") from exc

    # ------------------------------------------------------------------ execution

    def run(self, columns: Mapping[str, np.ndarray[Any, Any]]) -> dict[str, np.ndarray[Any, Any]]:
        """The extra graph inputs, from the coerced raw input columns.

        String columns hold ``STRING_NULL`` for null and int64 columns ``INT_NULL``, exactly
        as the serving runtime feeds the graph.
        """
        out: dict[str, np.ndarray[Any, Any]] = {}
        for spec in self.outputs:
            source_type = self.inputs[spec.source]
            values = _from_graph(columns[spec.source], source_type)
            vtype = source_type
            for op in spec.ops:
                values = _apply(op, vtype, values)
                vtype = check_op(op, vtype)
            out[spec.name] = _to_graph(values, vtype, spec.name)
        return out


def _name(v: Any) -> bool:
    return isinstance(v, str) and v != ""


def _vtype(raw: dict[str, Any]) -> VType:
    kind = raw.get("type")
    if kind not in _TYPES:
        raise BoundaryError(f"type must be one of {list(_TYPES)}, got {kind!r}")
    if kind == "datetime":
        if set(raw) != {"type", "unit", "time_zone"} or raw["unit"] not in UNITS_PER_SECOND:
            raise BoundaryError("a datetime type needs unit (ns/us/ms) and time_zone")
        if raw["time_zone"] is not None:
            if not isinstance(raw["time_zone"], str):
                raise BoundaryError("time_zone must be a string or null")
            _zone(raw["time_zone"])
        return VType("datetime", raw["unit"], raw["time_zone"])
    if set(raw) != {"type"}:
        raise BoundaryError(f"a {kind} type takes no other keys, got {sorted(raw)}")
    return VType(kind)


def _from_graph(arr: np.ndarray[Any, Any], vtype: VType) -> list[Any]:
    if vtype.kind == "string":
        return [None if v == STRING_NULL else v for v in arr.tolist()]
    return [None if v == INT_NULL else int(v) for v in np.asarray(arr, dtype=np.int64).tolist()]


def _to_graph(values: list[Any], vtype: VType, name: str) -> np.ndarray[Any, Any]:
    if vtype.kind == "string":
        if any(v == STRING_NULL for v in values):
            raise BoundaryInputError(
                f"boundary output {name!r} produced skiln's reserved null token {STRING_NULL!r}"
            )
        out = np.empty(len(values), dtype=object)
        out[:] = [STRING_NULL if v is None else v for v in values]
        return out
    if INT_NULL in values:
        raise BoundaryInputError(
            f"boundary output {name!r} produced a value equal to skiln's int64 null "
            f"{INT_NULL} (an epoch that wrapped around int64)"
        )
    return np.array([INT_NULL if v is None else v for v in values], dtype=np.int64)


def _map(values: list[Any], fn: Callable[[Any], Any]) -> list[Any]:
    return [None if v is None else fn(v) for v in values]


def _apply(op: Mapping[str, Any], vtype: VType, values: list[Any]) -> list[Any]:
    name = op["op"]
    if name == "fill_null":
        return [op["value"] if v is None else v for v in values]
    if name == "strip_chars":
        return _map(values, lambda s: strip_chars(s, op["side"], op["characters"]))
    if name == "to_lowercase":
        return _map(values, to_lowercase)
    if name == "to_uppercase":
        return _map(values, to_uppercase)
    if name == "len_chars":
        return _map(values, len)
    if name == "slice":
        return _map(values, lambda s: slice_chars(s, op["offset"], op["length"]))
    if name == "head":
        return _map(values, lambda s: head_chars(s, op["n"]))
    if name == "tail":
        return _map(values, lambda s: tail_chars(s, op["n"]))
    if name == "replace":
        return _map(
            values, lambda s: replace(s, op["pattern"], op["value"], op["literal"], op["n"])
        )
    if name == "strptime":
        return _strptime(op, values)
    if name == "convert_time_zone":
        return values
    if name == "replace_time_zone":
        return _replace_time_zone(op, vtype, values)
    if name == "field":
        return _map(values, lambda v: _field(v, vtype, op["field"]))
    if name == "date":
        return _map(values, lambda v: _local_seconds(v, vtype) // 86_400)
    raise BoundaryError(f"unknown boundary op {name!r}")  # check_op rejects it first


def _strptime(op: Mapping[str, Any], values: list[Any]) -> list[Any]:
    parse_format(op["format"])  # validates
    out: list[Any] = []
    for s in values:
        parsed = None if s is None else parse_datetime(s, op["format"])
        if parsed is None:
            if s is not None and op["strict"]:
                raise BoundaryInputError(
                    f"string {s!r} does not match strptime format {op['format']!r}"
                )
            out.append(None)
            continue
        days, nanos = parsed
        if op["to"] == "date":
            out.append(days)
            continue
        zone = op["time_zone"]
        if zone not in (None, "UTC"):
            seconds = days * 86_400 + nanos // 10**9
            utc = _localize(seconds, zone, op["ambiguous"], "raise")
            if utc is None:
                if op["strict"]:  # Polars: strict=True turns the null into an error
                    raise BoundaryInputError(
                        f"string {s!r} is an ambiguous wall time in time zone {zone!r} "
                        "(ambiguous='null' with strict=True)"
                    )
                out.append(None)
                continue
            days, nanos = 0, (utc * 10**9) + nanos % 10**9
        out.append(_epoch(days, nanos, op["unit"]))
    return out


def _epoch(days: int, nanos: int, unit: str) -> int:
    """chrono ``timestamp_{nanos,micros,millis}``: floor of the instant in ``unit``."""
    total = days * 86_400 * 10**9 + nanos
    return _wrap64(total // (10**9 // UNITS_PER_SECOND[unit]))


def _split(v: int, unit: str) -> tuple[int, int]:
    """(floor seconds, sub-second ticks) of an epoch in ``unit``."""
    per = UNITS_PER_SECOND[unit]
    return v // per, v % per


def _local_seconds(v: int, vtype: VType) -> int:
    if vtype.kind == "date":
        return v * 86_400
    assert vtype.unit is not None
    seconds, _ = _split(v, vtype.unit)
    return seconds + _offset_at(seconds, vtype.time_zone)


def _replace_time_zone(op: Mapping[str, Any], vtype: VType, values: list[Any]) -> list[Any]:
    assert vtype.unit is not None
    per = UNITS_PER_SECOND[vtype.unit]
    out: list[Any] = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        seconds, ticks = _split(v, vtype.unit)
        wall = seconds + _offset_at(seconds, vtype.time_zone)
        target = op["time_zone"]
        utc = (
            wall if target is None else _localize(wall, target, op["ambiguous"], op["non_existent"])
        )
        out.append(None if utc is None else _wrap64(utc * per + ticks))  # as Polars
    return out


def _field(v: int, vtype: VType, field: str) -> int:
    local = _local_seconds(v, vtype)
    days, sod = divmod(local, 86_400)
    if field in ("hour", "minute", "second"):
        return {"hour": sod // 3600, "minute": sod // 60 % 60, "second": sod % 60}[field]
    y, m, d = civil_from_days(days)
    if field == "weekday":
        return (days + 3) % 7 + 1  # 1970-01-01 was a Thursday (ISO 4)
    if field == "ordinal_day":
        return days - days_from_civil(y, 1, 1) + 1
    return {"year": y, "month": m, "day": d}[field]


# ============================================================================ JSON Schema

_TZ = {"oneOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}
_TYPE_PROPS = {
    "type": {"enum": list(_TYPES)},
    "unit": {"enum": list(UNITS_PER_SECOND)},
    "time_zone": _TZ,
}
_UNIT_AND_ZONE_ONLY_ON_DATETIME = {
    "if": {"properties": {"type": {"const": "datetime"}}},
    "then": {"required": ["unit", "time_zone"]},
    "else": {"not": {"anyOf": [{"required": ["unit"]}, {"required": ["time_zone"]}]}},
}


def _op(name: str, **props: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["op", *props],
        "properties": {"op": {"const": name}, **props},
    }


_INT = {"type": "integer"}
_NON_NEGATIVE = {"type": "integer", "minimum": 0}
_STR = {"type": "string"}
BOUNDARY_JSON_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/skiln/skiln/schemas/boundary-1.0.json",
    "title": "skiln ingress boundary",
    "type": "object",
    "additionalProperties": False,
    "required": ["boundary_version", "string_null", "int_null", "inputs", "outputs"],
    "properties": {
        "boundary_version": {"const": BOUNDARY_VERSION},
        "string_null": {"const": STRING_NULL},
        "int_null": {"const": INT_NULL},
        "inputs": {
            # unique names cannot be expressed (uniqueItems compares whole objects): the
            # parser enforces them
            "type": "array",
            "uniqueItems": True,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "type"],
                "properties": {"name": {"type": "string", "minLength": 1}, **_TYPE_PROPS},
                **_UNIT_AND_ZONE_ONLY_ON_DATETIME,
            },
        },
        "outputs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "source", "type", "ops"],
                **_UNIT_AND_ZONE_ONLY_ON_DATETIME,
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "source": {"type": "string", "minLength": 1},
                    **_TYPE_PROPS,
                    "ops": {
                        "type": "array",
                        "items": {
                            "oneOf": [
                                _op("fill_null", value=_STR),
                                _op(
                                    "strip_chars",
                                    side={"enum": ["both", "start", "end"]},
                                    characters={"oneOf": [_STR, {"type": "null"}]},
                                ),
                                _op("to_lowercase"),
                                _op("to_uppercase"),
                                _op("len_chars"),
                                _op(
                                    "slice",
                                    offset=_INT,
                                    length={"oneOf": [_NON_NEGATIVE, {"type": "null"}]},
                                ),
                                _op("head", n=_INT),
                                _op("tail", n=_INT),
                                _op(
                                    "replace",
                                    pattern=_STR,
                                    value=_STR,
                                    literal={"type": "boolean"},
                                    n={"oneOf": [{"const": -1}, {"type": "integer", "minimum": 1}]},
                                ),
                                _op(
                                    "strptime",
                                    format=_STR,
                                    to={"enum": ["datetime", "date"]},
                                    unit={"enum": [*UNITS_PER_SECOND, "d"]},
                                    time_zone=_TZ,
                                    strict={"type": "boolean"},
                                    ambiguous={"enum": list(AMBIGUOUS)},
                                ),
                                _op(
                                    "replace_time_zone",
                                    time_zone=_TZ,
                                    ambiguous={"enum": list(AMBIGUOUS)},
                                    non_existent={"enum": list(NON_EXISTENT)},
                                ),
                                _op(
                                    "convert_time_zone",
                                    time_zone={"type": "string", "minLength": 1},
                                ),
                                _op("field", field={"enum": list(FIELDS)}),
                                _op("date"),
                            ]
                        },
                    },
                },
            },
        },
    },
}
