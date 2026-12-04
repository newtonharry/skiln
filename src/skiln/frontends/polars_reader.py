"""Read a user's Polars transformation and lower it to skiln's IR.

Every Polars internal skiln touches lives in this module (plan format: Polars'
``NodeTraverser`` IR, version 14.x in Polars 1.44; another major version still works if
its node shapes match, with a warning).

**Capture.** A custom step (any ``BaseEstimator``/``TransformerMixin`` that is not a
scikit-learn class, or a ``FunctionTransformer`` whose ``func`` is not a NumPy function)
is called once on a ``_Capture``: a stand-in for the DataFrame or LazyFrame it receives,
backed by an empty ``LazyFrame`` with the input schema. Its methods delegate to that
LazyFrame (``with_columns``, ``select``, ``join``, ...), ``.lazy()``/``.collect()`` return
the capture itself, so both ``def transform(self, lf: pl.LazyFrame)`` and eager
``def transform(self, df: pl.DataFrame): return df.with_columns(...)`` work unchanged.
Looking at data in Python (``len(df)``, ``df["x"][0]``, ``.to_numpy()``,
``.iter_rows()``, ...) is rejected (``SKL004``): the step's output would not be a plan.

**Lowering.** The returned plan is optimised by Polars and walked from its root:
``DataFrameScan`` (the input; static tables for joins), ``SimpleProjection``, ``Select``,
``HStack``, left ``Join`` against a static table. Expressions are typed by Polars (casts
are explicit), so each node lowers with its exact dtype. A Polars column is a value plus
a validity mask: null and NaN are distinct, as in Polars. Strings carry null in-band as
``STRING_NULL``. Float inputs read NaN as null (the serving boundary cannot tell them
apart; a missing value read from CSV/Parquet is null in Polars).

Polars semantics reproduced (each pinned by a test): NaN is the largest float and equals
itself in comparisons; Kleene ``&``/``|``; integer ``//`` and ``%`` floor (by zero ->
null); float ``%`` takes the divisor's sign; ``sum_horizontal`` skips nulls (all-null ->
0); ``mean_horizontal`` skips nulls (all-null -> null); ``min``/``max_horizontal`` skip
nulls and NaN; ``round`` is half-to-even; casts truncate and give null (non-strict) when
out of range; ``dt.*`` fields on naive/UTC datetimes; ``total_*`` truncate.

**Rejected** with the plan node and output column: Python UDFs (``map_elements``,
``map_batches``: ``SKL004``); anything whose row output depends on other rows
(``filter``, ``sort``, ``unique``, ``group_by``, ``.over()``, aggregations, ``shift``,
``diff``, cumulative ops, ``rank``, forward/backward fill, non-left joins, duplicate
right keys: ``SKL003``); dynamic joins and unknown ops (``SKL002``); unbounded string
mutations (``str.slice``, ``str.replace_all``, ``str.len_chars``, a normalisation that
does not feed a bounded vocabulary), arbitrary-format ``str.strptime`` and non-UTC time
zones (``SKL005``).

**Ingress boundary** (``target="onnx-boundary"``, ``backend/boundary.py``). Every string
or datetime column that is a pure function of one raw input column carries the chain of
boundary ops computing it (``PCol.ingress``). An op from the list above is then lifted
with its whole chain to ``boundary.json`` and becomes one extra graph input; columns that
depend on anything else (another column, a fitted step, a join) cannot be lifted and
still fail with ``SKL005``.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from skiln.backend import polyfills
from skiln.backend.boundary import Ingress
from skiln.frontends.frame import Block, ColMeta, Context, Fold, Frame, Unsupported
from skiln.ir.diagnostics import Diagnostic, DiagnosticCode, Severity
from skiln.ir.graph import NP_DTYPES, TIME_UNITS, Value
from skiln.ir.types import STRING_NULL, DType, Provenance
from skiln.runtime.boundary import WHITESPACE, BoundaryError, is_literal_pattern

TESTED_PLAN_VERSION = 14
INT64_MIN = polyfills.INT64_MIN
MAX_FOLD_VOCAB = 512
_INT_BOUNDS = {
    "Int8": (-(2**7), 2**7 - 1),
    "Int16": (-(2**15), 2**15 - 1),
    "Int32": (-(2**31), 2**31 - 1),
    "Int64": (-(2**63), 2**63 - 1),
    "UInt8": (0, 2**8 - 1),
    "UInt16": (0, 2**16 - 1),
    "UInt32": (0, 2**32 - 1),
    "UInt64": (0, 2**63 - 1),  # shortcut: values beyond int64 are not representable
}
UNICODE_WHITESPACE = WHITESPACE
"""Rust's ``char::is_whitespace`` (what ``str.strip_chars()`` strips)."""
_BATCH_FUNCTIONS = {
    "shift", "diff", "cum_sum", "cum_prod", "cum_min", "cum_max", "cum_count", "rank",
    "interpolate", "pct_change", "unique", "mode", "drop_nulls", "drop_nans", "reverse",
    "sort", "arg_sort", "head", "tail", "rolling", "ewm_mean", "ewm_std", "ewm_var",
    "forward_fill", "backward_fill", "is_duplicated", "is_unique", "is_first_distinct",
    "is_last_distinct", "value_counts", "cumulative_eval", "shift_and_fill", "top_k",
    "bottom_k", "gather_every", "arg_unique", "repeat_by", "cut", "qcut", "hist",
}  # fmt: skip
_BATCH_EXPRESSIONS = {"Agg", "Window", "Len", "Sort", "SortBy", "Gather", "Filter", "Slice"}
_STRUCTURAL = {"Filter", "Sort", "Distinct", "GroupBy", "Slice", "Union", "HConcat", "ExtContext"}


def _pl() -> Any:
    import polars

    return polars


# ============================================================================ capture


class EagerAccess(Exception):
    """User code looked at data values in Python; its result cannot be a plan."""


_EAGER = frozenset(
    {
        "to_numpy", "to_pandas", "to_arrow", "to_dict", "to_dicts", "to_list", "rows",
        "row", "iter_rows", "iter_columns", "iter_slices", "item", "get_column",
        "get_columns", "to_series", "height", "shape", "is_empty", "describe",
        "estimated_size", "n_unique", "null_count", "write_csv", "write_parquet",
        "write_json", "glimpse", "equals", "rechunk",
    }
)  # fmt: skip


class _Capture:
    """The DataFrame/LazyFrame a user transformer receives while skiln reads it."""

    def __init__(self, lf: Any) -> None:
        object.__setattr__(self, "_lf", lf)

    def lazy(self) -> _Capture:
        return self

    def collect(self, *args: Any, **kwargs: Any) -> _Capture:
        return self

    @property
    def columns(self) -> list[str]:
        return list(self._lf.collect_schema().names())

    @property
    def schema(self) -> Any:
        return self._lf.collect_schema()

    @property
    def dtypes(self) -> list[Any]:
        return list(self._lf.collect_schema().dtypes())

    @property
    def width(self) -> int:
        return len(self.columns)

    def __getattr__(self, name: str) -> Any:
        if name in _EAGER:
            raise EagerAccess(f".{name}")
        attr = getattr(self._lf, name)
        if not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            out = attr(*map(_unwrap, args), **{k: _unwrap(v) for k, v in kwargs.items()})
            return _Capture(out) if isinstance(out, _pl().LazyFrame) else out

        return call

    def __setattr__(self, name: str, value: Any) -> None:
        raise EagerAccess(f"setting attribute {name!r}")

    def __len__(self) -> int:
        raise EagerAccess("len(df)")

    def __getitem__(self, key: Any) -> Any:
        raise EagerAccess(f"df[{key!r}]")

    def __setitem__(self, key: Any, value: Any) -> None:
        raise EagerAccess(f"df[{key!r}] = ...")

    def __iter__(self) -> Any:
        raise EagerAccess("iterating over the frame")

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        raise EagerAccess("np.asarray(df) (e.g. check_array / validate_data)")

    def __bool__(self) -> bool:
        raise EagerAccess("bool(df)")

    def __repr__(self) -> str:
        return f"<skiln capture of a Polars frame with columns {self.columns}>"


def _unwrap(value: Any) -> Any:
    if isinstance(value, _Capture):
        return value._lf
    if isinstance(value, _pl().DataFrame):  # a static table (e.g. the right side of a join)
        return value.lazy()
    if isinstance(value, list | tuple):
        return type(value)(_unwrap(v) for v in value)
    return value


def is_polars_candidate(est: Any) -> bool:
    """A step skiln may read as a Polars transformation (decided by capturing it)."""
    if type(est).__name__ == "FunctionTransformer" and type(est).__module__.startswith("sklearn"):
        return est.func is not None
    return not type(est).__module__.startswith("sklearn") and hasattr(est, "transform")


def _never(*args: Any) -> Any:
    raise RuntimeError("skiln's capture frame has no data")


def capture(est: Any, input_schema: dict[str, Any]) -> Any:
    """Run ``est``'s transform on a capture of ``input_schema``; returns the LazyFrame.

    The capture is a Python IO source (a ``PythonScan`` node), not an empty in-memory
    frame: Polars' optimizer would otherwise drop ``sort``/``head`` on a frame it knows
    is empty, hiding batch operations.
    """
    pl = _pl()
    from polars.io.plugins import register_io_source

    handle = _Capture(register_io_source(_never, schema=input_schema))
    cls = type(est).__name__
    if cls == "FunctionTransformer" and type(est).__module__.startswith("sklearn"):
        out = est.func(handle, **(est.kw_args or {}))
    else:  # bypass scikit-learn's set_output wrapper (it would convert the output)
        transform = type(est).transform
        transform = getattr(transform, "__wrapped__", transform)
        out = transform(est, handle)
    if isinstance(out, _Capture):
        return out._lf
    if isinstance(out, pl.LazyFrame):
        return out
    raise Unsupported(
        f"{cls}.transform returned {type(out).__name__}, not a Polars frame derived from its input",
        "return df.with_columns(...)/select(...) built from the input frame",
        DiagnosticCode.UNSUPPORTED_ESTIMATOR,
    )


# ============================================================================ columns


@dataclass(frozen=True)
class PCol:
    """One Polars column (or scalar literal) in the graph."""

    value: Value
    """``[N]`` (or ``()`` for a literal). Strings hold ``STRING_NULL`` where null."""
    valid: Value | None
    """``[N]`` bool, None when never null (always None for strings: null is in-band)."""
    dtype: Any
    """The Polars dtype."""
    split: tuple[Value, str] | None = None
    """``str.split(delimiter)`` of this string (the only ``List`` Polars column read)."""
    fold: Fold | None = None
    """``value`` is the raw string; the column is its unmaterialised normalisation."""
    ingress: Ingress | None = None
    """The boundary ops computing this column from one raw input column, if it is a pure
    function of one (``onnx-boundary`` can lift it out of the graph)."""


def kind(dtype: Any) -> str:
    """``float``/``int``/``bool``/``str``/``datetime``/``date``/``duration``/``list``/``null``."""
    name = type(dtype).__name__ if not isinstance(dtype, type) else dtype.__name__
    if name in ("Float64", "Float32"):
        return "float"
    if name in _INT_BOUNDS:
        return "int"
    return {
        "Boolean": "bool",
        "String": "str",
        "Utf8": "str",
        "Categorical": "str",
        "Enum": "str",
        "Datetime": "datetime",
        "Date": "date",
        "Duration": "duration",
        "List": "list",
        "Null": "null",
    }.get(name, name)


def _name(dtype: Any) -> str:
    return type(dtype).__name__ if not isinstance(dtype, type) else dtype.__name__


def _ir(dtype: Any) -> DType:
    k = kind(dtype)
    if k == "float":
        return DType.FLOAT32 if _name(dtype) == "Float32" else DType.FLOAT64
    if k in ("int", "datetime", "date", "duration"):
        return DType.INT64
    if k == "bool":
        return DType.BOOL
    if k == "str":
        return DType.STRING
    raise Unsupported(
        f"Polars dtype {dtype} is not supported", code=DiagnosticCode.UNSUPPORTED_POLARS_OP
    )


def _unit(dtype: Any) -> str:
    """Epoch unit of a Datetime/Duration (``"d"`` for a Date)."""
    return "d" if kind(dtype) == "date" else str(dtype.time_unit)


# ============================================================================ folds


@lru_cache(maxsize=2)
def _case_sources(case: str) -> dict[str, tuple[str, ...]]:
    """image -> every character whose lower/upper case mapping is ``image``."""
    out: dict[str, list[str]] = {}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        out.setdefault(ch.lower() if case == "lower" else ch.upper(), []).append(ch)
    return {k: tuple(v) for k, v in out.items()}


def _cls(chars: Sequence[str]) -> str:
    body = "".join(f"\\x{{{ord(c):x}}}" for c in sorted(set(chars)))
    return f"[{body}]" if len(set(chars)) > 1 else body


def _case_regex(value: str, case: str | None) -> str | None:
    """RE2 for strings ``x`` with ``case(x) == value`` (None: no string maps to it)."""
    if case is None:
        return "".join(_cls(c) for c in value)
    sources = _case_sources(case)
    memo: dict[int, str | None] = {len(value): ""}
    for i in range(len(value) - 1, -1, -1):
        alts = []
        for size in (1, 2, 3):
            piece = value[i : i + size]
            rest = memo.get(i + size) if len(piece) == size else None
            chars = sources.get(piece)
            if chars and rest is not None:
                alts.append(_cls(chars) + rest)
        memo[i] = None if not alts else alts[0] if len(alts) == 1 else f"(?:{'|'.join(alts)})"
        if memo[i] is not None and len(memo[i] or "") > 50_000:
            raise Unsupported(
                f"vocabulary entry {value!r} is too complex to match case-insensitively",
                code=DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
            )
    return memo[0]


def fold_pattern(fold: Fold, value: str, *, mode: str = "full") -> str | None:
    """RE2 matching raw strings whose ``fold`` equals ``value`` (``mode="full"``), or
    contains / starts with / ends with it; None if no string can match.

    A raw string is ``lead + core + trail``: ``lead``/``trail`` are its maximal runs of
    stripped characters, ``core`` starts and ends with a kept one (or is empty). Folding
    keeps ``case(core)``, so a match of ``value`` must lie inside ``core``. Where ``value``
    starts (ends) with a stripped character, a kept character must precede (follow) the
    match; where it starts (ends) with a kept one, the match cannot spill into ``lead``
    (``trail``) by construction.
    """
    strip = (
        (UNICODE_WHITESPACE if fold.strip_chars is None else fold.strip_chars) if fold.strip else ""
    )
    lead_stripped = bool(strip and value and value[0] in strip)
    trail_stripped = bool(strip and value and value[-1] in strip)
    if (lead_stripped and mode in ("full", "starts")) or (
        trail_stripped and mode in ("full", "ends")
    ):
        return None  # a stripped string never starts or ends with a stripped character
    core = _case_regex(value, fold.case)
    if core is None:
        return None
    ws = f"{_cls(strip)}*" if strip else ""
    anything = "(?s:.*)"
    kept = "[^" + "".join(f"\\x{{{ord(c):x}}}" for c in sorted(set(strip))) + "]"
    before = f"{anything}{kept}{anything}" if lead_stripped else anything
    after = f"{anything}{kept}{anything}" if trail_stripped else anything
    if mode == "contains":
        return f"{before}{core}{after}"
    if mode == "starts":
        return f"{ws}{core}{after}"
    if mode == "ends":
        return f"{before}{core}{ws}"
    return f"{ws}{core}{ws}"


def fold_exceeds_onnx(fold: Fold, values: Sequence[str]) -> bool:
    """Whether ``fold_match`` cannot match ``values`` exactly: a vocabulary over
    ``MAX_FOLD_VOCAB``, or a case change compared with non-ASCII values (Polars maps case
    with Unicode 16 and a context-dependent final sigma; the patterns use Python's
    per-character tables). ``onnx-boundary`` lifts such a fold instead."""
    return len(values) > MAX_FOLD_VOCAB or (
        fold.case is not None and not all(v.isascii() for v in values)
    )


@lru_cache(maxsize=2)
def _expansions(case: str) -> tuple[str, ...]:
    """The multi-character lower/upper case mappings (``"ß".upper() == "SS"``, ...)."""
    return tuple(m for m in _case_sources(case) if len(m) > 1)


def fold_straddles(fold: Fold, value: str, mode: str) -> bool:
    """Whether a ``contains`` / ``starts`` / ``ends`` match of ``value`` on a case-changed
    column can begin or end inside one raw character's multi-character case mapping
    (``to_uppercase().str.contains("S")`` on ``"ß"``), which ``fold_pattern`` cannot
    express: such a fold must be materialised."""
    if fold.case is None or not value or mode == "full":
        return False
    for m in _expansions(fold.case):
        for k in range(1, len(m)):
            head, tail = m[:k], m[k:]  # the match ends after ``head`` / begins at ``tail``
            ends_inside = value.endswith(head) or head.endswith(value)
            begins_inside = value.startswith(tail) or tail.startswith(value)
            if (mode != "ends" and ends_inside) or (mode != "starts" and begins_inside):
                return True
    return False


def fold_match(
    ctx: Context, source: Value, fold: Fold, values: Sequence[str]
) -> list[Value | None]:
    """``[N]`` bool per vocabulary value: the folded ``source`` equals it (None: never)."""
    if len(values) > MAX_FOLD_VOCAB:
        raise Unsupported(
            f"a normalised string column feeds a vocabulary of {len(values)} values "
            f"(more than {MAX_FOLD_VOCAB})",
            "normalise the column before calling the model, or reduce the vocabulary",
            DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        )
    g = ctx.graph
    null = g.op("Equal", source, g.scalar(STRING_NULL, DType.STRING))
    not_null = g.op("Not", null)  # the null token folds to nothing ("\x1fSKILN:NULL\x1f")
    out: list[Value | None] = []
    for v in values:
        if v == STRING_NULL:
            out.append(null)
            continue
        pattern = fold_pattern(fold, v)
        out.append(
            None
            if pattern is None
            else g.op("And", not_null, g.op("RegexFullMatch", source, pattern=pattern))
        )
    return out


def _extend_fold(fold: Fold | None, op: str, chars: str | None) -> Fold:
    fold = fold or Fold()
    if op == "strip":
        if fold.strip:
            raise _ingress("str.strip_chars twice")
        if (
            chars is not None
            and fold.case
            and not all(c.isascii() and not c.isalpha() for c in chars)
        ):
            raise _ingress("str.strip_chars with letters combined with a case change")
        return replace(fold, strip=True, strip_chars=chars)
    if fold.case:
        raise _ingress("two case changes")
    if (
        fold.strip
        and fold.strip_chars is not None
        and not all(c.isascii() and not c.isalpha() for c in fold.strip_chars)
    ):
        raise _ingress("str.strip_chars with letters combined with a case change")
    return replace(fold, case="lower" if op == "lower" else "upper")


def _ingress(what: str) -> Unsupported:
    return Unsupported(
        f"{what} cannot be computed inside an ONNX graph (ONNX has no substring, replace, "
        "case-mapping, string-length, free-format date parsing or time-zone op)",
        "target='onnx-boundary' runs it on the raw input column before the graph "
        "(boundary.json); or apply it before calling the model, or feed the result straight "
        "into a bounded vocabulary (an encoder, replace_strict, is_in, ==, a static join)",
        DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
    )


# ============================================================================ reader


class _Reader:
    def __init__(self, ctx: Context, frame: Frame, lf: Any, where: Provenance) -> None:
        self.ctx = ctx
        self.g = ctx.graph
        self.frame = frame
        self.where = where
        from polars.lazyframe.opt_flags import QueryOptFlags

        # predicate/slice pushdown would fold filter()/head() into the input scan; common
        # subexpression elimination would name diagnostics after hidden __POLARS_CSER columns
        flags = QueryOptFlags(
            predicate_pushdown=False, slice_pushdown=False, comm_subexpr_elim=False
        )
        self.nt = lf._ldf.with_optimizations(flags._pyoptflags).visit()
        version = tuple(self.nt.version())
        if version[0] != TESTED_PLAN_VERSION:
            ctx.diagnostics.append(
                Diagnostic(
                    DiagnosticCode.UNSUPPORTED_POLARS_OP,
                    Severity.WARNING,
                    f"Polars plan format {version} is untested (skiln reads "
                    f"{TESTED_PLAN_VERSION}.x, Polars 1.44); parity verification still checks "
                    "the result",
                    where,
                )
            )
        self.inputs = self._input_columns()
        self._rows: Value | None = None
        self._lists: dict[str, list[Any]] = {}
        """List literals (replace / is_in arguments) by the name of their placeholder."""
        self.column = ""
        self.node_kind = ""

    # ---------------------------------------------------------------- errors

    def fail(
        self,
        message: str,
        hint: str | None = None,
        code: DiagnosticCode = DiagnosticCode.UNSUPPORTED_POLARS_OP,
    ) -> Unsupported:
        exc = Unsupported(message, hint, code)
        desc = f"{self.node_kind}" + (f" -> column {self.column!r}" if self.column else "")
        exc.provenance = Provenance(self.where.step_path, self.where.estimator_type, desc or None)
        return exc

    def batch(self, what: str) -> Unsupported:
        return self.fail(
            f"{what} makes each row's output depend on the other rows in the batch",
            "compute it at fit time and store it on the transformer (e.g. a fitted mean as a "
            "literal), or move it out of the exported pipeline",
            DiagnosticCode.BATCH_OP_REJECTED,
        )

    # ---------------------------------------------------------------- plumbing

    @contextlib.contextmanager
    def at(self, node: int) -> Iterator[None]:
        previous = self.nt.get_node()
        self.nt.set_node(node)
        try:
            yield
        finally:
            self.nt.set_node(previous)

    @property
    def rows(self) -> Value:
        """``[N]`` all-True: broadcasts scalar literals to full columns."""
        if self._rows is None:
            first = next(iter(self.inputs.values())).value
            eq = self.g.op("Equal", first, first)
            self._rows = self.g.op("Or", eq, self.g.op("Not", eq))
        return self._rows

    def full(self, c: PCol) -> PCol:
        if c.value.rank:
            return c
        rows = self.rows
        value = self.g.op("Where", rows, c.value, c.value)
        valid = None if c.valid is None else self.g.op("And", rows, c.valid)
        return replace(c, value=value, valid=valid)

    def const(self, value: Any, dtype: DType) -> Value:
        if dtype is DType.STRING:
            return self.g.const(np.array(value, dtype=object))
        return self.g.const(np.asarray(value, dtype=NP_DTYPES[dtype]))

    def null_mask(self, c: PCol) -> Value | None:
        """``[N]`` bool, True where null (None: never null)."""
        if kind(c.dtype) == "str":
            return self.g.op("Equal", c.value, self.g.scalar(STRING_NULL, DType.STRING))
        return None if c.valid is None else self.g.op("Not", c.valid)

    def valid_of(self, c: PCol) -> Value | None:
        mask = self.null_mask(c)
        if mask is None:
            return None
        return c.valid if kind(c.dtype) != "str" else self.g.op("Not", mask)

    def both(self, *masks: Value | None) -> Value | None:
        present = [m for m in masks if m is not None]
        if not present:
            return None
        out = present[0]
        for m in present[1:]:
            out = self.g.op("And", out, m)
        return out

    # ---------------------------------------------------------------- boundary

    def lift(self, c: PCol, op: dict[str, Any] | None, dtype: Any, what: str) -> PCol:
        """``c`` then ``op`` computed at the ingress boundary (an extra graph input)."""
        boundary = self.ctx.boundary
        assert boundary is not None
        if c.ingress is None or c.split is not None:
            raise self.fail(
                f"{what} needs the ingress boundary, but its input is not a chain of string / "
                "datetime operations on one raw input column (it depends on another column, a "
                "fitted step, a join or a computed value), so it cannot be lifted out of the "
                "graph",
                "apply it to a raw input column at the start of the pipeline, or "
                "target='split-auto' to run this step in Python before the ONNX graph",
                DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
            )
        ingress = c.ingress if op is None else c.ingress.then(op)
        try:
            value, vtype = boundary.lift(ingress, self.fail("").provenance or self.where)
        except BoundaryError as exc:
            raise self.fail(
                f"{what} cannot run at the ingress boundary: {exc}",
                "rewrite it with supported options, or target='split-auto' to run this step "
                "in Python before the ONNX graph",
                DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
            ) from None
        if vtype.kind == "string":
            return PCol(value, None, dtype, ingress=ingress)
        valid = self.g.op("Not", self.g.op("Equal", value, self.g.scalar(INT64_MIN, DType.INT64)))
        return PCol(value, valid, dtype, ingress=ingress)

    def boundary_op(self, c: PCol, op: dict[str, Any], dtype: Any, what: str) -> PCol:
        """An op only the boundary can run: lifted, or ``SKL005`` without a boundary."""
        if self.ctx.boundary is None:
            raise _ingress(what)
        return self.lift(c, op, dtype, what)

    def materialize(self, c: PCol, what: str) -> PCol:
        """A normalised string (``fold``) as a real string column: lifted to the boundary,
        or ``SKL005`` without one."""
        if c.fold is None:
            return c
        if self.ctx.boundary is None:
            raise _ingress(what)
        return self.lift(c, None, c.dtype, what)

    def unfold_for(self, c: PCol, values: Sequence[str], what: str) -> PCol:
        """``c`` lifted to the boundary when its fold cannot be matched against ``values``
        in ONNX (``fold_exceeds_onnx``) and a boundary can compute it; else ``c``."""
        if (
            c.fold is not None
            and self.ctx.boundary is not None
            and c.ingress is not None
            and fold_exceeds_onnx(c.fold, values)
        ):
            return self.materialize(c, what)
        return c

    def extend(self, c: PCol, op: dict[str, Any]) -> Ingress | None:
        """``c``'s ingress chain followed by ``op`` (an op ONNX also computes)."""
        return None if c.ingress is None else c.ingress.then(op)

    # ---------------------------------------------------------------- input

    def _input_columns(self) -> dict[str, PCol]:
        g = self.g
        out: dict[str, PCol] = {}
        index = 0
        for block in self.frame.blocks:
            for j, name in enumerate(block.names):
                meta = block.meta_of(j) or ColMeta()
                col = self.ctx.select(self.frame, [index]).blocks[0].value
                index += 1
                value = g.op("Squeeze", col, axes=[1])
                dtype = input_dtype(block.dtype, meta)
                valid: Value | None = None
                if meta.valid is not None:
                    valid = meta.valid
                elif block.dtype in (DType.FLOAT64, DType.FLOAT32):
                    valid = g.op("Not", g.op("IsNaN", value))
                elif meta.temporal:
                    valid = g.op("Not", g.op("Equal", value, g.scalar(INT64_MIN, DType.INT64)))
                k = kind(dtype)
                if block.dtype in (DType.FLOAT64, DType.FLOAT32) and k in ("int", "bool"):
                    zero = g.scalar(0.0, block.dtype)
                    filled = g.op("Where", valid, value, zero) if valid is not None else value
                    value = g.op("Cast", filled, to=_ir(dtype).value)
                elif _ir(dtype) is not block.dtype and k != "str":
                    value = g.op("Cast", value, to=_ir(dtype).value)
                out[name] = PCol(value, valid, dtype, fold=meta.fold, ingress=meta.ingress)
        return out

    # ---------------------------------------------------------------- plan

    def plan(self) -> dict[str, PCol]:
        node = self.nt.view_current_node()
        self.node_kind = node_kind = type(node).__name__
        self.column = ""
        inputs = self.nt.get_inputs()
        if node_kind == "PythonScan":
            return self._scan()
        if node_kind == "DataFrameScan":
            raise self.fail(
                "the transformer reads a static table outside a left join",
                "only static lookup tables joined with how='left' are supported",
            )
        if node_kind in ("SimpleProjection", "Cache"):
            with self.at(inputs[0]):
                table = self.plan()
            return {n: table[n] for n in self.nt.get_schema()}
        if node_kind in ("Select", "HStack"):
            with self.at(inputs[0]):
                table = self.plan()
                self.node_kind = "select" if node_kind == "Select" else "with_columns"
                exprs = node.expr if node_kind == "Select" else node.exprs
                new = {}
                for e in exprs:
                    self.column = e.output_name
                    try:
                        new[e.output_name] = self.full(self.expr(e.node, table))
                    except Unsupported as exc:
                        if exc.provenance is None:
                            exc.provenance = self.fail("").provenance
                        raise
            merged = new if node_kind == "Select" else {**table, **new}
            return {n: merged[n] for n in self.nt.get_schema()}
        if node_kind == "Join":
            return self._join(node, inputs)
        if node_kind == "MapFunction":
            if (
                "row_index" in repr(node.function).lower()
                or "rowindex" in repr(node.function).lower()
            ):
                raise self.batch("with_row_index()")
            raise self.fail(f"Polars plan function {node.function!r} is not supported")
        if node_kind in _STRUCTURAL:
            raise self.batch(
                {"Distinct": "unique()", "GroupBy": "group_by()"}.get(
                    node_kind, node_kind.lower() + "()"
                )
            )
        raise self.fail(f"Polars plan node {node_kind} is not supported")

    def _scan(self) -> dict[str, PCol]:
        names = list(self.nt.get_schema())
        missing = [n for n in names if n not in self.inputs]
        if missing:
            raise self.fail(f"the plan reads columns {missing} that are not in the step's input")
        return {n: self.inputs[n] for n in names}

    # ---------------------------------------------------------------- joins

    def _join(self, node: Any, inputs: Sequence[int]) -> dict[str, PCol]:
        self.node_kind = "join"
        how, nulls_equal, _slice, _suffix, coalesce, *_rest = node.options
        how_name = str(how).split(".")[-1].lower()
        if how_name != "left":
            raise self.fail(
                f"a {how_name} join changes which rows come out",
                "only how='left' joins against a static table (many-to-1) are supported",
                DiagnosticCode.BATCH_OP_REJECTED,
            )
        left_id, right_id = inputs[0], inputs[1]
        with self.at(left_id):
            left = self.plan()
            left_keys = [self.expr(e.node, left) for e in node.left_on]
        with self.at(right_id):
            table, right_names = self._static_table(right_id)
            self.node_kind = "join"
            key_names = []
            for e in node.right_on:
                view = self.nt.view_expression(e.node)
                if type(view).__name__ != "Column":
                    raise self.fail("join keys on the static table must be plain columns")
                key_names.append(view.name)
        pl = _pl()
        keys_df = table.select(key_names)
        if keys_df.is_duplicated().any():
            raise self.fail(
                f"the static table has duplicate keys {key_names}: a left join would repeat rows",
                "deduplicate the lookup table (one row per key) before fitting",
                DiagnosticCode.BATCH_OP_REJECTED,
            )
        if nulls_equal and keys_df.null_count().sum_horizontal().item():
            raise self.fail("join(nulls_equal=True) with null keys in the static table")
        usable = ~pl.any_horizontal(pl.col(k).is_null() for k in key_names)
        keyed = table.with_row_index("__skiln_row__").filter(usable)
        idx = self.lookup(left_keys, [keyed[k] for k in key_names], payload=table.estimated_size())
        rows = np.full(len(table) + 1, len(table), dtype=np.int64)  # sentinel row = no match
        rows[: len(keyed)] = keyed["__skiln_row__"].to_numpy()
        idx = self.g.op("Gather", self.g.const(rows), idx, axis=0)
        out_names = list(self.nt.get_schema())
        extra = [n for n in right_names if not (coalesce and n in key_names)]
        result: dict[str, PCol] = {}
        left_items = list(left.items())
        for name, (_, col) in zip(out_names[: len(left_items)], left_items, strict=True):
            result[name] = col
        for name, source in zip(out_names[len(left_items) :], extra, strict=True):
            result[name] = self._gather_static(table[source], idx)
        return result

    def _static_table(self, node_id: int) -> tuple[Any, list[str]]:
        pl = _pl()
        node = self.nt.view_current_node()
        kind_ = type(node).__name__
        if kind_ == "SimpleProjection":
            names = list(self.nt.get_schema())
            with self.at(self.nt.get_inputs()[0]):
                table, _ = self._static_table(self.nt.get_node())
            return table.select(names), names
        if kind_ == "PythonScan" or self._reads_input():
            raise self.fail(
                "the right side of the join is the step's own input (a dynamic join: the "
                "lookup depends on the batch)",
                "join against a static lookup table built at fit time",
            )
        if kind_ != "DataFrameScan" or node.selection is not None:
            raise self.fail(
                "the right side of a join must be a static DataFrame/LazyFrame (no other "
                "plan steps)",
                "build the lookup table at fit time and store it on the transformer",
            )
        df = pl.DataFrame._from_pydf(node.df)
        if not df.height:
            raise self.fail("the static join table is empty", "join a non-empty lookup table")
        names = list(self.nt.get_schema())
        return df.select(names), names

    def _reads_input(self) -> bool:
        """The current plan subtree reads the step's input (``PythonScan``)."""
        if type(self.nt.view_current_node()).__name__ == "PythonScan":
            return True
        for child in self.nt.get_inputs():
            with self.at(child):
                if self._reads_input():
                    return True
        return False

    def _gather_static(self, series: Any, idx: Value) -> PCol:
        dtype = series.dtype
        k = kind(dtype)
        if k == "str":
            values = np.array(
                [STRING_NULL if v is None else v for v in series.to_list()] + [STRING_NULL],
                dtype=object,
            )
            return PCol(self.g.op("Gather", self.g.const(values), idx, axis=0), None, dtype)
        if k not in ("float", "int", "bool", "datetime", "date", "duration"):
            raise self.fail(f"static table column {series.name!r} has unsupported dtype {dtype}")
        valid = np.append(~series.is_null().to_numpy(), False)
        if k in ("datetime", "date", "duration"):
            raw = series.to_physical().fill_null(0).to_numpy().astype(np.int64)
        else:
            raw = series.fill_null(False if k == "bool" else 0).to_numpy()
        values = np.append(raw, np.zeros(1, dtype=raw.dtype)).astype(NP_DTYPES[_ir(dtype)])
        value = self.g.op("Gather", self.g.const(values), idx, axis=0)
        return PCol(value, self.g.op("Gather", self.g.const(valid), idx, axis=0), dtype)

    def lookup(self, keys: Sequence[PCol], table_keys: Sequence[Any], payload: int = 0) -> Value:
        """Row of the static ``table_keys`` matching ``keys`` (``len(table)`` if none)."""
        g = self.g
        n = len(table_keys[0])
        if n == 0:
            return g.op("Mul", g.op("Cast", self.rows, to="int64"), g.scalar(0, DType.INT64))
        arrays, inputs, nulls = [], [], []
        for key, column in zip(keys, table_keys, strict=True):
            k = kind(key.dtype)
            if k != kind(column.dtype) or k not in ("str", "int", "date", "datetime"):
                raise self.fail(
                    f"lookup keys must be strings or integers of one dtype, got {key.dtype} and "
                    f"{column.dtype}"
                )
            key = self.full(key)
            if key.fold is not None:
                values = [str(v) for v in column.to_list()]
                key = self.unfold_for(key, values, "a lookup on a normalised string column")
            if key.fold is not None:
                return self._fold_lookup(keys, table_keys)
            if k == "str":
                arrays.append(np.array(column.to_list(), dtype=object))
            else:
                arrays.append(column.to_physical().to_numpy().astype(np.int64))
            inputs.append(key.value)
            nulls.append(self.null_mask(key))
        idx = g.op("TableLookup", *inputs, keys=tuple(arrays), payload_bytes=int(payload))
        null = None
        for key, m in zip(keys, nulls, strict=True):
            if m is not None and kind(key.dtype) != "str":  # the null token never matches
                null = m if null is None else g.op("Or", null, m)
        return idx if null is None else g.op("Where", null, g.scalar(n, DType.INT64), idx)

    def _fold_lookup(self, keys: Sequence[PCol], table_keys: Sequence[Any]) -> Value:
        if len(keys) != 1:
            raise self.fail("composite lookups on a normalised string column are not supported")
        key = self.full(keys[0])
        values = [str(v) for v in table_keys[0].to_list()]
        assert key.fold is not None
        matches = fold_match(self.ctx, key.value, key.fold, values)
        g = self.g
        idx = g.op("Mul", g.op("Cast", self.rows, to="int64"), g.scalar(len(values), DType.INT64))
        for i in range(len(values) - 1, -1, -1):
            m = matches[i]
            if m is not None:
                idx = g.op("Where", m, g.scalar(i, DType.INT64), idx)
        return idx

    # ---------------------------------------------------------------- expressions

    def expr(self, node: int, table: dict[str, PCol]) -> PCol:
        try:
            e = self.nt.view_expression(node)
        except NotImplementedError as exc:
            raise self.fail(
                f"the expression is an opaque Python function ({exc}: map_elements / map_batches)",
                "rewrite it with Polars expressions (when/then, arithmetic, str/dt functions)",
                DiagnosticCode.UDF_REJECTED,
            ) from None
        dtype = self.nt.get_dtype(node)
        t = type(e).__name__
        if t == "Column":
            if e.name not in table:
                raise self.fail(f"column {e.name!r} is not available")
            return table[e.name]
        if t == "Literal":
            return self.literal(e.value, dtype)
        if t == "Cast":
            return self.cast(self.expr(e.expr, table), dtype, strict=e.options == 0)
        if t == "BinaryExpr":
            return self.binary(
                str(e.op).split(".")[-1], self.expr(e.left, table), self.expr(e.right, table), dtype
            )
        if t == "Ternary":
            return self.ternary(
                self.expr(e.predicate, table),
                self.expr(e.truthy, table),
                self.expr(e.falsy, table),
                dtype,
            )
        if t == "Function":
            return self.function(e, table, dtype)
        if t in _BATCH_EXPRESSIONS:
            what = (
                f"{e.name}() aggregation"
                if t == "Agg"
                else {"Window": ".over()", "Len": "pl.len()"}.get(t, t.lower())
            )
            raise self.batch(what)
        raise self.fail(f"Polars expression {t} is not supported")

    def literal(self, value: Any, dtype: Any) -> PCol:
        g = self.g
        k = kind(dtype)
        if k == "null" or value is None:
            ir = DType.FLOAT64 if k == "null" else _ir(dtype)
            if ir is DType.STRING:
                return PCol(g.scalar(STRING_NULL, DType.STRING), None, dtype)
            return PCol(
                self.const(0, ir),
                g.scalar(False, DType.BOOL),
                dtype,
            )
        if k == "list" or type(value).__name__ == "Series":
            items = value.to_list() if type(value).__name__ == "Series" else list(value)
            placeholder = g.const(np.zeros(1, dtype=np.int64))  # never read: see values_of
            self._lists[placeholder.name] = items
            return PCol(placeholder, None, dtype)
        if k == "datetime":
            value = _epoch(value, _unit(dtype))
        elif k == "date":
            value = (value - dt.date(1970, 1, 1)).days
        elif k == "duration":
            value = _duration(value, _unit(dtype))
        ir = _ir(dtype)
        return PCol(self.const(value, ir), None, dtype)

    # ---------------------------------------------------------------- casts

    def cast(self, c: PCol, dtype: Any, *, strict: bool) -> PCol:
        g = self.g
        src, dst = kind(c.dtype), kind(dtype)
        if not strict and _name(dtype) == "Enum" and c.dtype != dtype:
            raise Unsupported(
                f"non-strict cast of {c.dtype} to {dtype} is not supported",
                "pass an Enum column as input or use replace_strict with explicit categories",
                DiagnosticCode.UNSUPPORTED_POLARS_OP,
            )
        same = _name(c.dtype) == _name(dtype) and (
            src not in ("datetime", "duration")
            or (
                c.dtype.time_unit == dtype.time_unit
                and getattr(c.dtype, "time_zone", None) == getattr(dtype, "time_zone", None)
            )
        )
        if same or (src == "str" and dst == "str"):
            return replace(c, dtype=dtype)
        if c.split is not None:
            raise _ingress(f"cast of a list column to {dtype}")
        c = self.materialize(c, f"cast of a normalised string column to {dtype}")
        if src == "null":
            return self.literal(None, dtype)
        if src == "str":
            return self._parse(c, dtype)
        if dst == "str":
            raise _ingress(f"cast({dtype}) of a {c.dtype} column (number formatting)")
        if src in ("datetime", "date", "duration") or dst in ("datetime", "date", "duration"):
            return self._cast_temporal(c, dtype)
        out_ir = _ir(dtype)
        if dst == "float":
            return PCol(g.op("Cast", c.value, to=out_ir.value), c.valid, dtype)
        if dst == "bool":
            if src == "float":
                hit = g.op("Not", g.op("Equal", c.value, g.scalar(0.0, c.value.dtype)))
                return PCol(hit, c.valid, dtype)
            return PCol(
                g.op("Not", g.op("Equal", c.value, self.const(0, c.value.dtype))), c.valid, dtype
            )
        lo, hi = _INT_BOUNDS[_name(dtype)]
        if src == "float":  # truncate toward zero; NaN / out of range -> null
            x = c.value
            # (lo - 1, hi + 1) exclusive: -128.9 truncates to -128. Where lo - 1 is not
            # representable (-2**63 in float64, -2**31 in float32) no value lies between it
            # and lo, so x >= lo is the same test.
            below = NP_DTYPES[x.dtype].type(lo - 1)
            above = (
                g.op("Greater", x, g.scalar(float(below), x.dtype))
                if int(below) == lo - 1
                else g.op("GreaterOrEqual", x, g.scalar(float(lo), x.dtype))
            )
            fits = g.op("And", above, g.op("Less", x, g.scalar(float(hi) + 1.0, x.dtype)))
            safe = g.op("Where", fits, x, g.scalar(0.0, x.dtype))
            value = g.op("Cast", safe, to=DType.INT64.value)
            return PCol(value, self.both(c.valid, fits), dtype)
        if src == "bool":
            return PCol(g.op("Cast", c.value, to=DType.INT64.value), c.valid, dtype)
        src_lo, src_hi = _INT_BOUNDS[_name(c.dtype)]
        if src_lo >= lo and src_hi <= hi:
            return replace(c, dtype=dtype)
        x = c.value
        fits = g.op(
            "And",
            g.op("GreaterOrEqual", x, g.scalar(lo, DType.INT64)),
            g.op("LessOrEqual", x, g.scalar(hi, DType.INT64)),
        )
        return PCol(x, self.both(c.valid, fits), dtype)

    def _parse(self, c: PCol, dtype: Any) -> PCol:
        g = self.g
        dst = kind(dtype)
        s = c.value
        if dst == "float":
            value = g.op("ParseNumber", s, to=_ir(dtype).value)
            ok = g.op("RegexFullMatch", s, pattern=polyfills.number_pattern(DType.FLOAT64))
        elif dst == "int":
            lo, hi = _INT_BOUNDS[_name(dtype)]
            value = g.op("ParseNumber", s, to="int64", lo=lo, hi=hi)
            ok = g.op("RegexFullMatch", s, pattern=polyfills.number_pattern(DType.INT64, lo, hi))
        else:
            raise self.fail(
                f"cast of a string column to {dtype} is not supported", "use str.strptime for dates"
            )
        return PCol(value, ok, dtype)

    def _cast_temporal(self, c: PCol, dtype: Any) -> PCol:
        g = self.g
        src, dst = kind(c.dtype), kind(dtype)
        if dst == "int" and src in ("datetime", "date", "duration"):
            return replace(c, dtype=dtype)
        if src == "int" and dst in ("datetime", "date", "duration"):
            return replace(c, value=c.value, dtype=dtype)
        if src in ("datetime", "date") and dst in ("datetime", "date"):
            self._check_tz(c.dtype)
            self._check_tz(dtype)
            return PCol(self._rescale(c.value, _unit(c.dtype), _unit(dtype)), c.valid, dtype)
        if src == "duration" and dst == "duration":
            return PCol(
                self._rescale(c.value, _unit(c.dtype), _unit(dtype), floor=False), c.valid, dtype
            )
        if dst == "float" and src in ("datetime", "date", "duration"):
            return PCol(g.op("Cast", c.value, to=_ir(dtype).value), c.valid, dtype)
        raise self.fail(f"cast from {c.dtype} to {dtype} is not supported")

    def _rescale(self, x: Value, src: str, dst: str, *, floor: bool = True) -> Value:
        """An epoch/duration in unit ``src`` in unit ``dst`` (floor or truncate when coarser)."""
        a, b = TIME_UNITS[src], TIME_UNITS[dst]  # units per day
        g = self.g
        if a == b:
            return x
        if b > a:
            return g.op("Mul", x, g.scalar(b // a, DType.INT64))
        factor = g.scalar(a // b, DType.INT64)
        if not floor:
            return g.op("Div", x, factor)
        return g.op("Div", g.op("Sub", x, g.op("Mod", x, factor, fmod=0)), factor)

    def _check_tz(self, dtype: Any) -> None:
        tz = getattr(dtype, "time_zone", None)
        if tz not in (None, "UTC"):
            raise self.fail(
                f"time zone {tz!r}: calendar fields and conversions depend on its DST rules",
                "convert to UTC (or naive UTC) before the exported pipeline; skiln computes "
                "calendar fields in UTC",
            )

    # ---------------------------------------------------------------- binary

    def binary(self, op: str, a: PCol, b: PCol, dtype: Any) -> PCol:
        g = self.g
        if a.split is not None or b.split is not None:
            raise self.fail("list columns (str.split) only support .list.get(i)")
        if op in ("And", "Or", "LogicalAnd", "LogicalOr", "Xor"):
            return self._logical(op, a, b, dtype)
        if op in ("Eq", "NotEq", "Lt", "LtEq", "Gt", "GtEq", "EqValidity", "NotEqValidity"):
            return self._compare(op, a, b)
        ka, kb = kind(a.dtype), kind(b.dtype)
        if "str" in (ka, kb):
            raise self.fail(f"string operator {op} is not supported (use pl.concat_str)")
        valid = self.both(a.valid, b.valid)
        out_kind = kind(dtype)
        x, y = a.value, b.value
        if op == "TrueDivide" or out_kind == "float":
            ir = _ir(dtype) if out_kind == "float" else DType.FLOAT64
            x = x if x.dtype is ir else g.op("Cast", x, to=ir.value)
            y = y if y.dtype is ir else g.op("Cast", y, to=ir.value)
        if op in ("Plus", "Minus", "Multiply", "TrueDivide"):
            onnx_op = {"Plus": "Add", "Minus": "Sub", "Multiply": "Mul", "TrueDivide": "Div"}[op]
            return PCol(g.op(onnx_op, x, y), valid, dtype)
        if op in ("FloorDivide", "Modulus") and x.dtype is DType.INT64:
            zero = g.scalar(0, DType.INT64)
            bad = g.op(
                "Or",
                g.op("Equal", y, zero),
                g.op(
                    "And",
                    g.op("Equal", x, g.scalar(INT64_MIN, DType.INT64)),
                    g.op("Equal", y, g.scalar(-1, DType.INT64)),
                ),
            )
            safe = g.op("Where", bad, g.scalar(1, DType.INT64), y)
            r = g.op("Mod", x, safe, fmod=0)
            value = r if op == "Modulus" else g.op("Div", g.op("Sub", x, r), safe)
            by_zero = g.op("Not", g.op("Equal", y, zero))
            return PCol(value, self.both(valid, by_zero), dtype)
        if op == "FloorDivide":
            return PCol(g.op("Floor", g.op("Div", x, y)), valid, dtype)
        if op == "Modulus":  # Polars: a - b * floor(a / b)
            floor = g.op("Floor", g.op("Div", x, y))
            return PCol(g.op("Sub", x, g.op("Mul", y, floor)), valid, dtype)
        raise self.fail(f"operator {op} is not supported")

    def _compare(self, op: str, a: PCol, b: PCol) -> PCol:
        g = self.g
        bool_t = _pl().Boolean
        ka, kb = kind(a.dtype), kind(b.dtype)
        if ka == "str" or kb == "str":
            if op not in ("Eq", "NotEq", "EqValidity", "NotEqValidity"):
                raise self.fail(f"string comparison {op} is not supported")
            if a.fold is not None or b.fold is not None:
                return self._fold_equal(op, a, b)
            same = g.op("Equal", a.value, b.value)
            na, nb = self.null_mask(a), self.null_mask(b)
            if op in ("EqValidity", "NotEqValidity"):
                return PCol(same if op == "EqValidity" else g.op("Not", same), None, bool_t)
            valid = g.op("Not", g.op("Or", na, nb)) if na is not None and nb is not None else None
            return PCol(same if op == "Eq" else g.op("Not", same), valid, bool_t)
        x, y = a.value, b.value
        if x.dtype is not y.dtype:
            target = DType.FLOAT64 if DType.FLOAT64 in (x.dtype, y.dtype) else x.dtype
            x = x if x.dtype is target else g.op("Cast", x, to=target.value)
            y = y if y.dtype is target else g.op("Cast", y, to=target.value)
        floats = x.dtype in (DType.FLOAT64, DType.FLOAT32)
        if x.dtype is DType.BOOL:
            x, y = g.op("Cast", x, to="int64"), g.op("Cast", y, to="int64")

        def eq() -> Value:
            e = g.op("Equal", x, y)
            return g.op("Or", e, g.op("And", g.op("IsNaN", x), g.op("IsNaN", y))) if floats else e

        def lt(p: Value, q: Value) -> Value:  # NaN is the largest value
            v = g.op("Less", p, q)
            if not floats:
                return v
            return g.op("Or", v, g.op("And", g.op("Not", g.op("IsNaN", p)), g.op("IsNaN", q)))

        base = op.replace("Validity", "")
        if base == "Eq":
            value = eq()
        elif base == "NotEq":
            value = g.op("Not", eq())
        elif base in ("Lt", "Gt"):
            value = lt(x, y) if base == "Lt" else lt(y, x)
        else:
            value = g.op("Or", lt(x, y) if base == "LtEq" else lt(y, x), eq())
        if op.endswith("Validity"):  # null == null is True, null == value False
            na, nb = self.null_mask(a), self.null_mask(b)
            if na is None and nb is None:
                return PCol(value, None, bool_t)
            na = na or g.op("Not", self.rows)
            nb = nb or g.op("Not", self.rows)
            both_null = g.op("And", na, nb)
            one_null = g.op("Not", g.op("Equal", na, nb))
            eqv = g.op(
                "Where",
                both_null,
                self.rows,
                g.op("Where", one_null, g.op("Not", self.rows), eq()),
            )
            return PCol(eqv if base == "Eq" else g.op("Not", eqv), None, bool_t)
        return PCol(value, self.both(a.valid, b.valid), bool_t)

    def _fold_equal(self, op: str, a: PCol, b: PCol) -> PCol:
        folded, other = (a, b) if a.fold is not None else (b, a)
        g = self.g
        lit = self._string_literal(other)
        if lit is None:
            what = "comparing a normalised string column with another column"
            return self._compare(op, self.materialize(a, what), self.materialize(b, what))
        lifted = self.unfold_for(folded, [lit], "comparing a normalised string column")
        if lifted.fold is None:
            return self._compare(op, *((lifted, other) if a is folded else (other, lifted)))
        assert folded.fold is not None
        (match,) = fold_match(self.ctx, folded.value, folded.fold, [lit])
        hit = match if match is not None else g.op("Not", self.rows)
        null = self.null_mask(folded)
        if op.endswith("Validity"):
            return PCol(hit if op.startswith("Eq") else g.op("Not", hit), None, _pl().Boolean)
        return PCol(
            hit if op == "Eq" else g.op("Not", hit),
            None if null is None else g.op("Not", null),
            _pl().Boolean,
        )

    def _string_literal(self, c: PCol) -> str | None:
        arr = self.g.constants.get(c.value.name)
        if arr is None or arr.shape != () or not isinstance(arr[()], str):
            return None
        return str(arr[()])

    def _logical(self, op: str, a: PCol, b: PCol, dtype: Any) -> PCol:
        g = self.g
        if kind(a.dtype) != "bool" or kind(b.dtype) != "bool":
            raise self.fail(f"bitwise {op} on integers is not supported")
        x, y = a.value, b.value
        va, vb = a.valid, b.valid
        if op == "Xor":
            return PCol(g.op("Not", g.op("Equal", x, y)), self.both(va, vb), dtype)
        if va is None and vb is None:
            return PCol(g.op("And" if "And" in op else "Or", x, y), None, dtype)
        va = va or self.rows
        vb = vb or self.rows
        if "Or" in op:  # true wins over null
            hit = g.op("Or", g.op("And", va, x), g.op("And", vb, y))
            return PCol(hit, g.op("Or", hit, g.op("And", va, vb)), dtype)
        miss = g.op("Or", g.op("And", va, g.op("Not", x)), g.op("And", vb, g.op("Not", y)))
        return PCol(g.op("Not", miss), g.op("Or", miss, g.op("And", va, vb)), dtype)

    def ternary(self, pred: PCol, t: PCol, f: PCol, dtype: Any) -> PCol:
        g = self.g
        cond = pred.value if pred.valid is None else g.op("And", pred.value, pred.valid)
        if t.split is not None or f.split is not None:
            raise _ingress("when/then/otherwise over a list column")
        what = "when/then/otherwise over a normalised string column"
        t, f = self.materialize(t, what), self.materialize(f, what)
        tv, fv = self._as(t, dtype), self._as(f, dtype)
        value = g.op("Where", cond, tv.value, fv.value)
        if kind(dtype) == "str" or (tv.valid is None and fv.valid is None):
            return PCol(value, None, dtype)
        valid = g.op("Where", cond, tv.valid or self.rows, fv.valid or self.rows)
        return PCol(value, valid, dtype)

    def _as(self, c: PCol, dtype: Any) -> PCol:
        """``c`` with the IR dtype of Polars ``dtype`` (supertype coercion)."""
        if kind(c.dtype) == "null":
            return self.literal(None, dtype)
        ir = _ir(dtype)
        if c.value.dtype is ir:
            return replace(c, dtype=dtype)
        return PCol(self.g.op("Cast", c.value, to=ir.value), c.valid, dtype)

    # ---------------------------------------------------------------- functions

    def function(self, e: Any, table: dict[str, PCol], dtype: Any) -> PCol:
        data = e.function_data
        head = data[0]
        name = head if isinstance(head, str) else str(head)  # e.g. "TemporalFunction.Hour"
        if name in _BATCH_FUNCTIONS:
            raise self.batch(f"{name}()")
        if name == "fill_null_with_strategy" and data[1] not in ("zero", "one"):
            raise self.batch(f"fill_null(strategy={data[1]!r})")
        args = [self.expr(i, table) for i in e.input]
        handler = _FUNCTIONS.get(name)
        if handler is None:
            raise self.fail(f"Polars function {name} is not supported")
        return handler(self, args, data, dtype)

    def floats(self, c: PCol, dtype: Any) -> Value:
        ir = _ir(dtype)
        return c.value if c.value.dtype is ir else self.g.op("Cast", c.value, to=ir.value)


# ---------------------------------------------------------------------------- function table


def _f_log(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, base = args
    lit = _scalar(r, base)
    if lit is None:
        raise r.fail("log with a column as base is not supported")
    v = r.g.op("Log", r.floats(x, dtype))
    if float(lit) != math.e:
        v = r.g.op("Div", v, r.g.scalar(math.log(float(lit)), v.dtype))
    return PCol(v, x.valid, dtype)


def _f_cbrt(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    g = r.g
    v = r.floats(x, dtype)
    a = g.op("Abs", v)
    y = g.op("Pow", a, g.scalar(1 / 3, v.dtype))
    # one Newton step: pow(8, 1/3) = 1.9999999999999998, cbrt(8) = 2
    y2 = g.op("Mul", y, y)
    step = g.op(
        "Sub",
        y,
        g.op("Div", g.op("Sub", g.op("Mul", y2, y), a), g.op("Mul", g.scalar(3.0, v.dtype), y2)),
    )
    ok = g.op("And", g.op("Not", g.op("IsInf", y)), g.op("Greater", y, g.scalar(0.0, v.dtype)))
    y = g.op("Where", ok, step, y)
    return PCol(g.op("Mul", g.op("Sign", v), y), x.valid, dtype)


def _f_abs(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    return PCol(r.g.op("Abs", x.value), x.valid, dtype)


def _f_negate(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    return PCol(r.g.op("Neg", x.value), x.valid, dtype)


def _f_sign(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    return PCol(r.g.op("Sign", x.value), x.valid, dtype)


def _f_floor_ceil(op: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        (x,) = args
        if kind(x.dtype) != "float":
            return replace(x, dtype=dtype)
        return PCol(r.g.op(op, x.value), x.valid, dtype)

    return run


def _f_round(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    decimals, mode = data[1], data[2] if len(data) > 2 else "half_to_even"
    if kind(x.dtype) != "float":
        return replace(x, dtype=dtype)
    if decimals != 0:
        raise r.fail(
            f"round({decimals}) is not supported (Polars' decimal rounding is not "
            "reproducible with float arithmetic)",
            "round to 0 decimals of a scaled value, or drop the rounding",
        )
    g = r.g
    if mode == "half_to_even":
        return PCol(g.op("Round", x.value), x.valid, dtype)
    a = g.op("Abs", x.value)
    t = g.op("Floor", a)
    up = g.op("GreaterOrEqual", g.op("Sub", a, t), g.scalar(0.5, a.dtype))
    rounded = g.op("Add", t, g.op("Cast", up, to=a.dtype.value))
    return PCol(g.op("Mul", g.op("Sign", x.value), rounded), x.valid, dtype)


def _f_pow(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    base, exp = args
    g = r.g
    valid = r.both(base.valid, exp.valid)
    if kind(dtype) == "int":
        e = exp.value if exp.value.dtype is DType.INT64 else g.op("Cast", exp.value, to="int64")
        return PCol(g.op("Pow", base.value, e), valid, dtype)
    return PCol(g.op("Pow", r.floats(base, dtype), r.floats(exp, dtype)), valid, dtype)


def _f_clip(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, *bounds = args
    has_lo, has_hi = data[1], data[2]
    g = r.g
    v = x.value
    pairs = [("Max", has_lo), ("Min", has_hi)]
    bi = iter(bounds)
    for op, present in pairs:
        if not present:
            continue
        bound = next(bi)
        bv = (
            bound.value
            if bound.value.dtype is v.dtype
            else g.op("Cast", bound.value, to=v.dtype.value)
        )
        clipped = g.op(op, v, bv)
        if v.dtype in (DType.FLOAT64, DType.FLOAT32):  # Max/Min propagate NaN bounds; keep x NaN
            clipped = g.op("Where", g.op("IsNaN", v), v, clipped)
        v = clipped if bound.valid is None else g.op("Where", bound.valid, clipped, v)
    return PCol(v, x.valid, dtype)


def _f_fill_null(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, fill = args
    lit = r._string_literal(fill) if kind(x.dtype) == "str" else None
    if lit is None or lit == STRING_NULL:
        return _coalesce(r, [x, fill], dtype)
    op = {"op": "fill_null", "value": lit}
    if x.fold is not None and r.ctx.boundary is not None and x.ingress is not None:
        return r.lift(x, op, dtype, "fill_null on a normalised string column")
    return replace(_coalesce(r, [x, fill], dtype), ingress=r.extend(x, op))


def _f_fill_strategy(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    fill = r.literal(0 if data[1] == "zero" else 1, dtype)
    return _coalesce(r, [x, fill], dtype)


def _coalesce(r: _Reader, args: list[PCol], dtype: Any) -> PCol:
    g = r.g
    cols = [r._as(a, dtype) for a in args]
    if any(c.split is not None for c in cols):
        raise _ingress("fill_null / coalesce on a list column")
    cols = [r.materialize(c, "fill_null / coalesce on a normalised string column") for c in cols]
    out = cols[-1]
    for c in cols[-2::-1]:
        null = r.null_mask(c)
        if null is None:
            out = c
            continue
        value = g.op("Where", null, out.value, c.value)
        if kind(dtype) == "str":
            out = PCol(value, None, dtype)
        else:
            assert c.valid is not None  # null_mask is None exactly when valid is None
            valid = None if out.valid is None else g.op("Or", c.valid, out.valid)
            out = PCol(value, valid, dtype)
    return out


def _f_coalesce(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    return _coalesce(r, args, dtype)


def _f_bool(name: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        g = r.g
        x = args[0]
        if name in ("IsNull", "IsNotNull"):
            null = r.null_mask(x)
            value = g.op("Not", r.rows) if null is None else null
            return PCol(value if name == "IsNull" else g.op("Not", value), None, dtype)
        if name == "Not":
            if kind(x.dtype) != "bool":
                raise r.fail("~ on integers (bitwise not) is not supported")
            return PCol(g.op("Not", x.value), x.valid, dtype)
        if name == "IsBetween":
            lo, hi = args[1], args[2]
            closed = data[1]
            left = r._compare("GtEq" if closed in ("both", "left") else "Gt", x, lo)
            right = r._compare("LtEq" if closed in ("both", "right") else "Lt", x, hi)
            return r._logical("LogicalAnd", left, right, dtype)
        if name == "IsIn":
            return _is_in(r, x, args[1], data, dtype)
        if kind(x.dtype) != "float":  # is_nan / is_finite on integers
            truth = {"IsNan": False, "IsNotNan": True, "IsFinite": True, "IsInfinite": False}[name]
            const = r.rows if truth else g.op("Not", r.rows)
            return PCol(const, x.valid, dtype)
        v = x.value
        out = {
            "IsNan": lambda: g.op("IsNaN", v),
            "IsNotNan": lambda: g.op("Not", g.op("IsNaN", v)),
            "IsInfinite": lambda: g.op("IsInf", v),
            "IsFinite": lambda: g.op("Not", g.op("Or", g.op("IsNaN", v), g.op("IsInf", v))),
        }[name]()
        return PCol(out, x.valid, dtype)

    return run


def _is_in(r: _Reader, x: PCol, values: PCol, data: tuple[Any, ...], dtype: Any) -> PCol:
    """``is_in``: null rows are null, or with ``nulls_equal=True`` whether None is listed."""
    listed = values_of(r, values)
    items = [v for v in listed if v is not None]
    out = _is_in_values(r, x, items, dtype)
    null = r.null_mask(x)
    if not data[1] or null is None:  # data[1]: nulls_equal
        return out
    null_hit = r.rows if None in listed else r.g.op("Not", r.rows)
    return PCol(r.g.op("Where", null, null_hit, out.value), None, dtype)


def _is_in_values(r: _Reader, x: PCol, items: list[Any], dtype: Any) -> PCol:
    g = r.g
    k = kind(x.dtype)
    series = _pl().Series(items, dtype=x.dtype if k != "str" else _pl().String)
    if x.fold is not None:
        x = r.unfold_for(x, [str(v) for v in items], "is_in on a normalised string column")
    if x.fold is not None:
        matches = [
            m for m in fold_match(r.ctx, x.value, x.fold, [str(v) for v in items]) if m is not None
        ]
        hit = g.op("Not", r.rows)
        for m in matches:
            hit = g.op("Or", hit, m)
        null = r.null_mask(x)
        return PCol(hit, None if null is None else g.op("Not", null), dtype)
    if k == "float":
        hit = g.op("Not", r.rows)
        for v in items:
            hit = g.op("Or", hit, r._compare("Eq", x, r.literal(float(v), x.dtype)).value)
        return PCol(hit, x.valid, dtype)
    idx = r.lookup([x], [series])
    hit = g.op("Not", g.op("Equal", idx, g.scalar(len(items), DType.INT64)))
    return PCol(hit, r.valid_of(x), dtype)


def values_of(r: _Reader, c: PCol) -> list[Any]:
    items = r._lists.get(c.value.name)
    if items is None:
        raise r.fail("expected a list literal (e.g. replace(old=[...], new=[...]) or is_in([...]))")
    return list(items)


def _f_horizontal(name: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        g = r.g
        cols = [r._as(a, dtype) for a in args]
        ignore_nulls = data[1] if len(data) > 1 else True
        valids = [c.valid for c in cols]
        if name in ("sum_horizontal", "mean_horizontal"):
            zero = r.const(0, _ir(dtype))
            total: Value | None = None
            count: Value | None = None
            for c in cols:
                v = c.value if c.valid is None else g.op("Where", c.valid, c.value, zero)
                total = v if total is None else g.op("Add", total, v)
                one = g.op("Cast", c.valid if c.valid is not None else r.rows, to=_ir(dtype).value)
                count = one if count is None else g.op("Add", count, one)
            assert total is not None and count is not None
            any_null = [g.op("Not", v) for v in valids if v is not None]
            if name == "sum_horizontal":
                valid = None
                if not ignore_nulls and any_null:
                    valid = g.op("Not", _any(g, any_null))
                return PCol(total, valid, dtype)
            has = g.op("Greater", count, zero)
            mean = g.op("Div", total, g.op("Where", has, count, r.const(1, _ir(dtype))))
            valid = (
                has
                if ignore_nulls or not any_null
                else g.op("And", has, g.op("Not", _any(g, any_null)))
            )
            return PCol(mean, valid, dtype)
        op = "Min" if name == "min_horizontal" else "Max"
        floats = _ir(dtype) in (DType.FLOAT64, DType.FLOAT32)
        neutral = (
            r.const(math.inf if op == "Min" else -math.inf, _ir(dtype))
            if floats
            else r.const(
                np.iinfo(np.int64).max if op == "Min" else np.iinfo(np.int64).min, DType.INT64
            )
        )
        best: Value | None = None
        real: Value | None = None
        any_valid: Value | None = None
        for c in cols:
            ok = c.valid if c.valid is not None else r.rows
            usable = g.op("And", ok, g.op("Not", g.op("IsNaN", c.value))) if floats else ok
            v = g.op("Where", usable, c.value, neutral)
            best = v if best is None else g.op(op, best, v)
            real = usable if real is None else g.op("Or", real, usable)
            any_valid = ok if any_valid is None else g.op("Or", any_valid, ok)
        assert best is not None and real is not None and any_valid is not None
        if floats:  # only NaN (and nulls): NaN
            best = g.op("Where", real, best, r.const(math.nan, _ir(dtype)))
        return PCol(best, any_valid, dtype)

    return run


def _any(g: Any, masks: list[Value]) -> Value:
    out = masks[0]
    for m in masks[1:]:
        out = g.op("Or", out, m)
    return out


def _f_fused(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    """Polars' fused ``a * b + c`` (fma), ``a - b * c`` (fsm), ``a * b - c`` (fms).

    They round like the separate operations (no hardware FMA), so they lower to them.
    """
    x, y, z = (r._as(a, dtype) for a in args)
    g = r.g
    valid = r.both(x.valid, y.valid, z.valid)
    if data[1] == "fma":
        value = g.op("Add", g.op("Mul", x.value, y.value), z.value)
    elif data[1] == "fsm":
        value = g.op("Sub", x.value, g.op("Mul", y.value, z.value))
    elif data[1] == "fms":
        value = g.op("Sub", g.op("Mul", x.value, y.value), z.value)
    else:
        raise r.fail(f"fused operation {data[1]!r} is not supported")
    return PCol(value, valid, dtype)


def _f_atan2(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    y, x = args
    return PCol(
        r.g.op("Atan2", r.floats(y, dtype), r.floats(x, dtype)), r.both(y.valid, x.valid), dtype
    )


def _f_replace(strict: bool) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        g = r.g
        x, old, new, *rest = args
        olds, news = values_of(r, old), values_of(r, new)
        if len(news) == 1 and len(olds) > 1:
            news = news * len(olds)
        if None in olds:
            raise r.fail("replace with a null key is not supported")
        if kind(x.dtype) == "float":
            raise r.fail(
                "replace on float columns is not supported", "replace on strings or integers"
            )
        out_kind = kind(dtype)
        new_series = _pl().Series(
            news, dtype=dtype if out_kind != "str" else _pl().String, strict=False
        )
        if x.fold is not None and not strict:
            x = r.materialize(x, "replace (non-strict) on a normalised string column")
        if x.fold is not None:
            what = "replace_strict on a normalised string column"
            x = r.unfold_for(x, [str(v) for v in olds], what)
        if x.fold is not None:
            assert x.fold is not None
            matches = fold_match(r.ctx, x.value, x.fold, [str(v) for v in olds])
            idx = g.op("Mul", g.op("Cast", r.rows, to="int64"), g.scalar(len(olds), DType.INT64))
            for i in range(len(olds) - 1, -1, -1):
                m = matches[i]
                if m is not None:
                    idx = g.op("Where", m, g.scalar(i, DType.INT64), idx)
        else:
            key_series = _pl().Series(
                olds, dtype=x.dtype if kind(x.dtype) != "str" else _pl().String
            )
            idx = r.lookup([x], [key_series])
        found = g.op("Not", g.op("Equal", idx, g.scalar(len(olds), DType.INT64)))
        mapped = r._gather_static(new_series, idx)
        if strict:
            default = rest[0] if rest else r.literal(None, dtype)
            other = r._as(default, dtype)
        else:
            other = r._as(x, dtype)
        value = g.op("Where", found, mapped.value, r.full(other).value)
        if out_kind == "str":
            return PCol(value, None, dtype)
        ov = other.valid if other.valid is not None else r.rows
        valid = g.op("Where", found, mapped.valid or r.rows, ov)
        if not strict and kind(x.dtype) != "str" and x.valid is not None:
            valid = g.op("And", valid, x.valid)
        return PCol(value, valid, dtype)

    return run


def _local(dtype: Any) -> bool:
    """A datetime whose calendar fields depend on a time zone's rules (not naive / UTC)."""
    return getattr(dtype, "time_zone", None) not in (None, "UTC")


def _f_temporal(field: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        (x,) = args
        if kind(x.dtype) not in ("datetime", "date"):
            raise r.fail(f"dt.{field} needs a Datetime or Date column, got {x.dtype}")
        if _local(x.dtype):
            zone = x.dtype.time_zone
            return r.boundary_op(
                x, {"op": "field", "field": field}, dtype, f"dt.{field} in time zone {zone!r}"
            )
        value = r.g.op("CalendarField", x.value, unit=_unit(x.dtype), field=field)
        return PCol(value, x.valid, dtype)

    return run


def _f_timestamp(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    unit = str(data[1])
    return PCol(r._rescale(x.value, _unit(x.dtype), unit), x.valid, dtype)


def _f_total(unit: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    per_day = {
        "days": 1,
        "hours": 24,
        "minutes": 1440,
        "seconds": 86400,
        "milliseconds": 86_400_000,
        "microseconds": 86_400_000_000,
        "nanoseconds": 86_400_000_000_000,
    }[unit]

    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        (x,) = args
        g = r.g
        src = TIME_UNITS[_unit(x.dtype)]
        fractional = len(data) > 1 and bool(data[1])
        if fractional or kind(dtype) == "float":
            v = g.op(
                "Div", g.op("Cast", x.value, to="float64"), g.scalar(src / per_day, DType.FLOAT64)
            )
            return PCol(
                v if _ir(dtype) is DType.FLOAT64 else g.op("Cast", v, to=_ir(dtype).value),
                x.valid,
                dtype,
            )
        if per_day >= src:
            return PCol(g.op("Mul", x.value, g.scalar(per_day // src, DType.INT64)), x.valid, dtype)
        return PCol(g.op("Div", x.value, g.scalar(src // per_day, DType.INT64)), x.valid, dtype)

    return run


def _f_date(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    if _local(x.dtype):
        what = f"dt.date in time zone {x.dtype.time_zone!r}"
        return r.boundary_op(x, {"op": "date"}, dtype, what)
    return PCol(r._rescale(x.value, _unit(x.dtype), "d"), x.valid, dtype)


def _f_tz(convert: bool) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        x = args[0]
        zone = getattr(dtype, "time_zone", None)
        if not (_local(x.dtype) or _local(dtype)):
            # naive <-> UTC: the epoch is unchanged; the ingress chain records the new zone
            # so a later lifted op (convert_time_zone, a local field) types-checks
            same: dict[str, Any] = (
                {"op": "convert_time_zone", "time_zone": zone}
                if convert
                else {
                    "op": "replace_time_zone",
                    "time_zone": zone,
                    "ambiguous": "raise",  # never consulted: UTC has no DST
                    "non_existent": "raise",
                }
            )
            return replace(x, dtype=dtype, ingress=r.extend(x, same))
        if convert:
            op: dict[str, Any] = {"op": "convert_time_zone", "time_zone": zone}
            what = f"dt.convert_time_zone({zone!r})"
        else:
            ambiguous = _string_arg(r, args[1], "replace_time_zone(ambiguous=...)")
            op = {
                "op": "replace_time_zone",
                "time_zone": zone,
                "ambiguous": ambiguous,
                "non_existent": str(data[2]),
            }
            what = f"dt.replace_time_zone({zone!r})"
        return r.boundary_op(x, op, dtype, f"{what}: time zone rules (DST)")

    return run


def _f_strptime(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x = args[0]
    fmt, strict, exact = data[1], bool(data[2]), data[3] if len(data) > 3 else True
    if x.split is not None:
        raise _ingress("str.strptime of a list column")
    if not exact:
        raise r.fail(
            "str.strptime(exact=False) (searching for a date inside the string) is not supported",
            "use exact=True with the full format (strip surrounding text with str.replace "
            "first), or target='split-auto'",
            DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        )
    is_date = kind(dtype) == "date"
    op = {
        "op": "strptime",
        "format": fmt,
        "to": "date" if is_date else "datetime",
        "unit": "d" if is_date else str(dtype.time_unit),
        "time_zone": None if is_date else dtype.time_zone,
        "strict": strict,
        "ambiguous": _string_arg(r, args[1], "str.strptime(ambiguous=...)")
        if len(args) > 1
        else "raise",
    }
    if fmt not in polyfills.DATETIME_FORMATS or x.fold is not None or _local(dtype):
        what = f"str.strptime with format {fmt!r}" + (
            f" in time zone {dtype.time_zone!r}" if _local(dtype) else ""
        )
        if x.fold is not None:
            what = "str.strptime of a normalised string"
        return r.boundary_op(x, op, dtype, what)
    # shortcut: strict=True parses like strict=False in ONNX (an unparseable string is
    # null instead of an error); the source pipeline raises there, so parity skips it.
    unit = _unit(dtype)
    value = r.g.op("ParseDatetime", x.value, format=fmt, unit=unit)
    valid = r.g.op("Not", r.g.op("Equal", value, r.g.scalar(INT64_MIN, DType.INT64)))
    return PCol(value, valid, dtype, ingress=r.extend(x, op))


def _string_arg(r: _Reader, c: PCol, what: str) -> str:
    lit = r._string_literal(c)
    if lit is None:
        raise r.fail(f"{what} needs a literal string argument")
    return lit


def _f_split(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, by = args
    if data[1]:
        raise r.fail("str.split(inclusive=True) is not supported")
    x = r.materialize(x, "str.split of a normalised string")
    delimiter = _string_arg(r, by, "str.split")
    if not delimiter:
        raise r.fail("str.split('') (split into characters) is not supported")
    return PCol(x.value, None, dtype, split=(x.value, delimiter))


def _f_list_get(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    lst, index = args
    if lst.split is None:
        raise r.fail("list.get is only supported on str.split(...) results")
    i = _scalar(r, index)
    if i is None:
        raise r.fail("list.get needs a literal index")
    source, delimiter = lst.split
    value = r.g.op("StringSplitGet", source, delimiter=delimiter, index=int(i))
    return PCol(value, None, dtype)


def _f_match(mode: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        x, pat = args
        g = r.g
        text = _string_arg(r, pat, f"str.{mode}")
        regex = mode == "contains" and not data[1]
        match_mode = {"contains": "contains", "starts_with": "starts", "ends_with": "ends"}[mode]
        if not regex and x.fold is not None and fold_straddles(x.fold, text, match_mode):
            x = r.materialize(
                x,
                f"str.{mode}({text!r}) on a case-changed column (a multi-character case "
                "mapping can straddle the match)",
            )
        elif not regex:
            x = r.unfold_for(x, [text], f"str.{mode} on a normalised string column")
        if regex:
            x = r.materialize(x, "a regex str.contains on a normalised string")
            pattern = f"(?s:.*)(?:{_rust_regex(r, text)})(?s:.*)"
        elif x.fold is not None:
            folded = fold_pattern(x.fold, text, mode=match_mode)
            pattern = folded if folded is not None else "[^\\x{0}-\\x{10ffff}]"
        else:
            lit = _cls_literal(text)
            pattern = {
                "contains": f"(?s:.*){lit}(?s:.*)",
                "starts_with": f"{lit}(?s:.*)",
                "ends_with": f"(?s:.*){lit}",
            }[mode]
        hit = g.op("RegexFullMatch", x.value, pattern=pattern)
        null = r.null_mask(x)
        return PCol(hit, None if null is None else g.op("Not", null), dtype)

    return run


def _cls_literal(text: str) -> str:
    return "".join(f"\\x{{{ord(c):x}}}" for c in text)


_RUST_ONLY = re.compile(r"\\[dDwWsSbB]")


def _rust_regex(r: _Reader, pattern: str) -> str:
    """A Rust-regex pattern RE2 reads the same way, or an error."""
    if _RUST_ONLY.search(pattern.replace("\\\\", "")):
        raise r.fail(
            f"regex {pattern!r} uses \\d, \\w, \\s or \\b, which are Unicode-aware in Polars "
            "(Rust regex) and ASCII-only in ONNX's RE2",
            "spell the class out ([0-9], [A-Za-z0-9_], ...) or use literal=True",
        )
    return pattern


def _chars(r: _Reader, c: PCol, what: str) -> str | None:
    return None if kind(c.dtype) == "null" else _string_arg(r, c, what)


def _folded(
    r: _Reader, x: PCol, op: dict[str, Any], kind_: str, chars: str | None, dtype: Any
) -> PCol:
    """A strip / case change kept as an unmaterialised ``Fold`` (bounded vocabularies match
    it in ONNX); with a boundary, a fold ONNX cannot represent is lifted instead."""
    if x.split is not None:
        raise r.fail(f"str.{op['op']} on a list column")
    try:
        fold = _extend_fold(x.fold, kind_, chars)
    except Unsupported:
        if r.ctx.boundary is None or x.ingress is None:
            raise
        return r.lift(x, op, dtype, f"str.{op['op']}")
    return PCol(x.value, None, dtype, fold=fold, ingress=r.extend(x, op))


def _f_strip(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, chars = args
    text = _chars(r, chars, "str.strip_chars")
    op = {"op": "strip_chars", "side": "both", "characters": text}
    return _folded(r, x, op, "strip", text, dtype)


def _f_case(op: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        (x,) = args
        spec = {"op": "to_lowercase" if op == "lower" else "to_uppercase"}
        return _folded(r, x, spec, op, None, dtype)

    return run


def _f_strip_side(side: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        x, chars = args
        text = _chars(r, chars, f"str.strip_chars_{side}")
        op = {"op": "strip_chars", "side": side, "characters": text}
        return r.boundary_op(x, op, dtype, f"str.strip_chars_{side}")

    return run


def _int_arg(r: _Reader, c: PCol, what: str, *, nullable: bool = False) -> int | None:
    if nullable and kind(c.dtype) == "null":
        return None
    v = _scalar(r, c)
    if v is None or isinstance(v, bool | str) or not float(v).is_integer():
        raise r.fail(f"{what} needs a literal integer argument")
    return int(v)


def _f_slice(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, offset, length = args
    op = {
        "op": "slice",
        "offset": _int_arg(r, offset, "str.slice offset"),
        "length": _int_arg(r, length, "str.slice length", nullable=True),
    }
    return r.boundary_op(x, op, dtype, "str.slice")


def _f_head_tail(name: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        x, n = args
        op = {"op": name, "n": _int_arg(r, n, f"str.{name}")}
        return r.boundary_op(x, op, dtype, f"str.{name}")

    return run


def _f_str_replace(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    x, pattern, value = args
    pat = _string_arg(r, pattern, "str.replace pattern")
    val = _string_arg(r, value, "str.replace value")
    n, literal = int(data[1]), bool(data[2])
    op = {
        "op": "replace",
        "pattern": pat,
        "value": val,
        "literal": literal or is_literal_pattern(pat),
        "n": n,
    }
    return r.boundary_op(x, op, dtype, "str.replace / str.replace_all")


def _f_len_chars(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    (x,) = args
    return r.boundary_op(x, {"op": "len_chars"}, dtype, "str.len_chars")


def _f_concat(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
    sep, ignore_nulls = data[1], data[2]
    if ignore_nulls:
        raise r.fail("pl.concat_str(ignore_nulls=True) is not supported")
    g = r.g
    out: Value | None = None
    null: Value | None = None
    for c in args:
        if kind(c.dtype) != "str" or c.split is not None:
            raise _ingress(f"pl.concat_str of a {c.dtype} column (number formatting)")
        c = r.materialize(c, "pl.concat_str of a normalised string")
        if out is not None and sep:
            out = g.op("StringConcat", out, g.scalar(sep, DType.STRING))
        out = c.value if out is None else g.op("StringConcat", out, c.value)
        m = r.null_mask(c)
        if m is not None:
            null = m if null is None else g.op("Or", null, m)
    assert out is not None
    if null is not None:
        out = g.op("Where", null, g.scalar(STRING_NULL, DType.STRING), out)
    return PCol(out, None, dtype)


def _unbounded(what: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        if r.ctx.boundary is None:
            raise _ingress(what)
        raise r.fail(
            f"{what} has no ONNX lowering and is not one of the ingress boundary ops "
            "(str.slice / head / tail / replace / strip_chars* / to_lowercase / to_uppercase "
            "/ len_chars / fill_null, str.strptime, time zones)",
            "apply it before calling the model, or target='split-auto' to run this step in "
            "Python before the ONNX graph",
            DiagnosticCode.INGRESS_REQUIRES_BOUNDARY,
        )

    return run


def _scalar(r: _Reader, c: PCol) -> Any:
    arr = r.g.constants.get(c.value.name)
    if arr is None or arr.shape != ():
        return None
    return arr[()]


def _unary(op: str) -> Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]:
    def run(r: _Reader, args: list[PCol], data: tuple[Any, ...], dtype: Any) -> PCol:
        (x,) = args
        return PCol(r.g.op(op, r.floats(x, dtype)), x.valid, dtype)

    return run


_FUNCTIONS: dict[str, Callable[[_Reader, list[PCol], tuple[Any, ...], Any], PCol]] = {
    "sqrt": _unary("Sqrt"),
    "exp": _unary("Exp"),
    "log1p": _unary("Log1p"),
    "sin": _unary("Sin"),
    "cos": _unary("Cos"),
    "tan": _unary("Tan"),
    "arcsin": _unary("Asin"),
    "arccos": _unary("Acos"),
    "arctan": _unary("Atan"),
    "tanh": _unary("Tanh"),
    "atan2": _f_atan2,
    "fused": _f_fused,
    "arctan2": _f_atan2,
    "log": _f_log,
    "cbrt": _f_cbrt,
    "abs": _f_abs,
    "negate": _f_negate,
    "sign": _f_sign,
    "floor": _f_floor_ceil("Floor"),
    "ceil": _f_floor_ceil("Ceil"),
    "round": _f_round,
    "pow": _f_pow,
    "clip": _f_clip,
    "fill_null": _f_fill_null,
    "fill_null_with_strategy": _f_fill_strategy,
    "coalesce": _f_coalesce,
    "sum_horizontal": _f_horizontal("sum_horizontal"),
    "mean_horizontal": _f_horizontal("mean_horizontal"),
    "min_horizontal": _f_horizontal("min_horizontal"),
    "max_horizontal": _f_horizontal("max_horizontal"),
    "replace": _f_replace(strict=False),
    "replace_strict": _f_replace(strict=True),
    **{
        f"BooleanFunction.{n}": _f_bool(n)
        for n in (
            "IsNull",
            "IsNotNull",
            "IsNan",
            "IsNotNan",
            "IsFinite",
            "IsInfinite",
            "Not",
            "IsBetween",
            "IsIn",
        )
    },
    **{
        f"TemporalFunction.{n}": _f_temporal(f)
        for n, f in (
            ("Year", "year"),
            ("Month", "month"),
            ("Day", "day"),
            ("Hour", "hour"),
            ("Minute", "minute"),
            ("Second", "second"),
            ("WeekDay", "weekday"),
            ("OrdinalDay", "ordinal_day"),
        )
    },
    "TemporalFunction.TimeStamp": _f_timestamp,
    "TemporalFunction.Date": _f_date,
    "TemporalFunction.ConvertTimeZone": _f_tz(convert=True),
    "TemporalFunction.ReplaceTimeZone": _f_tz(convert=False),
    **{
        f"TemporalFunction.Total{u.title()}": _f_total(u)
        for u in (
            "days",
            "hours",
            "minutes",
            "seconds",
            "milliseconds",
            "microseconds",
            "nanoseconds",
        )
    },
    "StringFunction.Strptime": _f_strptime,
    "StringFunction.Split": _f_split,
    "ListFunction.Get": _f_list_get,
    "StringFunction.Contains": _f_match("contains"),
    "StringFunction.StartsWith": _f_match("starts_with"),
    "StringFunction.EndsWith": _f_match("ends_with"),
    "StringFunction.StripChars": _f_strip,
    "StringFunction.Lowercase": _f_case("lower"),
    "StringFunction.Uppercase": _f_case("upper"),
    "StringFunction.ConcatHorizontal": _f_concat,
    "StringFunction.Slice": _f_slice,
    "StringFunction.Replace": _f_str_replace,
    "StringFunction.StripCharsStart": _f_strip_side("start"),
    "StringFunction.StripCharsEnd": _f_strip_side("end"),
    "StringFunction.Head": _f_head_tail("head"),
    "StringFunction.Tail": _f_head_tail("tail"),
    "StringFunction.LenChars": _f_len_chars,
    "StringFunction.ZFill": _unbounded("str.zfill"),
    "StringFunction.PadStart": _unbounded("str.pad_start"),
    "StringFunction.PadEnd": _unbounded("str.pad_end"),
    "StringFunction.Reverse": _unbounded("str.reverse"),
    "StringFunction.Titlecase": _unbounded("str.to_titlecase"),
}


def _epoch(value: Any, unit: str) -> int:
    """A Python datetime (naive = UTC) as an int epoch in ``unit``."""
    if isinstance(value, int):
        return value
    if value.tzinfo is not None:
        value = value.astimezone(dt.UTC).replace(tzinfo=None)
    delta = value - dt.datetime(1970, 1, 1)
    us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    return int({"ns": us * 1000, "us": us, "ms": us // 1000}[unit])


def _duration(value: Any, unit: str) -> int:
    if isinstance(value, int):
        return value
    us = (value.days * 86400 + value.seconds) * 1_000_000 + value.microseconds
    return int({"ns": us * 1000, "us": us, "ms": us // 1000}[unit])


# ============================================================================ entry point


def input_dtype(ir: DType, meta: ColMeta) -> Any:
    """The Polars dtype a frame column has as a step's input."""
    pl = _pl()
    if meta.polars_dtype is not None:
        return meta.polars_dtype
    if meta.temporal == "d":
        return pl.Date
    if meta.temporal:
        return pl.Datetime(meta.temporal, meta.tz)
    return {
        DType.FLOAT64: pl.Float64,
        DType.FLOAT32: pl.Float32,
        DType.INT64: pl.Int64,
        DType.INT32: pl.Int32,
        DType.BOOL: pl.Boolean,
        DType.STRING: pl.String,
    }[ir]


def compile_polars_step(est: Any, frame: Frame, ctx: Context) -> Frame:
    """Lower the Polars transformation ``est`` applied to ``frame``."""
    where = ctx.graph.provenance
    schema: dict[str, Any] = {}
    for block in frame.blocks:
        for j, name in enumerate(block.names):
            if name in schema:
                raise Unsupported(f"duplicate column name {name!r} reaches a Polars step")
            schema[name] = input_dtype(block.dtype, block.meta_of(j) or ColMeta())
    try:
        lf = capture(est, schema)
    except EagerAccess as exc:
        raise Unsupported(
            f"{type(est).__name__} inspects data values in Python ({exc}), so its output is "
            "not a Polars plan skiln can compile",
            "express the step with Polars expressions on the frame it receives (with_columns, "
            "select, when/then, str/dt functions); keep fitted statistics as attributes",
            DiagnosticCode.UDF_REJECTED,
        ) from None
    except Unsupported:
        raise
    except Exception as exc:  # user code written for pandas/NumPy fails on a Polars frame
        raise Unsupported(
            f"{type(est).__name__} is not a Polars transformation skiln can read: calling it on "
            f"a Polars frame raised {type(exc).__name__}: {exc}",
            "write custom steps with Polars expressions (df.with_columns(...)) and pass a "
            "Polars DataFrame sample, or use target='split-auto' to run it outside the graph",
        ) from None
    reader = _Reader(ctx, frame, lf, where)
    ctx.polars_steps += 1
    table = reader.plan()
    return _to_frame(reader, table)


def _to_frame(r: _Reader, table: dict[str, PCol]) -> Frame:
    g = r.g
    blocks = []
    for name, col in table.items():
        r.column = name
        r.node_kind = "output"
        col = r.full(col)
        k = kind(col.dtype)
        if col.split is not None:
            raise r.fail("a list column (str.split without .list.get) leaves the Polars step")
        meta = ColMeta(polars_dtype=col.dtype, valid=col.valid, fold=col.fold, ingress=col.ingress)
        value = col.value
        discrete = True
        if k == "float":
            discrete = False
            if col.valid is not None:
                value = g.op("Where", col.valid, value, g.scalar(math.nan, value.dtype))
        elif k in ("int", "bool") and col.valid is not None:
            ftype = r.ctx.ftype
            num = g.op("Cast", value, to=ftype.value)
            value = g.op("Where", col.valid, num, g.scalar(math.nan, ftype))
        elif k in ("datetime", "date"):
            r._check_tz(col.dtype)
            if col.valid is not None:
                value = g.op("Where", col.valid, value, g.scalar(INT64_MIN, DType.INT64))
            meta = replace(
                meta, temporal=_unit(col.dtype), tz=getattr(col.dtype, "time_zone", None)
            )
        elif k == "duration":
            raise r.fail(
                "a Duration column leaves the Polars step",
                "convert it with .dt.total_seconds() (or similar)",
            )
        elif k == "null":
            value = g.op(
                "Where", r.rows, g.scalar(math.nan, r.ctx.ftype), g.scalar(math.nan, r.ctx.ftype)
            )
            meta = replace(meta, valid=None)
            discrete = False
        elif k != "str" and k not in ("int", "bool"):
            raise r.fail(f"output column of dtype {col.dtype} is not supported")
        blocks.append(Block(g.op("Unsqueeze", value, axes=[1]), (name,), (discrete,), (meta,)))
    return Frame(tuple(blocks))
