"""Row-level access to verification batches: numpy arrays, pandas and polars DataFrames.

The fuzzer and the shrinker build new batches cell by cell and must hand scikit-learn the
same container type (and column dtypes) the user's sample has. pandas and polars are
imported from the sample's own module, never at import time.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from skiln.ir.schema import is_null, is_pandas, is_polars
from skiln.ir.types import InputSchema


def n_rows(batch: Any) -> int:
    return int(batch.shape[0])


def head(batch: Any, n: int) -> Any:
    """The first ``n`` rows."""
    if is_pandas(batch):
        return batch.iloc[:n]
    if is_polars(batch):
        return batch.head(n)
    return batch[:n]


def take(batch: Any, rows: Sequence[int]) -> Any:
    """Rows ``rows`` in that order (pandas: with a fresh 0..n-1 index)."""
    idx = np.asarray(rows, dtype=np.int64)
    if is_pandas(batch):
        return batch.iloc[idx].reset_index(drop=True)
    if is_polars(batch):
        return batch[idx]
    return batch[idx]


def cells(batch: Any, schema: InputSchema, i: int) -> list[Any]:
    """Row ``i`` as one value per schema column."""
    if is_pandas(batch):
        return [batch[name].iloc[i] for name in schema.names]
    if is_polars(batch):
        return [batch[name][i] for name in schema.names]
    return list(np.asarray(batch)[i])


def json_scalar(v: Any) -> Any:
    """A JSON-safe rendering of one cell or output value."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if v is None or isinstance(v, int | float | str | bool):
        return v
    return repr(v)


def json_values(x: Any) -> Any:
    """One output row (scalar or vector) as JSON-safe values."""
    arr = np.asarray(x)
    if arr.ndim == 0:
        return json_scalar(arr.item() if arr.dtype.kind != "O" else arr[()])
    return [json_values(v) for v in arr]


def row_dict(batch: Any, schema: InputSchema, i: int) -> dict[str, Any]:
    return {
        name: json_scalar(v) for name, v in zip(schema.names, cells(batch, schema, i), strict=True)
    }


def build(sample: Any, schema: InputSchema, rows: list[list[Any]]) -> tuple[Any, list[int]]:
    """A batch of ``sample``'s container type and column dtypes holding ``rows``.

    Returns the batch and the indices (into ``rows``) it kept: a row with a value the
    sample's column dtype cannot hold (e.g. a string in a pandas ``Enum``-like column)
    is dropped rather than coerced.
    """
    columns = [[r[j] for r in rows] for j in range(len(schema.columns))]
    makers = _makers(sample, schema, columns)
    keep = np.ones(len(rows), dtype=bool)
    for make, values in zip(makers, columns, strict=True):
        keep &= _representable(make, values)
    kept = [int(i) for i in np.flatnonzero(keep)]
    kept_columns = [[values[i] for i in kept] for values in columns]
    built = [make(values) for make, values in zip(makers, kept_columns, strict=True)]
    names = list(schema.names)
    if is_pandas(sample):
        pd = importlib.import_module("pandas")
        return pd.DataFrame(dict(zip(names, built, strict=True))), kept
    if is_polars(sample):
        pl = importlib.import_module("polars")
        return pl.DataFrame(built), kept
    out = np.empty((len(kept), len(names)), dtype=_ndarray_dtype(sample, kept_columns))
    for j, col in enumerate(built):
        out[:, j] = col
    return out, kept


Maker = Callable[[list[Any]], Any]


def _makers(sample: Any, schema: InputSchema, columns: list[list[Any]]) -> list[Maker]:
    """One column constructor per schema column, keeping the sample's column dtype."""
    if is_pandas(sample):
        pd = importlib.import_module("pandas")

        def pandas_column(name: str) -> Maker:
            dtype = sample[name].dtype

            def make(vals: list[Any]) -> Any:
                if isinstance(dtype, pd.CategoricalDtype):  # pandas would coerce to NaN
                    outside = [v for v in vals if not is_null(v) and v not in dtype.categories]
                    if outside:
                        raise ValueError(f"{outside[0]!r} is not a category of {name!r}")
                return pd.Series(vals, dtype=dtype)

            return make

        return [pandas_column(name) for name in schema.names]
    if is_polars(sample):
        pl = importlib.import_module("polars")

        def polars_column(name: str) -> Maker:
            return lambda vals: pl.Series(name, vals, dtype=sample.schema[name])

        return [polars_column(name) for name in schema.names]
    dtype = _ndarray_dtype(sample, columns)
    return [lambda vals: _array(vals, dtype) for _ in schema.names]


def _ndarray_dtype(sample: Any, columns: list[list[Any]]) -> np.dtype[Any]:
    dtype: np.dtype[Any] = sample.dtype
    if dtype.kind == "U":  # widen so long probe strings are not silently truncated
        longest = max((len(v) for col in columns for v in col if isinstance(v, str)), default=1)
        return np.dtype(f"<U{max(dtype.itemsize // 4, longest)}")
    return dtype


def _array(values: list[Any], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    if dtype.kind == "O":
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return out
    if dtype.kind in "iub" and any(
        isinstance(v, float) and not float(v).is_integer() for v in values
    ):
        raise ValueError("non-integral value for an integer array")  # numpy would truncate
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(values, dtype=dtype)


def _representable(make: Maker, values: list[Any]) -> np.ndarray[Any, Any]:
    """Which values ``make`` accepts (checked one by one only if the column fails)."""
    try:
        make(values)
        return np.ones(len(values), dtype=bool)
    except Exception:  # pandas/polars raise library-specific errors for unrepresentable cells
        pass
    ok = np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        try:
            make([v])
            ok[i] = True
        except Exception:
            ok[i] = False
    return ok
