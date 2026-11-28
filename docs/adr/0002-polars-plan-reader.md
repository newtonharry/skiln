# ADR 0002: Read Polars steps from Polars' own typed plan

## Status

Accepted (Milestone 3).

## Context

Users write feature engineering as ordinary scikit-learn transformers in Polars, eager
(`df.with_columns(...)`) or lazy. skiln must compile them without users importing skiln
or changing style, and Polars internals change between releases.

Options considered:

1. **Re-implement expression parsing** from Python objects (`pl.Expr`): no stable public
   structure; every operator would need its own reflection.
2. **Deprecated JSON plan serialisation** (`LazyFrame.serialize(format="json")`): untyped
   (no resolved dtypes, implicit casts missing), deprecated, binary blobs for data.
3. **`NodeTraverser`** (`lf._ldf.visit()`), the typed IR cudf-polars consumes: optimised,
   every expression has a resolved dtype and Polars' implicit casts are explicit `Cast`
   nodes; versioned (`nt.version()`).

## Decision

Use the `NodeTraverser` (option 3), isolated in `src/skiln/frontends/polars_reader.py`:
no other module touches Polars internals.

- The user's `transform` is called once on a `_Capture`, a stand-in delegating to a
  `LazyFrame` whose source is a Python IO plugin (`PythonScan`). An empty in-memory frame
  would let the optimiser drop `sort`/`head` (it knows the frame is empty), hiding batch
  operations; predicate and slice pushdown are disabled for the same reason.
- Python-side data access (`len`, indexing, `to_numpy`, ...) raises inside the capture
  and is reported as `SKL004`.
- Plan format 14.x (Polars 1.44) is tested. Another major version gets a warning and is
  read if its node shapes match; parity verification still checks the result.

## Consequences

- Exact dtypes make null semantics, integer division, casts and comparisons faithful.
- A Polars upgrade that changes the IR only touches one module.
- Polars' optimiser runs before skiln sees the plan (e.g. CSE columns, fused
  multiply-add): those forms are part of the supported surface and are tested.
