# ADR 0003: Two escape hatches: a declarative ingress boundary and an automatic split

## Status

Accepted (Milestone 4).

## Context

Some pipelines cannot live in one standard ONNX graph:

- **Ingress string and date work** ONNX has no op for: substrings, regex replacement,
  case mapping, string length, free-format date parsing, time-zone rules.
- **Hard walls**: Python UDFs (`map_elements`), batch aggregates (`x - x.mean()`,
  `.over()`), raw pandas feature code, text encoders (`GapEncoder`, `MinHashEncoder`).

Serving must stay `onnxruntime` + `numpy` wherever possible, results must match the
source pipeline exactly (or within tolerance), and anything skiln cannot reproduce must
fail closed.

Options considered for ingress:

1. **Custom ONNX ops / contrib domains**: rejected in ADR 0001 (non-standard runtimes).
2. **Pickle the Polars step** and run it at serving time: needs Polars at serving.
3. **A declarative op list** executed by a small standard-library + NumPy interpreter,
   validated against Polars by differential tests: portable to other languages.

Options considered for hard walls:

1. Reject them (no deployment path).
2. **Split the pipeline**: run the unconvertible prefix in Python (as pickled), compile
   the rest.

## Decision

**`target="onnx-boundary"`** uses option 3. The Polars reader tracks, for each
string/datetime column that is a pure function of one raw input column, its chain of
boundary ops (`backend/boundary.py`: `Ingress`). An op ONNX cannot express lifts the
whole chain into `boundary.json` (one extra graph input per chain); ops `onnx-strict`
already handles stay in the graph. The executor (`runtime/boundary.py`) reproduces
Polars 1.44: Rust `char` indexing, Unicode 16 case mapping (a small table patches
Python's older Unicode data), Rust-regex semantics for an accepted subset (translated to
Python `re`, with Rust's empty-match iteration and `$name` expansion), chrono's
`strptime` grammar plus Polars' fixed-width fast path (whose `%y` and negative `%Y`
quirks differ from chrono), and `zoneinfo` for DST (ambiguous / non-existent handling as
Polars). Each is pinned by differential tests against Polars over every code point,
thousands of fuzzed date strings and DST edges. The spec is versioned with a JSON Schema
and hashed in the manifest; nulls travel as the string null token and `INT64_MIN`, so
`None` and `""` never collide.

**`target="split-auto"`** uses option 2: the earliest cut `k` such that `pipe[k:]`
compiles to `onnx-strict` on `pipe[:k].transform(sample)`. The prefix is pickled
(`prefix.pkl`), hashed in the manifest and verified before unpickling; only split-auto
bundles ever unpickle. The handoff contract (schemas, steps on each side and why, ONNX
size, scorecard) is recorded in `metadata.split`. Verification always runs on the
composed model against the original pipeline.

## Consequences

- `onnx-boundary` bundles still serve with zero compiler or dataframe imports.
- The boundary op set is deliberately small; anything outside it (other regex features,
  `%z`, `exact=False`, ops on non-ingress columns) fails closed with `SKL005` and a
  `split-auto` hint.
- The executor's exactness depends on Polars' semantics; a Polars upgrade that changes
  them must be caught by the differential tests (`tests/unit/test_boundary.py`).
- `split-auto` bundles inherit pickle's constraints: the prefix's libraries (and
  versions) must be installed at serving, and custom steps must be importable
  module-level classes. The suffix is always `onnx-strict`, so the ONNX half needs only
  ONNX Runtime.
