# Architecture

skiln is a compiler. Its input is a fitted pipeline and a sample; its output is a bundle
that ONNX Runtime can serve, plus evidence that the bundle computes what the pipeline
computes. Nothing in between is allowed to guess: every step either compiles exactly or
is rejected with a diagnostic naming the step and a fix.

```
fitted pipeline + sample
        │
        ▼
 ┌──────────────────┐   ir/schema.py            input schema from the sample
 │ Frontends        │   frontends/sklearn_walker.py, trees.py, skrub_walker.py
 │                  │   frontends/polars_reader.py (the only module touching Polars internals)
 └────────┬─────────┘
          ▼  typed SSA IR, every node tagged with its pipeline step (ir/graph.py)
 ┌──────────────────┐
 │ Legalizer        │   backend/legalizer.py + backend/polyfills.py
 └────────┬─────────┘
          ▼  ops that map 1:1 onto ai.onnx:21 + ai.onnx.ml:5
 ┌──────────────────┐
 │ Emitter          │   backend/emitter.py (raw onnx.helper, deterministic bytes)
 └────────┬─────────┘
          ▼  model.onnx (+ boundary.json, + prefix.pkl)
 ┌──────────────────┐
 │ Verifier         │   verify/parity.py, fuzz.py, shrink.py
 └────────┬─────────┘
          ▼
 bundle: manifest.json (SHA-256 per file), runtime/ (onnxruntime + numpy only)
```

`compiler.py` drives the stages. `skiln.check` and `skiln.export` share it; `check`
returns the report, `export` raises `PortabilityError` unless the report is clean.
`skiln.api` imports the compiler lazily, so `import skiln` on a serving host loads only
the runtime.

## Frontends

**Schema inference** (`ir/schema.py`) fixes the bundle's input contract from the sample:
NumPy, pandas or Polars, cross-checked with the pipeline's `feature_names_in_`.
Datetimes become int64 epochs with `INT64_MIN` as null; string columns stay strings.

**scikit-learn walker** (`frontends/sklearn_walker.py`) dispatches on the exact class
(`type(est) is StandardScaler`, so a subclass that overrides `transform` is reported, not
compiled as its parent) and descends into `Pipeline`, `ColumnTransformer`,
`FeatureUnion` and `TransformedTargetRegressor`. Values flow as a `Frame` of typed blocks
(`frontends/frame.py`); each column carries a *discrete* flag (one-hot, codes, missing
flags) that the verifier later requires to match bit for bit.

**Trees** (`frontends/trees.py`) turn every scikit-learn, XGBoost and LightGBM tree model
into one `ai.onnx.ml:5` `TreeEnsemble` with float64 split values and leaf weights.
Each library's comparison is reproduced exactly: scikit-learn's classic trees cast X to
float32 before comparing (the graph casts too), XGBoost compares `x < t` in float32,
LightGBM `x <= t` in float64 with its per-feature missing type, and NaN follows each
node's learned default direction.

**skrub walker** (`frontends/skrub_walker.py`) replays the per-column chain a fitted
`TableVectorizer` recorded (`CleanNullStrings`, `ToFloat`, `OneHotEncoder`,
`DatetimeEncoder`, ...) and rejects text encoders by column name.

**Polars reader** (`frontends/polars_reader.py`, [ADR 0002](adr/0002-polars-plan-reader.md))
calls a custom step's `transform` once on a stand-in frame backed by an empty
`LazyFrame`, then reads the plan Polars built through its own typed `NodeTraverser`
interface. This is version-isolated: one module touches Polars internals, it checks the
plan format version, and another major version works only if its node shapes match.
Anything that would read data in Python (`len(df)`, `.to_numpy()`, `map_elements`) or
make a row depend on other rows (`filter`, `.over()`, `mean()`) is rejected with the plan
node and output column it came from.

## Typed SSA IR

`ir/graph.py` is the hand-off between frontends and backend: single-assignment values
with a dtype and shape, high-level ops (`Log1p`, `Clip`, `TreeEnsemble`, string
matching, lookups), and a `Provenance` on every node naming the pipeline step that
produced it. Values are named deterministically, so compiling the same pipeline twice
yields the same graph. Diagnostics (`ir/diagnostics.py`) carry a stable code (`SKL001`
... `SKL010`), the provenance, and a fix hint.

## Legalizer and polyfills

`backend/legalizer.py` lowers the IR to ops that exist one-to-one in `ai.onnx:21` +
`ai.onnx.ml:5`, and fails closed on anything it does not know. `backend/polyfills.py`
holds pure-ONNX lowerings for what ONNX Runtime's CPU provider lacks: float64 `atan` /
`asin` / `acos` / `atan2` from a Remez minimax kernel (re-derived by
`spikes/remez_atan.py`), numerically careful `log1p` / `expm1`, a guarded string-to-number
cast, bounded-vocabulary string normalisation as one `RegexFullMatch` per category, and
lookups (`replace`, static joins) as `LabelEncoder` + `Gather`. No custom ops and no
contrib domains, ever.

## Emitter

`backend/emitter.py` ([ADR 0001](adr/0001-onnx-emitter.md)) serializes the legalized
graph with raw `onnx.helper`: explicit `ir_version` and opset imports, initializers in
insertion order, strict shape inference and `onnx.checker.check_model(full_check=True)`.
The bytes are deterministic, which is what lets the manifest pin a SHA-256 per file.

## Escape hatches ([ADR 0003](adr/0003-boundary-and-split.md))

**`onnx-boundary`** (`backend/boundary.py`, `runtime/boundary.py`). The Polars reader
tracks, for each string or datetime column that is a pure function of one raw input, the
chain of ops computing it. When it meets an op ONNX cannot express (`str.slice`,
`str.replace_all`, arbitrary `strptime`, non-UTC time zones, ...), it lifts the maximal
chain into `boundary.json`, which becomes one extra graph input; the rest of the step
keeps compiling to ONNX. `boundary.json` is versioned, schema-validated and executed by a
standard-library + NumPy codec (Unicode 16 case mapping, a Rust-regex subset, chrono's
`strptime` grammar, `zoneinfo`), so a non-Python runtime can implement it too. String
nulls travel as a reserved token, so `None` and `""` never collide.

**`split-auto`** (`backend/partitioner.py`). For a `Pipeline`, it finds the earliest cut
`k` such that `pipe[k:]` compiles to `onnx-strict` on `pipe[:k].transform(sample)`. That
is the longest pure-ONNX suffix. `pipe[:k]` is pickled into `prefix.pkl` (SHA-256 pinned,
checked before unpickling); the handoff schema and why each prefix step stayed in Python
are recorded in `manifest.metadata["split"]`.

## Verifier

`verify/parity.py` runs the compiled model next to the source pipeline on the sample, a
single row, odd-sized batches (`N = 3`, `N = 7`) and, in `"adversarial"` mode, rows from
`verify/fuzz.py`. The fuzzer is deterministic and white-box: besides column probes (NaN,
infinities, signed zero, extremes, unseen / padded / re-cased strings, nulls), it reads
the fitted pipeline and probes every tree threshold at `t`, `t ± 1e-12`, `nextafter` and
the float32 neighbours, mapped back to raw columns through imputers and affine scalers,
plus encoder categories, bin edges, spline knots, boundary patterns, invalid dates and
DST edges. Rows the source pipeline itself rejects are skipped and counted.

Discrete outputs must match exactly; continuous ones within `atol + rtol·|expected|`,
with NaN in the same cells. On a mismatch, `verify/shrink.py` reduces the failure to one
row, the columns that trigger it, and the first pipeline step that diverges (bisecting
over `pipe[:k]`, then compiling single steps on scikit-learn's own intermediate data),
and attaches all of it to the `SKL007` diagnostic.

## Bundle and runtime

`runtime/bundle.py` writes bundles atomically (temporary directory, then rename) and
rejects symlinks, truncated or modified files and unknown manifest versions on load.
`runtime/manifest.py` holds the versioned manifest and its JSON Schema;
`runtime/model.py` holds `PortableModel`, which validates inputs against the schema,
runs the boundary codec or the split prefix, and calls ONNX Runtime.

The runtime's hard invariant is that nothing under `skiln.runtime` (or `skiln.ir.types`)
imports scikit-learn, Polars, pandas, XGBoost, LightGBM, skrub, onnx or spox. Tests check
it in a fresh `python -I` process, and CI also serves bundles from a virtual environment
that has only `onnxruntime`, `numpy` and `skiln --no-deps`
(`benchmarks/serving_isolation.py`).

## Tests and benchmarks

- `tests/unit/`: per-component behaviour, including three-way tree checks against
  [Treelite](https://treelite.readthedocs.io) (a dev-only dependency).
- `tests/ood/` Ring 1 (default, offline): four pools of realistic pipelines registered as
  `CASES` and run through `tests/ood/harness.py`. Each case checks fail-closed walls,
  preprocessing parity, prediction parity and adversarial verification.
- `tests/ood/pool_extended.py` Ring 2 (`pytest -m ood_extended`): six OpenML datasets and
  300-500-tree ensembles.
- `benchmarks/ood_scorecard.py` runs the Ring-1 `CASES` and writes
  [`scorecard.md`](scorecard.md): parity, artifact size, node count, latency and serving
  isolation per pipeline.
