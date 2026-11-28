# ADR 0001: ONNX emitter — raw `onnx.helper` behind an internal builder

- Status: Accepted
- Date: 2026-11-28
- Milestone: 0

## Context

skiln compiles fitted pipelines to standard ONNX graphs pinned to `ai.onnx:21` +
`ai.onnx.ml:5`. Two hard requirements drive the emitter choice:

1. **Native float64 trees.** `ai.onnx.ml:5` `TreeEnsemble` must carry `DOUBLE`
   `nodes_splits` and `leaf_weights`, per-node `nodes_modes` and
   `nodes_missing_value_tracks_true`, so thresholds are never rounded through float32.
2. **Ingress string ops.** Opset-20 `StringSplit`, `RegexFullMatch` and a guarded
   `Cast(string -> double)` must be expressible.

Every artifact must pass `onnx.checker.check_model(full_check=True)`, run on ORT
`CPUExecutionProvider`, and serialize byte-for-byte identically across runs (the
manifest pins SHA-256 hashes).

Candidates: [`spox`](https://github.com/Quantco/spox) (typed, eagerly inferred graph
builder) and raw `onnx.helper` / `numpy_helper`.

## Spike

`spikes/emitter_spike.py` builds the same two graphs with each emitter. Environment:
Python 3.12.3, `onnx==1.23.2`, `onnxruntime==1.32.0`, `spox==0.18.2`, Linux x86_64.

Tree test graph: two trees, SUM aggregation, modes `BRANCH_LEQ`, `BRANCH_LT`,
`BRANCH_GT`, thresholds `0.1` (not float32-representable), `nextafter(2.5, +inf)`
and `1/3`, mixed missing-value routing. Inputs: `t - 1e-12`, `t`, `t + 1e-12`,
`nextafter(t, ±inf)` and `NaN` for every threshold, compared exactly
(`np.array_equal`) to a pure-Python float64 reference.

String test graph: `StringSplit("|")` → `RegexFullMatch(numeric)` → `Where(match,
token, "NaN")` → `Cast(double)` on `["1.5|abc|-2e3", "x||.25", "NaN|7", ""]`.

### Results

```
onnx=1.23.2 onnxruntime=1.32.0
helper.tree      ok=True opsets={'': 21, 'ai.onnx.ml': 5} ir=10 rows=15 max_abs_err=0.000e+00
helper.strings   ok=True opsets={'': 21, 'ai.onnx.ml': 5} ir=10 V=[[1.5, nan, -2000.0], [nan, nan, 0.25], [nan, 7.0, nan], [nan, nan, nan]] lengths=[3, 3, 2, 0]
spox.tree        ok=True opsets={'': 14, 'ai.onnx.ml': 5} ir=10 rows=15 max_abs_err=0.000e+00
spox.strings     ok=True opsets={'': 21} ir=10 V=[[1.5, nan, -2000.0], [nan, nan, 0.25], [nan, 7.0, nan], [nan, nan, nan]] lengths=[3, 3, 2, 0]
helper.tree      deterministic=True
helper.strings   deterministic=True
spox.tree        deterministic=True
spox.strings     deterministic=True
```

Determinism was checked by building each graph in two fresh interpreter processes and
comparing SHA-256 of `SerializeToString()`.

| Criterion | `onnx.helper` | `spox` |
| --- | --- | --- |
| float64 `TreeEnsemble` (opset 5), exact routing at `t±1e-12` and `NaN` | pass | pass |
| `StringSplit` / `RegexFullMatch` / guarded `Cast` | pass | pass |
| `check_model(full_check=True)` + ORT CPU | pass | pass |
| Byte-identical across processes | pass | pass |
| Opset imports exactly `ai.onnx:21` + `ai.onnx.ml:5` | yes (explicit) | **no**: emits the minimal set (`ai.onnx:14` for a pure-ML graph; drops `ai.onnx.ml` from a string-only graph) |
| Graph shape | exactly the nodes written | adds an `Identity` per graph output |
| Warm build, small graphs | 0.04–0.05 ms | 0.49–1.15 ms |
| Warm build, 500 trees × depth 6 (31,500 nodes) | 10.1 ms | 20.8 ms |
| Serialized size, 31,500-node ensemble | 1,076,985 B | 1,077,065 B |
| Wrong-dtype attribute (float32 splits, float64 input) | caught at `check_model` | caught at node construction |
| Extra core dependency | none (`onnx` is already needed for the checker) | `spox` |

Both emitters produced identical ORT outputs on 1,000 random rows of the 31,500-node
ensemble (with `NaN` injected).

### Runtime quirks found during the spike

These depend on ONNX Runtime and `onnx.reference`, not on the emitter, so they apply
to both candidates. `tests/unit/test_tree_ensemble_opset5_smoke.py` pins each one so a
behaviour change in a new ORT release shows up as a test failure.

1. **`BRANCH_NEQ` ignores `nodes_missing_value_tracks_true`.** NaN always takes the
   true branch of a NEQ node, even with the flag set to 0. `onnx.reference` behaves the
   same way. The other five modes follow the flag. The compiler must not emit NEQ
   nodes whose NaN branch has to be false: rewrite them as `EQ` with the branches
   swapped.
2. **`Cast(string -> double)` raises on `ERANGE`.** ORT parses with `std::stod`, so
   `"1e400"`, `"1.8e308"`, subnormals such as `"1e-320"`, and 400-digit integers abort
   the whole `run()` call with `RUNTIME_EXCEPTION: stod`. Python `float()` parses all
   of these without error. Bare `Cast` also accepts strings that a strict parser should
   reject: leading and trailing whitespace (`" 1.5"`) and hex floats (`"0x1p3"`). A
   numeric `RegexFullMatch` guard fixes the leniency but not the range problem. The
   Milestone 1 ingress guard therefore also has to bound the mantissa length and the
   exponent, and send anything outside that range to the null path.

### Further quirks found in Milestone 1

3. **No float64 kernels for `Erf`, `Tan`, `Asin`, `Acos`, `Atan`** (ORT 1.32 CPU). The
   legalizer lowers `Tan` to `Sin / Cos` and runs the others in float32 between two
   casts, with an `SKL006` warning.
4. **Transcendental functions are not bit-identical to NumPy.** NumPy's SIMD `cos`
   returns `cos(4*pi/7)` as `-0.22252093395631434`; ORT returns `-0.22252093395631442`.
   Trees fitted on such features can split on that last bit, so parity verification,
   not the emitter, is the guard (`SKL007`).
5. **`Clip`, `Max` and `Sign` propagate NaN**, matching NumPy, and the double
   `LabelEncoder` (`keys_tensor`) matches a NaN key, so missing numeric categories need
   no special casing.

## Decision

Use **raw `onnx.helper` / `numpy_helper`** wrapped in a thin internal skiln graph
builder (Milestone 1). `spox` is not a core dependency; it stays in the `dev` group only
so the spike stays reproducible.

Reasons, in order:

1. **Exact opset pinning.** The manifest contract records `ai.onnx:21` +
   `ai.onnx.ml:5`. spox computes the minimal import set, so we would have to rewrite
   `opset_import` after every build, which loses the main benefit of using it.
2. **What we write is what ships.** No inserted `Identity` nodes, no renaming, so
   node names can carry skiln provenance (`step_path`) straight into diagnostics.
3. **Fewer dependencies, faster builds.** `onnx` is already a core dependency for
   `check_model`; trees dominate graph size and build about 2× faster with `helper`.
4. **Same correctness.** The float64 and string-op behaviour is identical. Both
   reject a float32/float64 attribute mismatch with the same `ShapeInferenceError`.

## Consequences

- The internal builder must do what spox would do for us: run
  `onnx.shape_inference.infer_shapes(strict_mode=True)` and
  `check_model(full_check=True)` on every compiled graph, and map inference errors
  back to the node's provenance. Errors surface at the end of compilation rather than
  at node construction, so node names must encode `step_path`.
- Builders must pass explicit `ir_version=10` and the opset pair, and never rely on
  `helper.make_model` defaults, which change with the installed `onnx`.
- Thresholds and leaf weights are passed as `numpy_helper.from_array(float64)` tensor
  attributes. They are never converted through Python lists of floats or float32.
- Revisit if spox adds explicit opset-import control and stops inserting output
  `Identity` nodes, or if hand-written shape bookkeeping becomes a measurable source
  of bugs.
