# skiln

Compile fitted **scikit-learn** + **polars** pipelines (plus XGBoost, LightGBM and
skrub) to verified, standard **ONNX Runtime** artifacts.

skiln emits only standard operators, pinned to `ai.onnx:21` + `ai.onnx.ml:5`. It does
not use custom ops or contrib domains. Trees keep native float64 thresholds. Every
export is checked for parity against the source pipeline, and anything that cannot be
compiled faithfully is reported with the pipeline step it came from and a fix hint.
The resulting bundle is served with nothing but `onnxruntime` and `numpy`.

> **Status: pre-alpha (Milestone 2).** `skiln.check` and `skiln.export` compile the
> scikit-learn steps listed below and verify parity on the sample, a single row and
> adversarial probe rows; a failure is shrunk to one row and the first diverging
> pipeline step. The polars frontend comes in a later milestone; the
> `skiln check`/`export`/`verify` CLI commands are not wired up yet.

## API preview

```python
import skiln

# Training side
report = skiln.check(pipeline, X_sample, target="onnx-strict")
print(report.format())  # errors and warnings, each with its step and a fix hint

model = skiln.export(
    pipeline,
    X_sample,
    target="onnx-strict",  # or "onnx-boundary", "split-auto"
    precision="float64",
    verify="adversarial",  # parity on the sample + boundary / NaN / OOD probes
    atol=1e-5,
    rtol=1e-5,
    to="bundles/price_v1",
)

# Serving side (works now): imports only onnxruntime + numpy
model = skiln.load("bundles/price_v1")  # verifies the manifest and SHA-256 of every file
# skiln.load(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]) also works
model.predict(polars_df)  # also accepts a numpy array, dict of arrays, pandas
```

```console
$ skiln inspect bundles/price_v1
bundle:     bundles/price_v1
integrity:  OK (sha256 verified for 2 artifact(s))
task:       regression
target:     onnx-strict
precision:  float64
opsets:     ai.onnx:21, ai.onnx.ml:5
...
```

## Parity verification

`verify=` picks what `export`/`check` compare against the source pipeline:

| Mode | Batches |
| --- | --- |
| `"adversarial"` (default) | the sample, its first row alone (`N = 1`), about 40-120 fuzzed probe rows, and odd slices of them (`N = 3`, `N = 7`) |
| `"sample"` | the sample and its first row alone |
| `"none"` | no parity check (the model is returned unverified) |

The fuzzer is deterministic (fixed seed, fixed row budget). Each probe row is a sample
row with one column replaced: NaN, +-inf, -0.0, values far outside the sample range,
int32/int64 extremes, unseen, empty, padded (`"  val\t"`) and re-cased strings, nulls.
On wide tables the column budget is spread so every kind of probe (NaN, out of range,
inf, zero) reaches some columns. Values a pandas `category` column cannot hold are
dropped, never coerced to NaN.
It also reads the fitted pipeline: every tree split threshold `t` is probed at
`t +- 1e-12`, `nextafter(t, +-inf)`, `t` and the float32 values either side of it (mapped
back to raw columns through imputers and affine scalers), plus NaN on every split
feature, encoder categories (including infrequent ones), `KBinsDiscretizer` edges,
`SplineTransformer` knots and `Binarizer` thresholds. Rows the source pipeline itself
rejects (NaN without an imputer, unknown categories with `handle_unknown="error"`,
Box-Cox on `x <= 0`) are outside its domain and are skipped and counted, never failed.
A row the source accepts and the compiled model rejects is a failure.

Discrete outputs (labels, one-hot, codes) must match exactly; continuous ones within
`atol + rtol * |expected|` with NaN/inf in the same cells. Classifier rows whose top two
probabilities are within `1e-7` are counted as near ties (labels are still compared).
`model.parity_report` records `mode`, `rows_checked`, `fuzz_rows_generated`,
`fuzz_rows_checked`, `fuzz_rows_skipped_domain`, per-check `max_abs_error`,
`max_rel_error`, `exact_match`, `near_tie_rows`, and `passed`. If reading the fitted
pipeline fails, the remaining checks still run, `fuzz_white_box_error` says why and the
report carries an `SKL007` warning. `atol` and `rtol` must be finite numbers `>= 0`, and
the sample needs at least one row (`SKL009` otherwise).

On a mismatch, `SKL007` carries a shrunk counterexample: one input row that fails on its
own, the columns that trigger it (the others reset to a passing sample row), the
expected and actual outputs, and, for a `Pipeline` (also inside
`TransformedTargetRegressor`), the first step that diverges, found by bisecting over
prefixes `pipe[:k]` and, where a prefix cannot be compiled alone, by compiling single
steps on scikit-learn's own intermediate data. A step that matches on scikit-learn's exact
input is not blamed: the bisection note then says the drift came from earlier steps
(within tolerance there) and crossed a boundary in that step:

```text
ERROR   SKL007 compiled model differs from the source pipeline (atol=1e-05, rtol=1e-05): adversarial.predict: 2 of 42 row(s) differ ...
        at: prep2 (ColumnTransformer)
        first failing step: prep2 (ColumnTransformer)
        bisection: pipe[:2] diverges; pipe[:1] cannot be compiled alone; step 'prep2' diverges on its own
        counterexample (adversarial.predict): 1 row {"km": 296.69, "state": "  NSW\t", "weight": 594.25}
        trigger columns: ["state"]
        expected: 164.22  actual: 184.13  max abs err: 19.90
```

Tree models are also checked three ways in the test suite: scikit-learn vs skiln vs
[Treelite](https://treelite.readthedocs.io) (a dev-only dependency, never imported by
skiln) on fuzzed, threshold-neighbourhood and NaN rows.

## Bundle format

```
price_v1/
  model.onnx            standard ONNX graph
  manifest.json         schema 1.0: I/O schema, opsets, target, SHA-256 + size per file
  parity_report.json    verification evidence (optional)
```

Bundles are written atomically. `load` rejects a bundle whose files have been
tampered with or truncated, are symlinks, or whose manifest uses an unknown schema
version. Inputs are checked against the manifest's input schema before inference:
mismatched column lengths, strings in numeric columns, nulls in non-nullable columns
and out-of-range integers raise `skiln.InputValidationError` instead of being coerced. The
manifest JSON Schema is `skiln.runtime.MANIFEST_JSON_SCHEMA_V1`.

## Supported scikit-learn steps

| Kind | Steps |
| --- | --- |
| Containers | `Pipeline` (incl. `"passthrough"`/`None`), `ColumnTransformer` (every column selector, `drop`, `passthrough`, `remainder`, `transformer_weights`), `FeatureUnion`, `TransformedTargetRegressor` |
| Imputation | `SimpleImputer` (numeric and string, all strategies, `add_indicator`), `MissingIndicator` |
| Scaling | `StandardScaler`, `MinMaxScaler` (incl. `clip`), `RobustScaler`, `MaxAbsScaler`, `Normalizer`, `Binarizer`, `PowerTransformer` |
| Encoding | `OneHotEncoder`, `OrdinalEncoder` (unknown and infrequent categories, `drop`, missing categories), `KBinsDiscretizer` |
| Features | `PolynomialFeatures`, `SplineTransformer` (all extrapolations), `FunctionTransformer` with a NumPy function (`np.log1p`, `np.sin`, `np.clip`, ...) |
| Linear | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `LogisticRegression`, `SGDClassifier` |
| Trees | `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `HistGradientBoosting*` (numeric splits), all as one `ai.onnx.ml:5` `TreeEnsemble` with float64 thresholds |

Anything else, including a `FunctionTransformer` wrapping a lambda, is reported by
`check` with the step path and a fix hint instead of being exported.

## Known limitations

- **Last-bit differences in transcendental functions.** ONNX Runtime's `sin`, `cos`,
  `log`, ... can differ from NumPy's in the last bit. A tree model fitted on such a
  function of a few discrete values (say `np.cos(2 * np.pi * weekday / 7)`) can split
  between two values one ulp apart. Parity verification catches this and `export` fails
  with `SKL007`; round the feature before the model.
- **float32-only kernels.** ONNX Runtime has no float64 `Erf`, `Asin`, `Acos` or `Atan`.
  These run in float32 between two casts and `check` warns (`SKL006`).
- **String nulls.** `None`, `NaN` and `pd.NA` in a string column all become one missing
  value. scikit-learn treats `None` and `NaN` as different categories.
- **`handle_unknown="error"`.** scikit-learn raises on unknown categories; the graph
  encodes them as all zeros (`OneHotEncoder`) or `NaN` (`OrdinalEncoder`) and `check`
  warns.

## Targets

| Target | Meaning |
| --- | --- |
| `onnx-strict` | The entire pipeline runs inside one ONNX graph. |
| `onnx-boundary` | Also allows string parsing at the graph's input boundary (`StringSplit`, `RegexFullMatch`, guarded casts). |
| `split-auto` | Splits the pipeline into ONNX and pre-processing stages where needed. |

## Install and develop

```console
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

Extras: `polars`, `xgb`, `lgbm`, `skrub`, `all`. Design decisions are recorded in
[`docs/adr/`](docs/adr/). The emitter choice (raw `onnx.helper`) is in
[ADR 0001](docs/adr/0001-onnx-emitter.md).

## License

MIT
