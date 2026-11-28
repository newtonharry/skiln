# skiln

Compile fitted **scikit-learn** + **polars** pipelines (plus XGBoost, LightGBM and
skrub) to verified, standard **ONNX Runtime** artifacts.

skiln emits only standard operators, pinned to `ai.onnx:21` + `ai.onnx.ml:5`. It does
not use custom ops or contrib domains. Trees keep native float64 thresholds. Every
export is checked for parity against the source pipeline, and anything that cannot be
compiled faithfully is reported with the pipeline step it came from and a fix hint.
The resulting bundle is served with nothing but `onnxruntime` and `numpy`.

> **Status: pre-alpha (Milestone 1).** `skiln.check` and `skiln.export` compile the
> scikit-learn steps listed below and verify parity on the sample (plus a single-row
> run). The adversarial fuzzer and the polars frontend come in later milestones; the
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
