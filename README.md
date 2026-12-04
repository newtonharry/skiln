# skiln

Compile fitted **scikit-learn** pipelines, including **Polars** feature code,
**XGBoost**, **LightGBM** and **skrub**, into verified, standard **ONNX Runtime**
bundles that serve with nothing but `onnxruntime` and `numpy`.

You keep writing ordinary scikit-learn and Polars. skiln reads the fitted pipeline,
compiles it, and proves the compiled model agrees with the original before handing it
back. If it cannot compile a step exactly, it refuses and tells you which step and why.

> **Status: pre-alpha (0.0.1).** The API and bundle format may still change before 1.0.
> MIT licensed.

## Guarantees

- **No model-code lock-in.** Your feature code never imports skiln. Polars steps are
  ordinary transformers; skiln reads the plan Polars builds.
- **Standard ONNX only.** Every graph is pinned to `ai.onnx:21` + `ai.onnx.ml:5` with no
  custom ops or contrib domains, and passes `onnx.checker` with `full_check=True`. Trees
  are one `TreeEnsemble` with float64 thresholds.
- **Verified, or not exported.** `export` checks the compiled model against the source
  pipeline on the sample, one row, odd batch sizes and deterministic adversarial rows
  (NaN, infinities, unseen categories, out-of-range values, every tree threshold and its
  float neighbours, malformed strings and dates). A mismatch raises with a one-row
  counterexample, the columns that trigger it and the first pipeline step that diverges.
- **Fail closed.** Anything skiln cannot express exactly is a diagnostic with a code
  (`SKL001`-`SKL010`), the pipeline step and column it came from, and a fix hint. It never
  approximates silently.
- **Zero-ML-dependency serving.** `skiln.load` imports `onnxruntime`, `numpy` and the
  standard library, nothing else. CI serves bundles from a virtual environment with only
  those installed. Bundles are hash-pinned (SHA-256 per file) and written atomically.

## Install

```console
pip install skiln            # scikit-learn pipelines
pip install "skiln[all]"     # + polars, xgboost, lightgbm, skrub
```

Extras: `polars`, `xgb`, `lgbm`, `skrub`, `all`. A serving host needs only
`pip install onnxruntime numpy && pip install --no-deps skiln`.

## Quickstart

```python
import skiln

report = skiln.check(pipe, X_sample)  # portable? errors carry step + fix hint
print(report.format())

model = skiln.export(pipe, X_sample, to="bundles/price_v1")  # compiled + verified

# on the serving host: onnxruntime + numpy only
model = skiln.load("bundles/price_v1")  # verifies every file's SHA-256
model.predict(X_new)  # numpy, dict of arrays, pandas or Polars
```

```console
$ skiln check   pipe.joblib --sample train.parquet
$ skiln export  pipe.joblib --sample train.parquet -o bundles/price_v1
$ skiln verify  bundles/price_v1 --model pipe.joblib --sample train.parquet
$ skiln inspect bundles/price_v1
```

[`docs/quickstart.md`](docs/quickstart.md) walks through six complete examples: plain
scikit-learn, Polars features + XGBoost, messy strings and dates, a Python UDF,
serving in a minimal container, and checking an external runtime with `--runner`.

## Target tiers

| Target | What runs where | Serving needs | Use it when |
| --- | --- | --- | --- |
| `onnx-strict` (default) | the whole pipeline in one ONNX graph | `onnxruntime`, `numpy` | it compiles: always try this first |
| `onnx-boundary` | string / date / time-zone ingress chains in a declarative `boundary.json` (stdlib + NumPy), everything else in the graph | `onnxruntime`, `numpy` | `check` reports `SKL005` (`str.slice`, `str.replace_all`, `%d/%m/%Y` dates, non-UTC zones) |
| `split-auto` | the shortest Python prefix (pickled, hash-pinned), then the longest pure-ONNX suffix | `onnxruntime`, `numpy` + whatever the prefix imports | a step no graph can hold: a Python UDF, raw pandas code, a batch statistic, a text encoder |

## Benchmarks

All 25 Ring-1 out-of-distribution pipelines (scikit-learn gallery, Kaggle-style Polars
features, skrub / GBDT stacks, hard walls) pass parity on held-out and adversarial rows.
Warm medians per call on an Intel i9-14900HX (32 threads), Python 3.12, ONNX Runtime
1.32, every library at its default threading; source is the fitted pipeline's own
`predict` / `predict_proba`:

| Target | Pipelines | Max prediction error | Median ORT latency, `N = 1` | Speedup vs source, `N = 1` | Speedup, `N = 256` | Median bundle |
| --- | ---: | --- | ---: | --- | --- | ---: |
| `onnx-strict` | 18 | 2.9e-6 abs (XGBoost float32 output), probabilities 9.5e-8 | 0.12 ms | **23x** median (3.4x-309x) | **6.1x** median (0.7x-210x) | 42 kB |
| `onnx-boundary` | 2 | 0 | 0.17 ms | 12.8x median (8.8x-16.7x) | 1.9x median (0.5x-3.2x) | 26 kB |
| `split-auto` | 5 | 4.7e-10 | 0.75 ms | 2.4x median (1.1x-4.8x) | 1.7x median (0.6x-2.8x) | 29 kB |

The tiers are not free: the `onnx-boundary` string codec is plain Python, so the ingress
pipeline is 0.5x the source at `N = 256` (8.8x at `N = 1`), and a `split-auto` bundle is
only as fast as its Python prefix (0.6x with a `GapEncoder` prefix in batch). Batch
timings also move between runs: `telco_churn` is 0.7x the source at `N = 256` in this run
and was 7.8x in the previous one. The full per-pipeline table (parity, exact columns,
node counts, sizes, serving isolation) is in [`docs/scorecard.md`](docs/scorecard.md).
Reproduce it with:

```console
uv run python benchmarks/ood_scorecard.py --output docs/scorecard.md
```

## What compiles

| Library | Supported |
| --- | --- |
| scikit-learn containers | `Pipeline`, `ColumnTransformer`, `FeatureUnion`, `TransformedTargetRegressor` |
| scikit-learn preprocessing | `SimpleImputer`, `MissingIndicator`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `Normalizer`, `Binarizer`, `PowerTransformer`, `OneHotEncoder`, `OrdinalEncoder` (unknown and infrequent categories), `TargetEncoder` (continuous and binary targets), `KBinsDiscretizer`, `PolynomialFeatures`, `SplineTransformer`, `FunctionTransformer` with a NumPy function |
| scikit-learn models | linear and logistic regression (`Ridge`, `Lasso`, `ElasticNet`, `SGD*`), `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `HistGradientBoosting*` |
| XGBoost | `XGBRegressor` / `XGBClassifier`: squared, absolute, pseudo-Huber, quantile, logistic, gamma, Tweedie, Poisson, binary and multiclass objectives; native categorical splits (`enable_categorical=True`) on string columns or integer codes |
| LightGBM | `LGBMRegressor` / `LGBMClassifier`: regression, L1, Huber, fair, quantile, Poisson, gamma, Tweedie, binary, multiclass, `rf` boosting |
| skrub | `TableVectorizer` (`CleanNullStrings`, `ToFloat`, `OneHotEncoder`, `DatetimeEncoder` chains), `ApplyToCols` |
| Polars | `select`, `with_columns`, `drop`, `rename`, left joins against static tables; arithmetic, comparisons, Kleene logic, `when/then/otherwise`, null and NaN handling, math functions, horizontal ops, naive / UTC datetime fields, `str.contains` / `starts_with` / `ends_with` / `split`, ISO `strptime`, `replace` / `replace_strict`; with `onnx-boundary`, `str.slice` / `replace` / `strip_chars` / case mapping / `len_chars`, chrono `strptime` formats, time-zone conversion |

### Rejected, on purpose

| Code | What | Why | Way out |
| --- | --- | --- | --- |
| `SKL001` | unsupported estimator, raw pandas / NumPy feature code, skrub text encoders (`GapEncoder`, `MinHashEncoder`, `StringEncoder`) | no exact ONNX lowering | `split-auto`, or rewrite pandas code in Polars |
| `SKL002` | dynamic joins, unknown Polars ops | cannot be read as a static plan | rewrite |
| `SKL003` | row outputs that depend on other rows: `filter`, `sort`, `group_by`, `.over()`, `mean()`, `shift`, `cum_*` | a serving request is not the training batch | `split-auto` keeps it batch-wise in Python |
| `SKL004` | `map_elements`, `map_batches`, code that reads data in Python | opaque Python callables | `split-auto` |
| `SKL005` | string mutations and date / zone parsing ONNX cannot express | no standard op | `onnx-boundary` |
| `SKL007` | the compiled model disagrees with the source | parity verification | the diagnostic names the row, columns and step |

LightGBM and `HistGradientBoosting*` categorical splits, `dart`, `gblinear` and linear
trees are rejected too. The full list, with every Polars expression and its rules, is in
[`docs/reference.md`](docs/reference.md).

## Known limitations

- Transcendental functions (`sin`, `log`, ...) can differ from NumPy in the last bit in
  ONNX Runtime. A tree split sitting exactly on such a value fails verification
  (`SKL007`); round the feature before the model.
- ONNX Runtime has no float64 `Erf`; it runs in float32 and `check` warns (`SKL006`).
- In Polars float inputs, NaN and null are both read as null.
- XGBoost reads absent entries of a sparse matrix (zeros) as missing, so XGBoost after
  sparse preprocessing is rejected at compile time (`SKL001`), even with
  `verify="none"`. Set `sparse_threshold=0` on the `ColumnTransformer` (or
  `sparse_output=False` on the encoder) and refit.
- `None`, `NaN` and `pd.NA` in a string column are one missing value.

Details and the rest are in [`docs/reference.md`](docs/reference.md#known-limitations).

## Documentation

- [Quickstart](docs/quickstart.md): six end-to-end examples.
- [Reference](docs/reference.md): verification, bundle format, supported steps, CLI,
  external runners.
- [Architecture](docs/architecture.md): the compiler pipeline, stage by stage.
- [Scorecard](docs/scorecard.md): measured parity, size and latency per OOD pipeline.
- [ADRs](docs/adr/): [emitter](docs/adr/0001-onnx-emitter.md),
  [Polars plan reader](docs/adr/0002-polars-plan-reader.md),
  [boundary and split](docs/adr/0003-boundary-and-split.md).

## Develop

```console
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy src
uv run pytest                     # Ring 1: offline, deterministic
uv run pytest -m ood_extended     # Ring 2: OpenML datasets + deep ensembles (network)
uv run python benchmarks/ood_scorecard.py --output docs/scorecard.md
```

## License

MIT
