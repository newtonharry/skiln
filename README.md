# skiln

Compile fitted **scikit-learn** + **polars** pipelines (plus XGBoost, LightGBM and
skrub) to verified, standard **ONNX Runtime** artifacts.

skiln emits only standard operators, pinned to `ai.onnx:21` + `ai.onnx.ml:5`. It does
not use custom ops or contrib domains. Trees keep native float64 thresholds. Every
export is checked for parity against the source pipeline, and anything that cannot be
compiled faithfully is reported with the pipeline step it came from and a fix hint.
The resulting bundle is served with nothing but `onnxruntime` and `numpy`.

> **Status: pre-alpha (Milestone 3).** `skiln.check` and `skiln.export` compile the
> scikit-learn steps, Polars feature steps, XGBoost / LightGBM models and skrub
> containers listed below, and verify parity on the sample, a single row and
> adversarial probe rows; a failure is shrunk to one row and the first diverging
> pipeline step. The `skiln check`/`export`/`verify` CLI commands are not wired up yet.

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

# Serving side: imports only onnxruntime + numpy
model = skiln.load("bundles/price_v1")  # verifies the manifest and SHA-256 of every file
# skiln.load(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]) also works
model.predict(polars_df)  # also accepts a numpy array, dict of arrays, pandas
```

Feature engineering can be an ordinary transformer written in Polars. skiln reads the
plan it builds, so the feature code never imports skiln:

```python
class TripFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:  # or a pl.LazyFrame
        return df.join(ZONES, on="zone", how="left").with_columns(
            hour=pl.col("pickup").dt.hour(),
            rush=pl.when(pl.col("pickup").dt.hour().is_between(7, 9)).then(1).otherwise(0),
            fare=pl.col("fare").cast(pl.Float64, strict=False),  # " " -> null
            deck=pl.col("cabin").str.split("/").list.get(0),
        )


pipe = Pipeline([("features", TripFeatures()), ("pre", preprocess), ("model", XGBRegressor())])
skiln.export(pipe.fit(train_df, y), train_df, to="bundles/trip_v1")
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

Tree models are also checked three ways in the test suite: source (scikit-learn,
XGBoost, LightGBM) vs skiln vs [Treelite](https://treelite.readthedocs.io) (a dev-only
dependency, never imported by skiln, fed unmodified models) on fuzzed,
threshold-neighbourhood, zero and NaN rows.

For Polars inputs a missing float is null: probes use null, not NaN, and NaN in the
sample's float columns is read as null (with a warning when a Polars step is compiled),
because the serving boundary cannot tell NaN from null. Datetime columns get calendar
probes (pre-1970, leap days, `2100-03-01`, year end, the sample's min and max).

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

Datetime inputs (Polars `Datetime`/`Date`, pandas `datetime64`) are int64 epochs in the
graph (`INT64_MIN` is null). The column keeps dtype `int64` in the manifest, and
`metadata.temporal_columns` records `"datetime[us]"`, `"datetime[ns, UTC]"` or `"date"`.
At serving, datetime64 arrays, `datetime`/`date`/`Timestamp` objects (timezone-aware
values are converted to UTC) and Polars/pandas datetime columns are accepted; bare
integers are not.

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

Anything else, including a `FunctionTransformer` wrapping a lambda over NumPy data, is
reported by `check` with the step path and a fix hint instead of being exported.

## Polars steps

A step is read as a Polars transformation when it receives a Polars DataFrame (a Polars
sample, or the output of an earlier Polars step) and is either not a scikit-learn class
(any `BaseEstimator`/`TransformerMixin` with `transform`) or a `FunctionTransformer`
whose `func` is not a NumPy function. skiln calls it once on a stand-in frame and lowers
the plan Polars builds; `frontends/polars_reader.py` is the only module that touches
Polars internals. Eager (`df.with_columns(...)`) and lazy (`lf.with_columns(...)`,
`.lazy()`, `.collect()`) styles both work.

| Kind | Supported |
| --- | --- |
| Plan | `select`, `with_columns`, `drop`, `rename`, left `join` against a static table (unique keys, single or composite) |
| Expressions | columns, literals, `alias`, `cast` (strict or not; string to number is guarded), `+ - * / // % **`, comparisons (NaN sorts last and equals itself, as in Polars), Kleene `&`, `\|`, `~`, `^`, `is_null`, `is_nan`, `is_finite`, `is_infinite`, `is_between`, `is_in` (`nulls_equal` too), `fill_null` (value, expression, `zero`/`one`), `fill_nan`, `coalesce`, `clip`, `abs`, `sign`, `sqrt`, `cbrt`, `exp`, `log` (any base), `log1p`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `floor`, `ceil`, `round(0)`, `pow`, chained `when/then/otherwise` |
| Horizontal | `sum_horizontal`, `mean_horizontal`, `min_horizontal`, `max_horizontal`, `any_horizontal`, `all_horizontal` |
| Datetimes (naive or UTC) | `.dt.year/month/day/hour/minute/second/weekday/ordinal_day/epoch/timestamp/date`, differences and `.dt.total_*`, datetime literals |
| Strings | `.str.split(...).list.get(i)`, `.str.contains` (literal, or a regex without `\d \w \s \b`), `.str.starts_with`, `.str.ends_with`, `.str.strptime` / `.str.to_date` / `.str.to_datetime` (`%Y-%m-%d`, `%Y-%m-%d %H:%M:%S`, `%Y-%m-%dT%H:%M:%S`, optional trailing `Z`), `pl.concat_str` of strings |
| Normalisation | `.str.strip_chars()` with `.str.to_lowercase()` / `.str.to_uppercase()`, when the result feeds a bounded vocabulary (`OneHotEncoder`/`OrdinalEncoder` categories, `replace_strict`, `is_in`, `==`, a static join): one `RegexFullMatch` per vocabulary entry, so the normalised string is never built |
| Lookups | `replace`, `replace_strict` (string or integer keys) and joins become one `LabelEncoder` per key plus `Gather`; unmatched keys get a null row. Tables above 100,000 rows or 10 MiB raise `SKL008` |

Rejected, with the plan node, the output column and a fix hint:

- `map_elements` / `map_batches` and code that looks at data in Python (`len(df)`,
  `df["x"][0]`, `.to_numpy()`, `.iter_rows()`): `SKL004`;
- anything whose row output depends on other rows (`filter`, `sort`, `unique`, `head`,
  `group_by`, `.over()`, aggregations such as `mean`/`sum`/`std`/`median`, `shift`,
  `diff`, `cum_*`, `rank`, forward fill, non-left joins, duplicate right keys): `SKL003`;
- dynamic joins, non-UTC time zones and unknown ops: `SKL002`;
- string mutations ONNX cannot express (`str.slice`, `str.replace_all`, a normalisation
  that no bounded vocabulary consumes): `SKL005`;
- a custom step that receives pandas or NumPy data: `SKL001`, pointing to Polars.

## XGBoost, LightGBM and skrub

`XGBRegressor`/`XGBClassifier` (`reg:squarederror`, `reg:absoluteerror`,
`reg:pseudohubererror`, `reg:quantileerror`, `reg:logistic`, `reg:gamma`, `reg:tweedie`,
`count:poisson`, `binary:logistic`, `multi:softprob`, `multi:softmax`) and
`LGBMRegressor`/`LGBMClassifier` (`regression`, `regression_l1`, `huber`, `fair`,
`quantile`, `poisson`, `gamma`, `tweedie`, `binary`, `multiclass`, and `rf` boosting) are
read directly from the booster into one `TreeEnsemble`: XGBoost compares `x < t` in
float32, LightGBM `x <= t` in float64 with each feature's `missing_type`
(`zero_as_missing` included). Native categorical splits, `dart` (or `gbtree` with
`rate_drop`/`skip_drop`/`one_drop`), `gblinear`, linear trees
and other objectives are rejected.

`skrub.TableVectorizer` compiles column by column from its fitted chains
(`CleanNullStrings`, `DropUninformative`, `ToStr`, `ToFloat`, `OneHotEncoder`,
`DatetimeEncoder`), with float32 outputs as skrub produces them. `skrub.ApplyToCols`
descends into its transformers. Text encoders (`StringEncoder`, `GapEncoder`,
`MinHashEncoder`, ...) are rejected (`SKL001`) with the column they encode.

## Known limitations

- **Last-bit differences in transcendental functions.** ONNX Runtime's float64 `sin`,
  `cos`, `log`, ... differ from libm (NumPy, Polars) in the last bit for many inputs, and
  `sin(2 * pi)` is exactly 0 in ONNX Runtime. A tree split threshold sitting on such a
  value (scikit-learn's `HistGradientBoosting*` puts thresholds on training values when a
  feature has more than 255 distinct values), or a branch cut such as `atan2` at
  +-180 degrees, turns that into a large difference. Parity verification catches it
  (`SKL007`, and the bisection names the drift); round the feature before the model.
  XGBoost (float32 comparisons) and LightGBM (midpoint thresholds) are rarely affected.
- **float32-only `Erf`.** ONNX Runtime has no float64 `Erf`; it runs in float32 between
  two casts and `check` warns (`SKL006`). `Asin`, `Acos`, `Atan` and `Atan2` use a float64
  Remez polynomial kernel (max error 4.4e-16).
- **NaN is null in Polars float inputs.** The serving boundary cannot tell them apart, so
  compiled Polars steps read both as null.
- **Strings.** `None`, `NaN` and `pd.NA` in a string column all become one missing value
  (scikit-learn treats `None` and `NaN` as different categories). String-to-float casts
  with exponents beyond +-307 can be 1-2 ulp off Polars' correctly rounded parse.
  `strptime` reads non-ASCII whitespace before a date field as invalid (Polars skips it).
  `round(decimals > 0)` is rejected.
- **`handle_unknown="error"`.** scikit-learn raises on unknown categories; the graph
  encodes them as all zeros (`OneHotEncoder`) or `NaN` (`OrdinalEncoder`) and `check`
  warns.

## Targets

| Target | Meaning |
| --- | --- |
| `onnx-strict` | The entire pipeline runs inside one ONNX graph, standard ops only (the `ai.onnx` 20 string ops `StringSplit`, `RegexFullMatch` and `StringConcat` included). |
| `onnx-boundary` | Reserved for string ingress at the graph boundary (e.g. `str.slice`). Not implemented yet: it compiles the same graphs as `onnx-strict`. |
| `split-auto` | Reserved for splitting a pipeline into ONNX and pre-processing stages. Not implemented yet. |

## Install and develop

```console
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

Extras: `polars`, `xgb`, `lgbm`, `skrub`, `all`. Design decisions are recorded in
[`docs/adr/`](docs/adr/): the emitter (raw `onnx.helper`) in
[ADR 0001](docs/adr/0001-onnx-emitter.md), reading Polars plans in
[ADR 0002](docs/adr/0002-polars-plan-reader.md). `uv run spikes/remez_atan.py`
re-derives the float64 atan kernel coefficients.

## License

MIT
