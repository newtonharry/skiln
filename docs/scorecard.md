# skiln OOD scorecard

Every Ring-1 out-of-distribution pipeline from `tests/ood/` (the same `CASES` the test
suite runs), exported with `verify="adversarial"` and measured against the source
pipeline. Regenerate with:

```console
uv run python benchmarks/ood_scorecard.py --output docs/scorecard.md
```

## Summary

- **25/25** pipelines pass: fail-closed walls, preprocessing and prediction parity (atol = rtol = 1e-5), and skiln's adversarial verification.
- Worst prediction error across all pipelines: max abs 2.9e-06.
- Median speedup of the warm ONNX Runtime bundle over the source pipeline: **19.5x** at `N = 1`, **5.8x** at `N = 256`.
- Fresh `python -I` serving processes for `onnx-strict` and `onnx-boundary` bundles import none of: lightgbm, onnx, pandas, polars, pyarrow, scipy, sklearn, skrub, spox, treelite, xgboost.

## Environment

| | |
| --- | --- |
| Generated | 2026-11-28T07:56:52Z at commit `5be948d` |
| Python | 3.12.3 on Linux 6.8.0-149-generic (x86_64) |
| CPU | Intel(R) Core(TM) i9-14900HX (32 logical cores) |
| Packages | skiln 0.0.1, onnxruntime 1.32.0, onnx 1.23.2, numpy 2.5.5, scikit-learn 1.9.1, polars 1.44.2, pandas 3.1.1, xgboost 3.4.1, lightgbm 4.7.0, skrub 0.12.0 |
| Timing | median of 50 calls after 5 warm-up call(s); default threading for every library |

## Parity

Errors are max abs / max rel against the source pipeline on the case's probe rows (unseen categories, nulls, out-of-range values, malformed strings). *Exact* counts the preprocessing columns whose values are all integral (one-hot, codes, flags) and must match bit for bit. Classifier labels must match exactly (*top-1*). *Adversarial* is skiln's own verification: rows checked (sample, `N = 1`, odd batches, fuzzed) / fuzzed rows.

| Pool | Pipeline | Target (fail-closed tiers) | Prep err | Prep exact | Predict err | Proba err | Top-1 | Adversarial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `titanic` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 12/16 | 0.0e+00 / 0.0e+00 | 2.2e-16 / 2.1e-15 | exact | pass (384 / 68) |
| 1 | `bike_sharing` | `onnx-strict` | 2.8e-16 / 4.3e-14 | 4/15 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (524 / 105) |
| 1 | `california_housing` | `onnx-strict` | 8.9e-15 / 2.6e-13 | 0/9 | 7.1e-15 / 3.7e-16 | n/a | n/a | pass (414 / 99) |
| 2 | `nyc_taxi_xgboost` | `onnx-strict` | 1.5e-11 / 8.2e-13 | 5/8 | 2.0e-06 / 2.9e-07 | n/a | n/a | pass (116 / 59) |
| 2 | `nyc_taxi_lightgbm` | `onnx-strict` | 1.5e-11 / 8.2e-13 | 5/8 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (116 / 59) |
| 2 | `ames_ridge` | `onnx-strict` | 6.2e-15 / 4.9e-13 | 5/11 | 1.5e-11 / 2.7e-15 | n/a | n/a | pass (106 / 50) |
| 2 | `ames_xgboost` | `onnx-strict` | 6.2e-15 / 4.9e-13 | 5/11 | 2.9e-06 / 2.0e-07 | n/a | n/a | pass (106 / 50) |
| 2 | `telco_churn` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 12/16 | 0.0e+00 / 0.0e+00 | 9.5e-08 / 7.8e-07 | exact | pass (113 / 56) |
| 2 | `spaceship_titanic` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 30/30 | 0.0e+00 / 0.0e+00 | 1.1e-16 / 2.7e-16 | exact | pass (107 / 49) |
| 3 | `delivery_join_classifier` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 6/10 | 0.0e+00 / 0.0e+00 | 1.3e-16 / 1.2e-14 | exact | pass (116 / 59) |
| 3 | `delivery_join_regressor` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 6/10 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (116 / 59) |
| 3 | `skrub_table_vectorizer` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 15/16 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (114 / 59) |
| 3 | `shop_logreg` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 3/9 | 0.0e+00 / 0.0e+00 | 1.1e-16 / 3.1e-16 | exact | pass (106 / 51) |
| 3 | `pandas_xgb_multiclass` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 4/6 | 0.0e+00 / 0.0e+00 | 6.6e-08 / 7.9e-07 | exact | pass (158 / 104) |
| 3 | `visits_lgbm_poisson` | `onnx-strict` | 8.9e-16 / 2.2e-16 | 5/7 | 8.9e-16 / 2.0e-16 | n/a | n/a | pass (102 / 46) |
| 3 | `numpy_xgb_gamma` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 0/5 | 4.4e-07 / 2.5e-07 | n/a | n/a | pass (158 / 105) |
| 3 | `credit_lgbm_binary` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 8/10 | 0.0e+00 / 0.0e+00 | 1.1e-16 / 2.3e-15 | exact | pass (114 / 59) |
| 3 | `polars_lambda` | `onnx-strict` | 0.0e+00 / 0.0e+00 | 1/2 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (99 / 48) |
| 4 | `udf_gbdt` | `split-auto` (onnx-strict: SKL004, onnx-boundary: SKL004) | 0.0e+00 / 0.0e+00 | 2/3 | 0.0e+00 / 0.0e+00 | 8.7e-19 / 1.3e-16 | exact | pass (347 / 36) |
| 4 | `batch_aggregate` | `split-auto` (onnx-strict: SKL003, onnx-boundary: SKL003) | 0.0e+00 / 0.0e+00 | 0/3 | 4.7e-10 / 1.9e-16 | n/a | n/a | pass (233 / 22) |
| 4 | `raw_pandas` | `split-auto` (onnx-strict: SKL001, onnx-boundary: SKL001) | 0.0e+00 / 0.0e+00 | 0/3 | 0.0e+00 / 0.0e+00 | 1.1e-16 / 4.3e-15 | exact | pass (308 / 47) |
| 4 | `skrub_GapEncoder` | `split-auto` (onnx-strict: SKL001, onnx-boundary: SKL001) | n/a | n/a | 0.0e+00 / 0.0e+00 | 0.0e+00 / 0.0e+00 | exact | pass (347 / 36) |
| 4 | `skrub_MinHashEncoder` | `split-auto` (onnx-strict: SKL001, onnx-boundary: SKL001) | n/a | n/a | 0.0e+00 / 0.0e+00 | 1.7e-18 / 1.6e-16 | exact | pass (347 / 36) |
| 4 | `ingress_boundary` | `onnx-boundary` (onnx-strict: SKL005) | 0.0e+00 / 0.0e+00 | 109/110 | 0.0e+00 / 0.0e+00 | n/a | n/a | pass (438 / 107) |
| 4 | `null_vs_empty` | `onnx-boundary` (onnx-strict: SKL005) | 0.0e+00 / 0.0e+00 | 7/7 | 0.0e+00 / 0.0e+00 | 0.0e+00 / 0.0e+00 | exact | pass (285 / 34) |

## Artifacts and latency

Warm median milliseconds per call: the source pipeline vs `skiln.load`-style `PortableModel` (`predict_proba` for classifiers, `predict` otherwise), on rows drawn from the case's sample. Speedup is source / ONNX Runtime. A split-auto bundle's time includes its Python prefix. *Isolation* serves the saved bundle in a fresh `python -I` process.

| Pool | Pipeline | model.onnx | Bundle | Nodes | N=1 source | N=1 ORT | N=1 speedup | N=256 source | N=256 ORT | N=256 speedup | Isolation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `titanic` | 4,581 | 9,542 | 38 | 2.48 | 0.127 | 19.5x | 2.56 | 0.412 | 6.2x | 0 forbidden imports |
| 1 | `bike_sharing` | 87,969 | 91,436 | 61 | 5.63 | 0.241 | 23.4x | 5.79 | 0.332 | 17.4x | 0 forbidden imports |
| 1 | `california_housing` | 535,104 | 538,745 | 86 | 4.23 | 0.133 | 31.8x | 4.88 | 0.249 | 19.6x | 0 forbidden imports |
| 2 | `nyc_taxi_xgboost` | 54,438 | 58,532 | 266 | 15.07 | 0.217 | 69.5x | 17.91 | 0.327 | 54.9x | 0 forbidden imports |
| 2 | `nyc_taxi_lightgbm` | 39,179 | 43,086 | 263 | 1.08 | 0.124 | 8.7x | 1.53 | 0.272 | 5.6x | 0 forbidden imports |
| 2 | `ames_ridge` | 7,310 | 11,133 | 80 | 1.62 | 0.070 | 23.2x | 2.03 | 0.301 | 6.8x | 0 forbidden imports |
| 2 | `ames_xgboost` | 25,975 | 29,916 | 82 | 13.02 | 0.090 | 145.0x | 18.99 | 0.393 | 48.3x | 0 forbidden imports |
| 2 | `telco_churn` | 91,475 | 96,571 | 841 | 13.02 | 0.554 | 23.5x | 18.01 | 2.32 | 7.8x | 0 forbidden imports |
| 2 | `spaceship_titanic` | 38,240 | 43,374 | 208 | 2.76 | 0.174 | 15.9x | 3.30 | 0.737 | 4.5x | 0 forbidden imports |
| 3 | `delivery_join_classifier` | 31,298 | 36,288 | 147 | 1.80 | 0.092 | 19.7x | 2.12 | 0.364 | 5.8x | 0 forbidden imports |
| 3 | `delivery_join_regressor` | 30,972 | 34,526 | 143 | 1.68 | 0.090 | 18.7x | 2.24 | 0.366 | 6.1x | 0 forbidden imports |
| 3 | `skrub_table_vectorizer` | 63,453 | 67,193 | 198 | 13.39 | 0.183 | 73.0x | 14.36 | 0.744 | 19.3x | 0 forbidden imports |
| 3 | `shop_logreg` | 35,895 | 40,837 | 395 | 1.81 | 0.181 | 10.0x | 2.17 | 0.840 | 2.6x | 0 forbidden imports |
| 3 | `pandas_xgb_multiclass` | 10,700 | 15,497 | 18 | 3.43 | 0.126 | 27.2x | 24.00 | 0.513 | 46.8x | 0 forbidden imports |
| 3 | `visits_lgbm_poisson` | 107,036 | 110,614 | 763 | 1.37 | 0.358 | 3.8x | 1.81 | 1.59 | 1.1x | 0 forbidden imports |
| 3 | `numpy_xgb_gamma` | 49,476 | 52,887 | 8 | 12.51 | 0.044 | 286.7x | 18.00 | 0.093 | 193.2x | 0 forbidden imports |
| 3 | `credit_lgbm_binary` | 27,560 | 32,599 | 75 | 1.82 | 0.062 | 29.4x | 2.22 | 0.215 | 10.4x | 0 forbidden imports |
| 3 | `polars_lambda` | 11,243 | 14,666 | 15 | 0.618 | 0.030 | 20.9x | 0.693 | 0.239 | 2.9x | 0 forbidden imports |
| 4 | `udf_gbdt` | 21,622 | 28,616 | 8 | 1.74 | 0.418 | 4.2x | 2.09 | 0.744 | 2.8x | n/a (Python prefix) |
| 4 | `batch_aggregate` | 932 | 6,378 | 9 | 0.538 | 0.203 | 2.7x | 0.598 | 0.261 | 2.3x | n/a (Python prefix) |
| 4 | `raw_pandas` | 9,990 | 17,047 | 13 | 2.41 | 0.747 | 3.2x | 2.37 | 0.914 | 2.6x | n/a (Python prefix) |
| 4 | `skrub_GapEncoder` | 22,833 | 172,831 | 12 | 42.48 | 40.76 | 1.0x | 51.57 | 83.94 | 0.6x | n/a (Python prefix) |
| 4 | `skrub_MinHashEncoder` | 18,416 | 60,807 | 14 | 9.95 | 8.17 | 1.2x | 10.47 | 11.87 | 0.9x | n/a (Python prefix) |
| 4 | `ingress_boundary` | 26,915 | 35,430 | 105 | 2.11 | 0.402 | 5.2x | 2.46 | 6.42 | 0.4x | 0 forbidden imports |
| 4 | `null_vs_empty` | 9,944 | 16,028 | 54 | 1.53 | 0.129 | 11.8x | 1.33 | 0.510 | 2.6x | 0 forbidden imports |

## Pipelines

Pool 1, scikit-learn gallery (`tests/ood/pool_sklearn_gallery.py`):

- `titanic`: Titanic mixed-type -> LogisticRegression
- `bike_sharing`: Bike Sharing cyclical -> HistGradientBoostingRegressor
- `california_housing`: California Housing TransformedTargetRegressor(RF)

Pool 2, Kaggle-style Polars features (`tests/ood/pool_kaggle_polars.py`):

- `nyc_taxi_xgboost`: NYC Taxi (XGBRegressor)
- `nyc_taxi_lightgbm`: NYC Taxi (LGBMRegressor)
- `ames_ridge`: Ames Housing (Ridge)
- `ames_xgboost`: Ames Housing (XGBRegressor)
- `telco_churn`: Telco Customer Churn (XGBClassifier)
- `spaceship_titanic`: Spaceship Titanic (LGBMClassifier)

Pool 3, modern tabular (Polars, skrub, GBDT) (`tests/ood/pool_modern_tabular.py`):

- `delivery_join_classifier`: join + when/then + dt.hour + replace -> LGBM classifier
- `delivery_join_regressor`: join + when/then + dt.hour + replace -> LGBM regressor
- `skrub_table_vectorizer`: skrub TableVectorizer -> HistGradientBoostingRegressor
- `shop_logreg`: Polars (strip/lower fused into OneHotEncoder, strptime) -> LogisticRegression multiclass
- `pandas_xgb_multiclass`: pandas -> ColumnTransformer -> XGBClassifier multi:softprob
- `visits_lgbm_poisson`: Polars (ISO strptime with Z, clip, log1p, replace_strict) -> LGBMRegressor poisson
- `numpy_xgb_gamma`: numpy -> StandardScaler -> XGBRegressor reg:gamma
- `credit_lgbm_binary`: Polars (horizontal ops, fill_null(expr), strip/upper fused into OHE) -> LGBMClassifier
- `polars_lambda`: FunctionTransformer(polars lambda) -> LGBMRegressor

Pool 4, hard walls and escape hatches (`tests/ood/pool_hard_walls.py`):

- `udf_gbdt`: Polars map_elements UDF -> OrdinalEncoder -> LGBMClassifier
- `batch_aggregate`: Polars x - x.mean(), x / x.sum().over(g) -> StandardScaler -> Ridge
- `raw_pandas`: raw pandas transformer -> StandardScaler -> HistGradientBoostingClassifier
- `skrub_GapEncoder`: skrub TableVectorizer(GapEncoder) -> HistGradientBoostingClassifier
- `skrub_MinHashEncoder`: skrub TableVectorizer(MinHashEncoder) -> HistGradientBoostingClassifier
- `ingress_boundary`: str.strip/lower/replace_all/slice, %m/%d/%Y + %d-%b-%Y, Australia/Sydney -> HGB
- `null_vs_empty`: is_null / == '' / len_chars / fill_null through the boundary
