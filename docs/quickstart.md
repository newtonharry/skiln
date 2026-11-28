# Quickstart

This walkthrough compiles six pipelines, from a plain scikit-learn model to one with a
Python UDF in it, and then serves the result with nothing but `onnxruntime` and `numpy`.
Every snippet runs as written, top to bottom, in one Python session (the CLI section
runs in a shell in the same directory).

```console
pip install "skiln[all]"   # or pick extras: skiln[polars], [xgb], [lgbm], [skrub]
```

## 1. A scikit-learn pipeline (`onnx-strict`)

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import skiln

rng = np.random.default_rng(0)
n = 2000
customers = pd.DataFrame(
    {
        "tenure": rng.integers(0, 72, n).astype(float),
        "monthly": rng.uniform(20, 120, n).round(2),
        "plan": rng.choice(["basic", "plus", "pro"], n).astype(object),
        "region": rng.choice(["N", "S", "E", "W"], n).astype(object),
    }
)
customers.loc[rng.random(n) < 0.05, "monthly"] = np.nan
churned = (rng.random(n) < 1 / (1 + np.exp(0.05 * customers["tenure"] - 1))).astype(int)

churn = Pipeline(
    [
        (
            "pre",
            ColumnTransformer(
                [
                    (
                        "num",
                        make_pipeline(SimpleImputer(), StandardScaler()),
                        ["tenure", "monthly"],
                    ),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan", "region"]),
                ]
            ),
        ),
        ("model", HistGradientBoostingClassifier(max_iter=100)),
    ]
).fit(customers, churned)

report = skiln.check(churn, customers)  # nothing is written
print(report.format())  # "... target=onnx-strict precision=float64: OK (0 errors, 0 warnings)"

model = skiln.export(churn, customers, to="bundles/churn")
print(model.parity_report["passed"], model.parity_report["fuzz_rows_checked"])
```

`export` compiles the pipeline to one ONNX graph, then checks it against `churn` on the
sample, on a single row, on odd-sized batches and on deterministic adversarial rows (NaN,
infinities, unseen categories, values far outside the sample, every tree threshold and its
float neighbours). Only a model that passes is returned or written. `target`,
`precision="float64"`, `verify="adversarial"` and `atol = rtol = 1e-5` are the defaults.

## 2. Polars feature engineering + gradient boosting (`onnx-strict`)

Feature code stays ordinary Polars inside an ordinary scikit-learn transformer; it never
imports skiln. skiln runs `transform` once on a stand-in frame and compiles the plan
Polars builds.

```python
from datetime import datetime, timedelta

import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import XGBRegressor

ZONES = pl.DataFrame({"zone": ["CBD", "NORTH", "PORT"], "density": [9.5, 4.2, 1.2]})


class TripFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        hour = pl.col("pickup").dt.hour()
        return df.join(ZONES, on="zone", how="left").select(
            hour=hour,
            rush=pl.when(hour.is_between(7, 9)).then(1).otherwise(0),
            km=pl.col("km"),
            km_per_density=pl.col("km") / (pl.col("density").fill_null(0.0) + 1),
            fare=pl.col("fare").cast(pl.Float64, strict=False),  # "n/a" -> null
        )


start = datetime(2025, 1, 1)
trips = pl.DataFrame(
    {
        "zone": rng.choice(["CBD", "NORTH", "PORT", "AIRPORT"], n).tolist(),
        "pickup": [start + timedelta(minutes=int(m)) for m in rng.integers(0, 90 * 1440, n)],
        "km": rng.gamma(2.0, 4.0, n),
        "fare": [f"{v:.2f}" if v > 5 else "n/a" for v in rng.gamma(3.0, 6.0, n)],
    }
)
minutes = 10 + 3 * trips["km"].to_numpy() + rng.normal(0, 2, n)

eta = Pipeline([("features", TripFeatures()), ("model", XGBRegressor(n_estimators=200))])
eta.fit(trips, minutes)
eta_model = skiln.export(eta, trips, to="bundles/eta")
```

The supported Polars surface (joins against static tables, `when/then`, datetimes,
string matching, horizontal ops, `replace`, ...) is listed in the
[reference](reference.md#polars-steps). Anything whose output for one row depends on other
rows (`filter`, `.over()`, `mean()`, ...) is rejected with `SKL003` and the step and
column that caused it.

## 3. Messy strings and dates (`onnx-boundary`)

ONNX has no op for `str.slice`, `str.replace_all`, arbitrary `strptime` formats or
time-zone rules. `onnx-strict` rejects them with `SKL005`; `onnx-boundary` lifts each
chain on a raw column into a declarative `boundary.json` that runs before the graph
(standard library + NumPy, no Polars), and compiles everything else to ONNX.

```python
from sklearn.preprocessing import OrdinalEncoder


class Ingress(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            postcode_area=pl.col("postcode").str.strip_chars().str.slice(0, 2),
            booked_month=pl.col("booked")
            .str.strptime(pl.Date, "%d/%m/%Y", strict=False)
            .dt.month(),
            local_hour=pl.col("pickup").dt.convert_time_zone("Australia/Sydney").dt.hour(),
            km=pl.col("km"),
        )


days = [datetime(2024, 1, 1) + timedelta(days=int(d)) for d in rng.integers(0, 700, n)]
jobs = pl.DataFrame(
    {
        "postcode": [f" {rng.integers(2000, 2999)} " for _ in range(n)],
        "booked": [d.strftime("%d/%m/%Y") for d in days],
        "pickup": pl.Series(days).dt.replace_time_zone("UTC"),
        "km": rng.gamma(2.0, 30.0, n),
    }
)
price = 50 + 1.8 * jobs["km"].to_numpy() + rng.normal(0, 5, n)
quote = Pipeline(
    [
        ("ingress", Ingress()),
        (
            "pre",
            ColumnTransformer(
                [
                    (
                        "area",
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ["postcode_area"],
                    )
                ],
                remainder="passthrough",
            ),
        ),
        ("model", XGBRegressor(n_estimators=200)),
    ]
).fit(jobs, price)

print(skiln.check(quote, jobs, verify="none").errors[0].code)  # SKL005
quote_model = skiln.export(quote, jobs, target="onnx-boundary", to="bundles/quote")
for step in quote_model.boundary.outputs:
    print(step.source, [op["op"] for op in step.ops])
# postcode ['strip_chars', 'slice']
# booked ['strptime']                    (.dt.month() of the parsed date runs in the graph)
# pickup ['convert_time_zone', 'field']
```

Adversarial verification adds boundary probes: Unicode and emoji strings, padded and
re-cased values, every `strptime` format with invalid dates (31 April, 29 February in a
non-leap year), and wall times next to each zone's DST transitions. `None` and `""` stay
distinct across the boundary.

## 4. Hard walls (`split-auto`)

Some steps cannot be one ONNX graph at all: a Python UDF (`map_elements`, `SKL004`),
raw pandas code (`SKL001`), a batch statistic (`SKL003`), a text encoder such as skrub's
`GapEncoder` (`SKL001`). `split-auto` keeps the shortest Python prefix and compiles the
longest suffix that is pure ONNX.

```python
class Vowels(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            vowels=pl.col("name").map_elements(
                lambda s: float(sum(c in "aeiou" for c in s.lower())), return_dtype=pl.Float64
            ),
            amount=pl.col("amount"),
        )


people = pl.DataFrame(
    {
        "name": rng.choice(["alice", "BOB", "Eve", "oscar"], n).tolist(),
        "amount": rng.gamma(2.0, 50.0, n),
    }
)
spend = people["amount"].to_numpy() * 2 + rng.normal(size=n)
udf = Pipeline([("udf", Vowels()), ("scale", StandardScaler()), ("model", XGBRegressor())])
udf.fit(people, spend)

strict = skiln.check(udf, people, verify="none")
# SKL004 rewrite it with Polars expressions ...; or target='split-auto' ...
print(strict.errors[0].code, strict.errors[0].fix_hint)
udf_model = skiln.export(udf, people, target="split-auto", to="bundles/udf")
split = udf_model.manifest.metadata["split"]
print(split["cut"], split["scorecard"])  # 1 {'steps_total': 3, 'steps_onnx': 2, ...}
```

The prefix is pickled into `prefix.pkl` with its SHA-256 pinned in the manifest and
checked before unpickling. Serving a split-auto bundle needs whatever the prefix imports
(here Polars); parity is verified on the composed `prefix -> ONNX` model.

## 5. Serving with only `onnxruntime` + `numpy`

`onnx-strict` and `onnx-boundary` bundles need nothing but ONNX Runtime and NumPy.
`skiln` itself has no other import-time dependency on the serving path:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir onnxruntime numpy && pip install --no-cache-dir --no-deps skiln
COPY bundles/ /srv/bundles/
```

```python
import numpy as np
import skiln

churn_bundle = skiln.load("bundles/churn")  # checks the manifest and every file's SHA-256
row = {
    "tenure": np.array([12.0]),
    "monthly": np.array([np.nan]),
    "plan": np.array(["pro"], dtype=object),
    "region": np.array(["unseen"], dtype=object),
}
print(churn_bundle.predict(row), churn_bundle.predict_proba(row))

quote_bundle = skiln.load("bundles/quote")
print(
    quote_bundle.predict(
        {
            "postcode": np.array([" 2010 ", None], dtype=object),
            "booked": np.array(["29/02/2024", "31/04/2024"], dtype=object),
            "pickup": np.array(["2024-04-06T15:30", "2024-10-05T16:00"], dtype="datetime64[us]"),
            "km": np.array([12.5, 400.0]),
        }
    )
)
```

`predict` also accepts pandas or Polars frames when those happen to be installed. Inputs
are validated against the manifest's input schema before inference (strings in numeric
columns, nulls in non-nullable columns and out-of-range integers raise
`skiln.InputValidationError`). To prove the isolation on your own machine:

```console
uv run python benchmarks/serving_isolation.py                          # fresh python -I
uv run python benchmarks/serving_isolation.py --python /opt/serve/bin/python   # a minimal venv
```

## 6. Command line and external runners

The CLI wraps the same API. `MODEL` is a pickled fitted pipeline (custom transformer
classes must be importable where the CLI runs); `SAMPLE` is `.parquet`/`.csv` (pandas, or
Polars with `--frame polars`), `.npy`, `.npz` or `.pkl`.

```python
import joblib

joblib.dump(churn, "churn.joblib")
customers.to_parquet("customers.parquet")
```

```console
$ skiln check churn.joblib --sample customers.parquet
$ skiln export churn.joblib --sample customers.parquet -o bundles/churn_cli
$ skiln verify bundles/churn_cli --model churn.joblib --sample customers.parquet
$ skiln inspect bundles/churn_cli --json
```

Exit status is 0 when portable / verified, 1 when not, 2 for bad input. `skiln verify`
checks hashes and the manifest, runs the ONNX checker, opens a session and, with `--model`
and `--sample`, re-runs adversarial parity against the source pipeline.

`--runner EXE` checks another runtime (a Rust `ort` service, a JVM loader, ...) against
`skiln.load`. skiln writes the sample's input-schema columns to `INPUT.npz` (key `c<i>`
for column `i`), runs `EXE --bundle BUNDLE --input INPUT.npz --output OUTPUT.npz`, and
compares every graph output the runner writes. A minimal runner for an `onnx-strict`
DataFrame bundle (a boundary bundle's runner must also compute `boundary.json`):

```python
from pathlib import Path

Path("ort_runner.py").write_text("""#!/usr/bin/env python3
import argparse, json
import numpy as np
import onnxruntime as ort

p = argparse.ArgumentParser()
for flag in ("--bundle", "--input", "--output"):
    p.add_argument(flag, required=True)
a = p.parse_args()
columns = json.load(open(f"{a.bundle}/manifest.json"))["input_schema"]["columns"]
session = ort.InferenceSession(f"{a.bundle}/model.onnx")
with np.load(a.input) as data:
    feeds = {c["name"]: data[f"c{i}"] for i, c in enumerate(columns)}
feeds = {k: v.astype(object) if v.dtype.kind == "U" else v for k, v in feeds.items()}
names = [o.name for o in session.get_outputs()]
np.savez(a.output, **dict(zip(names, session.run(names, feeds))))
""")
Path("ort_runner.py").chmod(0o755)
```

```console
$ skiln verify bundles/churn_cli --runner ./ort_runner.py --sample customers.parquet
```

## Where next

- [README](../README.md): guarantees, tiers, supported steps at a glance.
- [Reference](reference.md): verification, bundle format, every supported step and Polars
  operation, the CLI and runner protocol, known limitations.
- [Architecture](architecture.md): how the compiler is put together.
- [Scorecard](scorecard.md): measured parity, size and latency for every OOD pipeline.
- [ADRs](adr/): the emitter, the Polars plan reader, the two escape hatches.
