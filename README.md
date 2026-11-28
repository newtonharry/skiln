# skiln

Compile fitted **scikit-learn** + **polars** pipelines (plus XGBoost, LightGBM and
skrub) to verified, standard **ONNX Runtime** artifacts.

skiln emits only standard operators, pinned to `ai.onnx:21` + `ai.onnx.ml:5`. It does
not use custom ops or contrib domains. Trees keep native float64 thresholds. Every
export is checked for parity against the source pipeline, and anything that cannot be
compiled faithfully is reported with the pipeline step it came from and a fix hint.
The resulting bundle is served with nothing but `onnxruntime` and `numpy`.

> **Status: pre-alpha (Milestone 0).** The bundle format, manifest schema, contract
> types, `skiln.load` and `skiln inspect` work today. `export` and `check` raise
> `NotImplementedError` until Milestone 1.

## API preview

```python
import skiln

# Training side (Milestone 1)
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
