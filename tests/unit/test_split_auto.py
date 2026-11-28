"""``target="split-auto"``: the earliest pure-ONNX cut, the handoff contract, the verified
``prefix.pkl`` and end-to-end parity of prefix -> ONNX suffix."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.svm import SVR

import skiln
from skiln import BundleIntegrityError, DiagnosticCode, Severity
from skiln.runtime import MANIFEST_JSON_SCHEMA_V1
from tests.parity import assert_close

RNG = np.random.default_rng(11)
N = 120
PDF = pd.DataFrame({"a": RNG.normal(size=N), "b": RNG.normal(size=N)})
Y = PDF["a"] * 2 - PDF["b"] + RNG.normal(scale=0.1, size=N)
YC = (PDF["a"] > 0).astype(int) + (PDF["b"] > 0.5).astype(int)


class Stateless(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> Stateless:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True


class PandasFeatures(Stateless):
    """Raw pandas feature code (skiln cannot read it)."""

    def transform(self, X: Any) -> Any:
        X = X.copy()
        X["ab"] = X["a"] * X["b"]
        X["la"] = np.log1p(X["a"].abs())
        return X[["a", "b", "ab", "la"]]


class PandasClip(Stateless):
    def transform(self, X: Any) -> Any:
        return X.clip(-2.0, 2.0)


class ToArray(Stateless):
    def transform(self, X: Any) -> Any:
        return np.column_stack([np.asarray(X["a"]), np.tanh(np.asarray(X["b"]))])


class ToSparse(Stateless):
    def transform(self, X: Any) -> Any:
        dense = np.column_stack([np.asarray(X["a"]), (np.asarray(X["b"]) > 0) * 1.0])
        dense[np.abs(dense) < 0.5] = 0.0
        return sp.csr_matrix(dense)


class PolarsUDF(Stateless):
    def transform(self, df: Any) -> Any:
        return df.with_columns(
            h=pl.col("s").map_elements(lambda v: float(len(v)), return_dtype=pl.Float64)
        ).select("x", "h")


def _split(model: skiln.PortableModel) -> dict[str, Any]:
    return model.manifest.metadata["split"]


def test_earliest_cut_keeps_the_longest_onnx_suffix() -> None:
    pipe = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler()), ("m", Ridge())]).fit(
        PDF, Y
    )
    model = skiln.export(pipe, PDF, target="split-auto")
    split = _split(model)
    assert split["cut"] == 1
    assert [s["name"] for s in split["prefix_steps"]] == ["feat"]
    assert [s["name"] for s in split["suffix_steps"]] == ["sc", "m"]
    assert "receives pandas/NumPy data" in split["prefix_steps"][0]["reason"]
    assert split["handoff_kind"] == "pandas" and split["suffix_target"] == "onnx-strict"
    assert [c["name"] for c in split["handoff_schema"]["columns"]] == ["a", "b", "ab", "la"]
    assert [c["name"] for c in split["input_schema"]["columns"]] == ["a", "b"]
    assert model.parity_report is not None and model.parity_report["passed"]
    assert model.parity_report["fuzz_rows_checked"] > 0
    probe = pd.DataFrame({"a": [0.0, -1e6, 3.5, 1e-300], "b": [1.0, 2.0, -0.0, 0.5]})
    assert_close(model.predict(probe), pipe.predict(probe))


def test_two_python_steps_cut_after_both() -> None:
    pipe = Pipeline(
        [
            ("feat", PandasFeatures()),
            ("clip", PandasClip()),
            ("sc", StandardScaler()),
            ("m", Ridge()),
        ]
    ).fit(PDF, Y)
    model = skiln.export(pipe, PDF, target="split-auto")
    card = _split(model)["scorecard"]
    assert card == {"steps_total": 4, "steps_onnx": 2, "steps_python": 2, "onnx_fraction": 0.5}


def test_fully_portable_pipeline_has_no_prefix(tmp_path: Path) -> None:
    pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge())]).fit(PDF, Y)
    model = skiln.export(pipe, PDF, target="split-auto")
    assert model.prefix is None and model.manifest.target == "split-auto"
    assert _split(model)["cut"] == 0 and _split(model)["handoff_kind"] == "raw"
    bundle = model.save(tmp_path / "b")
    assert not (bundle / "prefix.pkl").exists()
    assert skiln.load(bundle).prefix is None


def test_no_portable_cut_fails_closed_with_the_reason() -> None:
    pipe = Pipeline([("feat", PandasFeatures()), ("m", SVR())]).fit(PDF, Y)
    report = skiln.check(pipe, PDF, target="split-auto")
    assert not report.ok
    error = report.errors[0]
    assert error.code is DiagnosticCode.SPLIT_PARTITION
    assert "no portable cut point" in error.message and "SVR is not supported" in error.message
    with pytest.raises(skiln.PortabilityError, match="no portable cut point"):
        skiln.export(SVR().fit(PDF, Y), PDF, target="split-auto")


@pytest.mark.parametrize(
    ("step", "kind"), [(ToArray(), "ndarray"), (PandasFeatures(), "pandas"), (ToSparse(), "sparse")]
)
def test_handoff_containers(step: Any, kind: str) -> None:
    final = LogisticRegression(max_iter=500)
    pipe = Pipeline([("prep", step), ("sc", MaxAbsScaler()), ("m", final)]).fit(PDF, YC)
    model = skiln.export(pipe, PDF, target="split-auto")
    assert _split(model)["handoff_kind"] == kind
    assert_close(model.predict(PDF), pipe.predict(PDF), exact=True)
    assert_close(model.predict_proba(PDF), pipe.predict_proba(PDF))


def test_polars_handoff_after_a_udf() -> None:
    df = pl.DataFrame({"x": RNG.normal(size=N), "s": RNG.choice(["ab", "cde", "", "f"], N)})
    y = RNG.integers(0, 3, N)
    pipe = Pipeline([("udf", PolarsUDF()), ("m", HistGradientBoostingClassifier(max_iter=10))]).fit(
        df, y
    )
    report = skiln.check(pipe, df, target="split-auto")
    assert report.ok and report.details["split"]["handoff_kind"] == "polars"
    infos = [d for d in report.diagnostics if d.severity is Severity.INFO]
    assert infos[0].code is DiagnosticCode.SPLIT_PARTITION
    assert any(d.code is DiagnosticCode.UDF_REJECTED for d in infos)


def test_transform_pipelines_split_too() -> None:
    pipe = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler())]).fit(PDF)
    model = skiln.export(pipe, PDF, target="split-auto")
    assert model.manifest.task == "transform"
    assert_close(model.transform(PDF), pipe.transform(PDF))


def test_transformed_target_regressor_splits_its_inner_pipeline() -> None:
    inner = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler()), ("m", Ridge())])
    ttr = TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)
    ttr.fit(PDF, np.abs(Y))
    model = skiln.export(ttr, PDF, target="split-auto")
    assert _split(model)["cut"] == 1 and _split(model)["path"] == ["regressor"]
    assert_close(model.predict(PDF), ttr.predict(PDF))


def test_scorecard_matches_the_bundle(tmp_path: Path) -> None:
    pipe = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler()), ("m", Ridge())]).fit(
        PDF, Y
    )
    model = skiln.export(pipe, PDF, target="split-auto")
    split = _split(model)
    assert split["onnx"] == {
        "nodes": model.manifest.metadata["onnx_nodes"],
        "bytes": len(model.onnx_bytes),
    }
    report = skiln.check(pipe, PDF, target="split-auto")
    assert report.details["split"]["scorecard"] == split["scorecard"]
    assert report.diagnostics[0].message.startswith("split-auto: cut before step 'sc'")


# ============================================================================ bundle integrity


@pytest.fixture(scope="module")
def split_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pipe = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler()), ("m", Ridge())]).fit(
        PDF, Y
    )
    return skiln.export(pipe, PDF, target="split-auto").save(tmp_path_factory.mktemp("s") / "b")


def _copy(src: Path, dst: Path) -> Path:
    dst.mkdir()
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    return dst


class _Boom:
    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> Any:
        return (Path.write_text, (Path(self.path), "pwned"))


def test_prefix_round_trips(split_bundle: Path) -> None:
    model = skiln.load(split_bundle)
    assert type(model.prefix).__name__ == "Pipeline" and len(model.prefix.steps) == 1
    manifest = json.loads((split_bundle / "manifest.json").read_text())
    jsonschema.Draft202012Validator(MANIFEST_JSON_SCHEMA_V1).validate(manifest)
    data = (split_bundle / "prefix.pkl").read_bytes()
    assert manifest["artifacts"]["prefix"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert_close(model.predict(PDF.iloc[:5]), skiln.load(split_bundle).predict(PDF.iloc[:5]))


def test_tampered_prefix_is_rejected_before_unpickling(split_bundle: Path, tmp_path: Path) -> None:
    bundle = _copy(split_bundle, tmp_path / "t")
    marker = tmp_path / "marker"
    payload = pickle.dumps(_Boom(str(marker)))
    (bundle / "prefix.pkl").write_bytes(payload)
    with pytest.raises(BundleIntegrityError, match=r"prefix\.pkl"):
        skiln.load(bundle)
    assert not marker.exists()  # the malicious pickle never ran


def test_missing_or_unlisted_prefix_is_rejected(split_bundle: Path, tmp_path: Path) -> None:
    bundle = _copy(split_bundle, tmp_path / "m")
    (bundle / "prefix.pkl").unlink()
    with pytest.raises(BundleIntegrityError, match="missing"):
        skiln.load(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    del manifest["artifacts"]["prefix"]
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="declares prefix steps"):
        skiln.load(bundle)


def test_strict_bundles_never_unpickle(
    split_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skiln.runtime import model as runtime_model

    calls: list[bytes] = []
    monkeypatch.setattr(runtime_model, "_unpickle", lambda data: calls.append(data))
    pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge())]).fit(PDF, Y)
    skiln.load(skiln.export(pipe, PDF).save(tmp_path / "strict"))
    assert calls == []
    skiln.load(split_bundle)
    assert len(calls) == 1


def test_split_bundle_serves_in_a_fresh_process(split_bundle: Path) -> None:
    code = textwrap.dedent(
        f"""
        import sys
        import pandas as pd
        import skiln
        model = skiln.load({str(split_bundle)!r})
        X = pd.DataFrame({{"a": [0.5, -1.0], "b": [2.0, 0.0]}})
        print(model.predict(X).round(6).tolist())
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path.cwd()
    )
    pipe_out = skiln.load(split_bundle).predict(pd.DataFrame({"a": [0.5, -1.0], "b": [2.0, 0.0]}))
    assert json.loads(result.stdout.strip()) == pipe_out.round(6).tolist()


def _pin(bundle: Path, manifest: dict[str, Any], **files: bytes) -> None:
    """Write ``files`` and re-pin their hashes in ``manifest`` (a deliberate forgery)."""
    for key, data in files.items():
        entry = manifest["artifacts"][key]
        (bundle / entry["path"]).write_bytes(data)
        entry |= {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    (bundle / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("target", ["onnx-strict", "onnx-boundary"])
def test_forged_non_split_bundle_with_a_pinned_prefix_never_unpickles(
    split_bundle: Path, tmp_path: Path, target: str
) -> None:
    bundle = _copy(split_bundle, tmp_path / "f")
    marker = tmp_path / "marker"
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["target"] = target  # metadata.split and artifacts.prefix stay
    _pin(bundle, manifest, prefix=pickle.dumps(_Boom(str(marker))))
    with pytest.raises(BundleIntegrityError, match="split-auto"):
        skiln.load(bundle)
    assert not marker.exists()  # the malicious pickle never ran


def test_portable_model_refuses_a_prefix_outside_split_auto(
    split_bundle: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "marker"
    model = skiln.load(split_bundle)
    strict = dataclasses.replace(model.manifest, target="onnx-strict")
    with pytest.raises(BundleIntegrityError, match="split-auto"):
        skiln.PortableModel(model.onnx_bytes, strict, prefix=pickle.dumps(_Boom(str(marker))))
    assert not marker.exists()


@pytest.mark.parametrize("target", ["onnx-strict", "split-auto"])
def test_portable_model_refuses_a_boundary_spec_outside_onnx_boundary(
    split_bundle: Path, target: str
) -> None:
    model = skiln.load(split_bundle)
    manifest = dataclasses.replace(model.manifest, target=target)
    spec = json.dumps({"version": "1.0", "outputs": []})
    with pytest.raises(BundleIntegrityError, match="only an onnx-boundary"):
        skiln.PortableModel(model.onnx_bytes, manifest, boundary_json=spec)


@pytest.mark.parametrize("key", ["split", "boundary"])
@pytest.mark.parametrize("value", ["not-a-dict", [1, 2], 3, None])
def test_non_object_split_or_boundary_metadata_is_an_integrity_error(
    split_bundle: Path, tmp_path: Path, key: str, value: Any
) -> None:
    bundle = _copy(split_bundle, tmp_path / "m")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["metadata"][key] = value
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match=f"metadata.{key} must be an object"):
        skiln.load(bundle)


def test_boundary_metadata_is_refused_outside_onnx_boundary(
    split_bundle: Path, tmp_path: Path
) -> None:
    bundle = _copy(split_bundle, tmp_path / "b")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["metadata"]["boundary"] = {"version": "1.0", "outputs": []}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="only onnx-boundary"):
        skiln.load(bundle)


SPLIT_SHAPES = {
    "raw": lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge())]).fit(PDF, Y),
    "ndarray": lambda: Pipeline([("p", ToArray()), ("m", Ridge())]).fit(PDF, Y),
    "sparse": lambda: Pipeline([("p", ToSparse()), ("sc", MaxAbsScaler()), ("m", Ridge())]).fit(
        PDF, Y
    ),
    "pandas": lambda: Pipeline([("p", PandasFeatures()), ("m", Ridge())]).fit(PDF, Y),
    "ttr": lambda: TransformedTargetRegressor(
        regressor=Pipeline([("p", PandasFeatures()), ("m", Ridge())]),
        func=np.log1p,
        inverse_func=np.expm1,
    ).fit(PDF, np.abs(Y)),
}


@pytest.mark.parametrize("shape", list(SPLIT_SHAPES))
def test_manifest_schema_pins_every_split_metadata_field(shape: str, tmp_path: Path) -> None:
    model = skiln.export(SPLIT_SHAPES[shape](), PDF, target="split-auto", verify="none")
    manifest = json.loads((model.save(tmp_path / "b") / "manifest.json").read_text())
    validator = jsonschema.Draft202012Validator(MANIFEST_JSON_SCHEMA_V1)
    validator.validate(manifest)
    split = manifest["metadata"]["split"]
    assert len(split) == 11
    for key in split:
        broken = json.loads(json.dumps(manifest))
        del broken["metadata"]["split"][key]
        with pytest.raises(jsonschema.ValidationError, match=repr(key)):
            validator.validate(broken)
    broken = json.loads(json.dumps(manifest))
    broken["metadata"]["split"] |= {"handoff_kind": "arrow", "extra": 1}
    assert len(list(validator.iter_errors(broken))) == 2


def test_unfitted_transformed_target_regressor_is_a_clean_skl001() -> None:
    inner = Pipeline([("feat", PandasFeatures()), ("sc", StandardScaler()), ("m", Ridge())])
    ttr = TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)
    report = skiln.check(ttr, PDF, target="split-auto")
    (error,) = report.errors
    assert error.code is DiagnosticCode.UNSUPPORTED_ESTIMATOR
    assert error.message == "TransformedTargetRegressor is not fitted"
