from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import skiln
from skiln.cli import main as cli_main
from skiln.runtime import BundleIntegrityError, InputValidationError, PortableModel
from tests.conftest import linear_reference

X = np.array([[0.0, 0.0], [1.0, 2.0], [-3.5, 0.1], [np.nan, 1.0]])


def _files(path: Path) -> set[str]:
    return {p.name for p in path.iterdir()}


def test_save_load_predict_regression(regression_model: PortableModel, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    assert regression_model.save(bundle) == bundle
    assert _files(bundle) == {"model.onnx", "manifest.json", "parity_report.json"}

    manifest = json.loads((bundle / "manifest.json").read_text())
    model_bytes = (bundle / "model.onnx").read_bytes()
    assert manifest["artifacts"]["model"] == {
        "path": "model.onnx",
        "sha256": hashlib.sha256(model_bytes).hexdigest(),
        "size_bytes": len(model_bytes),
    }
    assert model_bytes == regression_model.onnx_bytes

    loaded = skiln.load(bundle)
    assert loaded.manifest == regression_model.manifest
    assert loaded.parity_report == {"max_abs_err": 0.0}
    pred = loaded.predict(X)
    assert pred.shape == (4,)  # [N, 1] graph output squeezed to the manifest's ("N",)
    np.testing.assert_array_equal(pred, linear_reference(X))  # NaN propagates
    with pytest.raises(TypeError, match="transform"):
        loaded.transform(X)
    with pytest.raises(TypeError, match="classification"):
        loaded.predict_proba(X)


def test_ndarray_bundle_accepts_named_columns(regression_model: PortableModel) -> None:
    expected = linear_reference(X[:3])
    as_dict = {"x1": X[:3, 1], "x0": X[:3, 0], "unused": ["a", "b", "c"]}
    np.testing.assert_array_equal(regression_model.predict(as_dict), expected)
    as_polars = pl.DataFrame({"x0": X[:3, 0], "x1": X[:3, 1]})
    np.testing.assert_array_equal(regression_model.predict(as_polars), expected)
    ints = np.array([[1, 2], [3, 4]], dtype=np.int64)  # safe int -> float64 cast
    np.testing.assert_array_equal(regression_model.predict(ints), linear_reference(ints * 1.0))


def test_transform_dataframe_inputs(transform_model: PortableModel, tmp_path: Path) -> None:
    transform_model.save(tmp_path / "t")
    model = skiln.load(tmp_path / "t")
    expected = np.array([[2.0, 1.0], [-1.0, 0.0], [np.nan, 1.0]])
    frames = [
        {"a": np.array([1.0, -0.5, np.nan]), "city": np.array(["sydney", "perth", "syd"])},
        pl.DataFrame({"city": ["sydney", "perth", "syd"], "a": [1.0, -0.5, None]}),
        pd.DataFrame({"a": [1.0, -0.5, np.nan], "city": ["sydney", "perth", "syd"]}),
    ]
    for frame in frames:
        np.testing.assert_array_equal(model.transform(frame), expected)
    with pytest.raises(TypeError, match="transformer"):
        model.predict(frames[0])


def test_classifier_predict_and_proba(classifier_model: PortableModel) -> None:
    proba = classifier_model.predict_proba(X[:3])
    z = linear_reference(X[:3])
    p = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(proba, np.column_stack([1 - p, p]), rtol=1e-12)
    np.testing.assert_array_equal(classifier_model.predict(X[:3]), (p > 0.5).astype(np.int64))


@pytest.mark.parametrize(
    ("bad_input", "match"),
    [
        (np.ones((3, 3)), "2 columns"),
        (np.ones(3), "2-D array"),
        ({"x0": [1.0]}, r"missing input column\(s\): \['x1'\]"),
        ({"x0": ["a"], "x1": ["b"]}, "must be numeric"),
    ],
)
def test_input_validation_errors(
    regression_model: PortableModel, bad_input: object, match: str
) -> None:
    with pytest.raises(InputValidationError, match=match):
        regression_model.predict(bad_input)


def test_dataframe_column_validation(transform_model: PortableModel) -> None:
    with pytest.raises(InputValidationError, match=r"string.*nulls"):
        transform_model.transform(pl.DataFrame({"a": [1.0, 2.0], "city": ["syd", None]}))
    with pytest.raises(InputValidationError, match="must be strings"):
        transform_model.transform({"a": [1.0], "city": [3]})
    with pytest.raises(InputValidationError, match="must be numeric"):
        transform_model.transform({"a": ["1.0"], "city": ["syd"]})


def test_tampered_model_is_rejected(regression_model: PortableModel, tmp_path: Path) -> None:
    bundle = regression_model.save(tmp_path / "b")
    data = bytearray((bundle / "model.onnx").read_bytes())
    data[-1] ^= 0x01
    (bundle / "model.onnx").write_bytes(bytes(data))
    with pytest.raises(BundleIntegrityError, match=r"sha256 .* does not match"):
        skiln.load(bundle)


def test_truncated_missing_and_foreign_bundles_rejected(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    (bundle / "parity_report.json").write_text("{}")
    with pytest.raises(BundleIntegrityError, match=r"size .* does not match"):
        skiln.load(bundle)
    (bundle / "parity_report.json").unlink()
    with pytest.raises(BundleIntegrityError, match="'parity_report' is missing"):
        skiln.load(bundle)
    with pytest.raises(BundleIntegrityError, match=r"missing manifest\.json"):
        skiln.load(tmp_path)


def test_unsupported_schema_version_rejected(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["schema_version"] = "9.9"
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match=r"unsupported manifest schema_version '9.9'"):
        skiln.load(bundle)


def test_overwrite_replaces_bundle_without_leftovers(
    regression_model: PortableModel, transform_model: PortableModel, tmp_path: Path
) -> None:
    bundle = tmp_path / "b"
    regression_model.save(bundle)
    transform_model.save(bundle)
    assert _files(tmp_path) == {"b"}
    assert _files(bundle) == {"model.onnx", "manifest.json"}  # stale parity report gone
    assert skiln.load(bundle).manifest.task == "transform"


def _snapshot(bundle: Path) -> dict[str, bytes]:
    return {name: (bundle / name).read_bytes() for name in _files(bundle)}


def test_unserializable_parity_report_leaves_bundle_untouched(
    regression_model: PortableModel, transform_model: PortableModel, tmp_path: Path
) -> None:
    bundle = tmp_path / "b"
    regression_model.save(bundle)
    before = _snapshot(bundle)
    transform_model.parity_report = {"bad": float("nan")}  # not strict JSON
    with pytest.raises(ValueError):
        transform_model.save(bundle)
    assert _files(tmp_path) == {"b"}
    assert _snapshot(bundle) == before


def test_failed_swap_restores_previous_bundle(
    regression_model: PortableModel,
    transform_model: PortableModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The new bundle is fully written, the old one moved aside, then the final rename fails."""
    bundle = tmp_path / "b"
    regression_model.save(bundle)
    before = _snapshot(bundle)
    real_replace = os.replace

    def failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if ".tmp-" in Path(src).name:
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        transform_model.save(bundle)
    monkeypatch.undo()
    assert _files(tmp_path) == {"b"}  # no temp or backup directories left behind
    assert _snapshot(bundle) == before
    assert skiln.load(bundle).manifest.task == "regression"


def test_graph_inputs_must_match_manifest(
    transform_model: PortableModel, regression_model: PortableModel
) -> None:
    mismatched = PortableModel(regression_model.onnx_bytes, transform_model.manifest)
    with pytest.raises(BundleIntegrityError, match="graph inputs"):
        mismatched.transform({"a": [1.0], "city": ["syd"]})


def test_cli_inspect(
    regression_model: PortableModel, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    assert cli_main(["inspect", str(bundle)]) == 0
    out = capsys.readouterr().out
    assert "integrity:  OK (sha256 verified for 2 artifact(s))" in out
    assert "opsets:     ai.onnx:21, ai.onnx.ml:5" in out
    assert cli_main(["inspect", str(bundle), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["manifest"]["task"] == "regression" and summary["integrity"]["ok"]
    (bundle / "model.onnx").write_bytes(b"tampered")
    assert cli_main(["inspect", str(bundle)]) == 1
    assert "does not match" in capsys.readouterr().err
    assert cli_main(["export", "pipe.pkl", "--sample", "s.parquet", "--to", "out"]) == 2


def test_serving_load_imports_no_compiler_stack(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    code = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        import skiln.runtime
        import skiln
        model = skiln.load({str(bundle)!r}, providers=["CPUExecutionProvider"])
        print(model.predict(np.ones((2, 2))).tolist())
        banned = {{"sklearn", "polars", "pandas", "onnx", "spox", "xgboost", "lightgbm", "skrub",
                   "scipy", "treelite"}}
        print(sorted(m for m in sys.modules if m.split(".")[0] in banned))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    prediction, imported = result.stdout.strip().splitlines()
    assert json.loads(prediction) == linear_reference(np.ones((2, 2))).tolist()
    assert imported == "[]"


def test_exported_bundle_serves_without_compiler_stack(tmp_path: Path) -> None:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"km": rng.normal(size=200), "state": rng.choice(["NSW", "VIC", "QLD"], 200)})
    y = np.where(df["state"] == "NSW", "dear", "cheap")
    pipe = make_pipeline(
        ColumnTransformer(
            [("oh", OneHotEncoder(handle_unknown="ignore"), ["state"])], remainder="passthrough"
        ),
        HistGradientBoostingClassifier(max_iter=10),
    ).fit(df, y)
    bundle = tmp_path / "b"
    skiln.export(pipe, df, to=bundle)
    expected = pipe.predict(df.iloc[:3]).tolist()
    code = textwrap.dedent(
        f"""
        import sys
        import numpy as np
        import skiln
        model = skiln.load({str(bundle)!r})
        X = {{"km": np.array({df["km"].iloc[:3].tolist()!r}), "state": np.array({df["state"].iloc[:3].tolist()!r}, dtype=object)}}
        print(model.predict(X).tolist())
        banned = {{"sklearn", "polars", "pandas", "onnx", "spox", "xgboost", "lightgbm", "skrub", "scipy", "treelite"}}
        print(sorted(m for m in sys.modules if m.split(".")[0] in banned))
        """  # noqa: E501
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    prediction, imported = result.stdout.strip().splitlines()
    assert json.loads(prediction.replace("'", '"')) == expected
    assert imported == "[]"
