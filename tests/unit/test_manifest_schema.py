from __future__ import annotations

import copy
import json
from typing import Any

import jsonschema
import pytest

from skiln.ir.types import ColumnSchema, DType, InputSchema, OutputSchema
from skiln.runtime.manifest import (
    MANIFEST_JSON_SCHEMA_V1,
    ArtifactEntry,
    BundleManifest,
    ManifestError,
)

SHA = "ab" * 32


def _manifest(**overrides: Any) -> BundleManifest:
    fields: dict[str, Any] = {
        "input_schema": InputSchema(
            columns=(
                ColumnSchema("km", DType.FLOAT64),
                ColumnSchema("state", DType.STRING, nullable=False),
                ColumnSchema("n_items", DType.INT64),
            ),
            kind="dataframe",
        ),
        "output_schema": OutputSchema(("price_p50",), DType.FLOAT64, ("N",)),
        "task": "regression",
        "target": "onnx-boundary",
        "artifacts": {"model": ArtifactEntry("model.onnx", SHA, 1234)},
        "metadata": {"trained_on": "2026-11-28", "features": ["km", "state"], "rows": 10},
    }
    fields.update(overrides)
    return BundleManifest(**fields)


def _validate(data: Any) -> None:
    jsonschema.Draft202012Validator(MANIFEST_JSON_SCHEMA_V1).validate(data)


def test_schema_is_a_valid_draft_2020_12_schema() -> None:
    jsonschema.Draft202012Validator.check_schema(MANIFEST_JSON_SCHEMA_V1)


@pytest.mark.parametrize(
    "manifest",
    [
        _manifest(),
        _manifest(
            task="classification",
            classes=("cheap", "dear"),
            output_schema=OutputSchema(("label",), DType.STRING, ("N",)),
        ),
        _manifest(task="classification", classes=(0, 1, 2), precision="float32"),
        _manifest(
            task="transform",
            output_schema=OutputSchema(("a", "b"), DType.FLOAT32, ("N", 2)),
            target="split-auto",
        ),
    ],
)
def test_json_round_trip_and_schema_valid(manifest: BundleManifest) -> None:
    text = manifest.to_json()
    _validate(json.loads(text))
    restored = BundleManifest.from_json(text)
    assert restored == manifest
    assert restored.to_json() == text


def test_to_json_is_canonical() -> None:
    text = _manifest().to_json()
    data = json.loads(text)
    assert list(data) == sorted(data)
    assert text == json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert data["opsets"] == {"ai.onnx": 21, "ai.onnx.ml": 5}
    assert data["schema_version"] == "1.0"


def _mutations() -> list[tuple[str, Any]]:
    def drop(*path: str) -> Any:
        def f(d: dict[str, Any]) -> None:
            for key in path[:-1]:
                d = d[key]
            del d[path[-1]]

        return f

    def put(value: Any, *path: str | int) -> Any:
        def f(d: Any) -> None:
            for key in path[:-1]:
                d = d[key]
            d[path[-1]] = value

        return f

    return [
        ("bad schema_version", put("2.0", "schema_version")),
        ("numeric schema_version", put(1.0, "schema_version")),
        ("missing input_schema", drop("input_schema")),
        ("missing artifacts", drop("artifacts")),
        ("missing model artifact", put({}, "artifacts")),
        ("missing sha256", drop("artifacts", "model", "sha256")),
        ("uppercase sha256", put("AB" * 32, "artifacts", "model", "sha256")),
        ("short sha256", put("ab" * 31, "artifacts", "model", "sha256")),
        ("non-hex sha256", put("zz" * 32, "artifacts", "model", "sha256")),
        ("negative size", put(-1, "artifacts", "model", "size_bytes")),
        ("path traversal", put("../model.onnx", "artifacts", "model", "path")),
        ("hidden file", put(".model.onnx", "artifacts", "model", "path")),
        ("unknown top-level field", put(1, "extra")),
        ("unknown column field", put(1, "input_schema", "columns", 0, "extra")),
        ("bad target", put("tflite", "target")),
        ("bad precision", put("float16", "precision")),
        ("bad dtype", put("complex128", "input_schema", "columns", 0, "dtype")),
        ("nullable not bool", put("yes", "input_schema", "columns", 0, "nullable")),
        ("empty columns", put([], "input_schema", "columns")),
        ("bad shape dim", put([1.5], "output_schema", "shape")),
        ("opset without ai.onnx", put({"ai.onnx.ml": 5}, "opsets")),
        ("classes on regression", put([0, 1], "classes")),
        ("classification without classes", put("classification", "task")),
    ]


@pytest.mark.parametrize(("label", "mutate"), _mutations(), ids=[m[0] for m in _mutations()])
def test_invalid_manifests_rejected_by_schema_and_parser(label: str, mutate: Any) -> None:
    data = copy.deepcopy(_manifest().to_dict())
    mutate(data)
    with pytest.raises(jsonschema.ValidationError):
        _validate(data)
    with pytest.raises(ManifestError):
        BundleManifest.from_dict(data)


def test_unsupported_version_error_names_both_versions() -> None:
    data = _manifest().to_dict()
    data["schema_version"] = "2.0"
    data["new_v2_field"] = True
    with pytest.raises(ManifestError, match=r"'2.0'.*reads '1.0'"):
        BundleManifest.from_dict(data)


def test_from_json_rejects_non_json() -> None:
    with pytest.raises(ManifestError, match="not valid JSON"):
        BundleManifest.from_json("{not json")


def test_constructor_enforces_classification_contract() -> None:
    with pytest.raises(ManifestError, match="classes"):
        _manifest(task="classification")
    with pytest.raises(ManifestError, match="classes must be None"):
        _manifest(classes=(0, 1))
    with pytest.raises(ManifestError, match="plain file name"):
        ArtifactEntry("dir/model.onnx", SHA, 1)
