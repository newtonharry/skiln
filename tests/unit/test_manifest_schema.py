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

    cases: list[tuple[str, Any]] = [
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
        ("bool classes", put("classification", "task"), put([True, False], "classes")),
        ("mixed classes", put("classification", "task"), put([0, "a"], "classes")),
        ("duplicate classes", put("classification", "task"), put(["a", "a"], "classes")),
        ("mixed ndarray dtypes", put("ndarray", "input_schema", "kind")),
        ("empty output name", put(["y", ""], "output_schema", "names")),
    ]
    return [(label, list(mutations)) for label, *mutations in cases]


@pytest.mark.parametrize(("label", "mutate"), _mutations(), ids=[m[0] for m in _mutations()])
def test_invalid_manifests_rejected_by_schema_and_parser(label: str, mutate: list[Any]) -> None:
    data = copy.deepcopy(_manifest().to_dict())
    for mutation in mutate:
        mutation(data)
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


def test_ndarray_schema_with_one_dtype_is_valid() -> None:
    manifest = _manifest(
        input_schema=InputSchema(
            (ColumnSchema("a", DType.FLOAT32), ColumnSchema("b", DType.FLOAT32)), "ndarray"
        )
    )
    _validate(manifest.to_dict())
    assert BundleManifest.from_json(manifest.to_json()) == manifest


@pytest.mark.parametrize(
    ("classes", "match"),
    [
        ((True, False), "not bool"),
        ((0, "a"), "all int or all str"),
        ((1, 1), "unique"),
        (("a", "b", "a"), "unique"),
        ((), "non-empty"),
    ],
)
def test_constructor_validates_classes(classes: tuple[Any, ...], match: str) -> None:
    with pytest.raises(ManifestError, match=match):
        _manifest(task="classification", classes=classes)


@pytest.mark.parametrize("field", ["sha256", "path"])
def test_trailing_newline_is_not_a_valid_hash_or_path(field: str) -> None:
    data = _manifest().to_dict()
    data["artifacts"]["model"][field] += "\n"
    with pytest.raises(ManifestError):
        BundleManifest.from_dict(data)
    with pytest.raises(ManifestError):
        ArtifactEntry(**data["artifacts"]["model"])


def test_to_json_refuses_non_finite_metadata() -> None:
    with pytest.raises(ValueError, match="JSON compliant"):
        _manifest(metadata={"r2": float("nan")}).to_json()


def test_output_names_must_be_non_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        OutputSchema(("y", ""), DType.FLOAT64, ("N",))


@pytest.mark.parametrize(
    "temporal",
    [
        "date",
        "datetime[us]",
        "datetime[ns, UTC]",
        "datetime[ms, Europe/London]",
        "datetime[us,UTC]",
        "datetime[us, ]",
        "datetime[s]",
        "Date",
        "datetime[us, UTC]]",
    ],
)
def test_parse_temporal_accepts_exactly_what_the_schema_accepts(temporal: str) -> None:
    from skiln.ir.types import parse_temporal

    schema = MANIFEST_JSON_SCHEMA_V1["properties"]["metadata"]["properties"]["temporal_columns"]
    by_schema = jsonschema.Draft202012Validator(schema).is_valid({"c": temporal})
    try:
        parse_temporal(temporal)
        by_parser = True
    except ValueError:
        by_parser = False
    assert by_parser == by_schema


def test_parse_temporal_rejects_a_trailing_newline() -> None:
    """ECMA-262 ``$`` (the JSON Schema dialect) ends the string; Python's ``re`` ``$``
    also matches before a final newline, so jsonschema alone would let it through."""
    from skiln.ir.types import parse_temporal

    with pytest.raises(ValueError):
        parse_temporal("datetime[us]\n")
