"""Bundle manifest: the versioned, hash-pinned description of a saved skiln bundle.

Serving-runtime module: standard library and ``skiln.ir.types`` only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from skiln._version import __version__
from skiln.ir.types import (
    PRECISIONS,
    TARGET_TIERS,
    TEMPORAL_PATTERN,
    ColumnSchema,
    Dim,
    DType,
    InputSchema,
    OutputSchema,
    Precision,
    TargetTier,
)

__all__ = [
    "BOUNDARY_KEY",
    "CATEGORIES_KEY",
    "DEFAULT_OPSETS",
    "MANIFEST_JSON_SCHEMA_V1",
    "SCHEMA_VERSION",
    "SPLIT_KEY",
    "ArtifactEntry",
    "BundleManifest",
    "ManifestError",
    "Precision",
    "TargetTier",
    "Task",
]

SCHEMA_VERSION = "1.0"
TEMPORAL_KEY = "temporal_columns"
"""``metadata`` key mapping datetime input columns to ``ColumnSchema.temporal``."""
CATEGORIES_KEY = "categorical_columns"
"""``metadata`` key mapping string input columns to ``ColumnSchema.categories``."""
BOUNDARY_KEY = "boundary"
"""``metadata`` key of an onnx-boundary bundle's boundary summary (``boundary.json``)."""
SPLIT_KEY = "split"
"""``metadata`` key of a split-auto bundle's handoff contract (``prefix.pkl``)."""
DEFAULT_OPSETS: dict[str, int] = {"ai.onnx": 21, "ai.onnx.ml": 5}
Task = Literal["regression", "classification", "transform"]
TASKS: tuple[Task, ...] = ("regression", "classification", "transform")

# Python's ``$`` also matches before a trailing newline, so the Python regexes anchor with
# ``\A``/``\Z``; the JSON Schema keeps ECMA-262 ``^``/``$``, where ``$`` means end of input.
_SHA256_BODY = "[0-9a-f]{64}"
_ARTIFACT_PATH_BODY = "[A-Za-z0-9_-][A-Za-z0-9._-]*"
_SHA256 = re.compile(rf"\A{_SHA256_BODY}\Z")
_ARTIFACT_PATH = re.compile(rf"\A{_ARTIFACT_PATH_BODY}\Z")
_DTYPES = tuple(d.value for d in DType)


class ManifestError(ValueError):
    """A manifest dict/JSON does not match schema version 1.0."""


@dataclass(frozen=True)
class ArtifactEntry:
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not _ARTIFACT_PATH.match(self.path):
            raise ManifestError(f"artifact path must be a plain file name, got {self.path!r}")
        if not _SHA256.match(self.sha256):
            raise ManifestError(f"artifact sha256 must be 64 lowercase hex chars: {self.sha256!r}")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ManifestError(f"artifact size_bytes must be an int, got {self.size_bytes!r}")
        if self.size_bytes < 0:
            raise ManifestError(f"artifact size_bytes must be >= 0, got {self.size_bytes}")


@dataclass(frozen=True)
class BundleManifest:
    input_schema: InputSchema
    output_schema: OutputSchema
    task: Task
    target: TargetTier = "onnx-strict"
    precision: Precision = "float64"
    opsets: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_OPSETS))
    artifacts: dict[str, ArtifactEntry] = field(default_factory=dict)
    """Filled in by ``PortableModel.save``; a saved manifest always has ``"model"``."""
    classes: tuple[int | str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    skiln_version: str = __version__
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _check_version(self.schema_version)
        if not self.skiln_version:
            raise ManifestError("skiln_version must be non-empty")
        _one_of("target", self.target, TARGET_TIERS)
        _one_of("precision", self.precision, PRECISIONS)
        _one_of("task", self.task, TASKS)
        if "ai.onnx" not in self.opsets:
            raise ManifestError("opsets must include 'ai.onnx'")
        for domain, version in self.opsets.items():
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise ManifestError(f"opset version for {domain!r} must be an int >= 1")
        if self.task == "classification":
            _check_classes(self.classes)
        elif self.classes is not None:
            raise ManifestError(f"classes must be None for task {self.task!r}")

    # ------------------------------------------------------------------ serialization

    def to_dict(self) -> dict[str, Any]:
        metadata = {
            k: v for k, v in self.metadata.items() if k not in (TEMPORAL_KEY, CATEGORIES_KEY)
        }
        columns = self.input_schema.columns
        temporal = {c.name: c.temporal for c in columns if c.temporal}
        if temporal:  # schema 1.0 columns have no temporal field; metadata carries it
            metadata[TEMPORAL_KEY] = temporal
        categories = {c.name: list(c.categories) for c in columns if c.categories is not None}
        if categories:  # likewise for a column's fitted categories
            metadata[CATEGORIES_KEY] = categories
        return {
            "schema_version": self.schema_version,
            "skiln_version": self.skiln_version,
            "target": self.target,
            "precision": self.precision,
            "task": self.task,
            "opsets": dict(self.opsets),
            "input_schema": {
                "kind": self.input_schema.kind,
                "columns": [
                    {"name": c.name, "dtype": c.dtype.value, "nullable": c.nullable}
                    for c in self.input_schema.columns
                ],
            },
            "output_schema": {
                "names": list(self.output_schema.names),
                "dtype": self.output_schema.dtype.value,
                "shape": list(self.output_schema.shape),
            },
            "artifacts": {
                key: {"path": a.path, "sha256": a.sha256, "size_bytes": a.size_bytes}
                for key, a in self.artifacts.items()
            },
            "classes": None if self.classes is None else list(self.classes),
            "metadata": metadata,
        }

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, 2-space indent, UTF-8, trailing newline."""
        text = json.dumps(
            self.to_dict(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        )
        return text + "\n"

    @classmethod
    def from_json(cls, text: str) -> BundleManifest:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Any) -> BundleManifest:
        """Strictly parse a manifest dict; mirrors ``MANIFEST_JSON_SCHEMA_V1``."""
        try:
            return cls._parse(data)
        except ManifestError:
            raise
        except (TypeError, ValueError) as exc:
            raise ManifestError(str(exc)) from exc

    @classmethod
    def _parse(cls, data: Any) -> BundleManifest:
        if isinstance(data, dict):  # version first: a future schema fails on version, not fields
            _check_version(data.get("schema_version"))
        d = _obj("manifest", data, _TOP_REQUIRED)
        inp = _obj("input_schema", d["input_schema"], ("kind", "columns"))
        columns = []
        for i, raw in enumerate(_list("input_schema.columns", inp["columns"])):
            col = _obj(f"input_schema.columns[{i}]", raw, ("name", "dtype", "nullable"))
            columns.append(
                ColumnSchema(
                    name=_str(f"input_schema.columns[{i}].name", col["name"]),
                    dtype=_dtype(f"input_schema.columns[{i}].dtype", col["dtype"]),
                    nullable=_bool(f"input_schema.columns[{i}].nullable", col["nullable"]),
                )
            )
        metadata = dict(_obj("metadata", d["metadata"], strict=False))
        temporal = _obj(f"metadata.{TEMPORAL_KEY}", metadata.get(TEMPORAL_KEY, {}), strict=False)
        unknown = sorted(set(temporal) - {c.name for c in columns})
        if unknown:
            raise ManifestError(f"metadata.{TEMPORAL_KEY} names unknown input columns {unknown}")
        categories = _obj(
            f"metadata.{CATEGORIES_KEY}", metadata.get(CATEGORIES_KEY, {}), strict=False
        )
        unknown = sorted(set(categories) - {c.name for c in columns})
        if unknown:
            raise ManifestError(f"metadata.{CATEGORIES_KEY} names unknown input columns {unknown}")
        columns = [
            ColumnSchema(
                c.name,
                c.dtype,
                c.nullable,
                _str(f"metadata.{TEMPORAL_KEY}.{c.name}", temporal[c.name])
                if c.name in temporal
                else None,
                tuple(
                    _str(f"metadata.{CATEGORIES_KEY}.{c.name}[]", v)
                    for v in _list(f"metadata.{CATEGORIES_KEY}.{c.name}", categories[c.name])
                )
                if c.name in categories
                else None,
            )
            for c in columns
        ]
        out = _obj("output_schema", d["output_schema"], ("names", "dtype", "shape"))
        artifacts = {}
        for key, raw in _obj("artifacts", d["artifacts"], ("model",), strict=False).items():
            art = _obj(f"artifacts.{key}", raw, ("path", "sha256", "size_bytes"))
            artifacts[key] = ArtifactEntry(
                path=_str(f"artifacts.{key}.path", art["path"]),
                sha256=_str(f"artifacts.{key}.sha256", art["sha256"]),
                size_bytes=art["size_bytes"],
            )
        classes = d["classes"]
        if classes is not None:
            classes = tuple(_list("classes", classes))
        return cls(
            schema_version=d["schema_version"],
            skiln_version=_str("skiln_version", d["skiln_version"]),
            target=d["target"],
            precision=d["precision"],
            task=d["task"],
            opsets=dict(_obj("opsets", d["opsets"], strict=False)),
            input_schema=InputSchema(
                columns=tuple(columns),
                kind=_str("input_schema.kind", inp["kind"]),  # type: ignore[arg-type]
            ),
            output_schema=OutputSchema(
                names=tuple(
                    _str("output_schema.names[]", n)
                    for n in _list("output_schema.names", out["names"])
                ),
                dtype=_dtype("output_schema.dtype", out["dtype"]),
                shape=_shape("output_schema.shape", out["shape"]),
            ),
            artifacts=artifacts,
            classes=classes,
            metadata=metadata,
        )


_TOP_REQUIRED = (
    "schema_version",
    "skiln_version",
    "target",
    "precision",
    "task",
    "opsets",
    "input_schema",
    "output_schema",
    "artifacts",
    "classes",
    "metadata",
)


def _check_version(version: object) -> None:
    if version != SCHEMA_VERSION:
        raise ManifestError(
            f"unsupported manifest schema_version {version!r}; this skiln reads "
            f"{SCHEMA_VERSION!r}. Re-export the bundle or upgrade skiln."
        )


def _check_classes(classes: object) -> None:
    if not isinstance(classes, tuple) or not classes:
        raise ManifestError("classification manifests need a non-empty tuple of classes")
    if any(isinstance(c, bool) or not isinstance(c, int | str) for c in classes):
        raise ManifestError(f"classes entries must be int or str (not bool), got {classes!r}")
    if len({type(c) for c in classes}) > 1:
        raise ManifestError(f"classes must be all int or all str, got {classes!r}")
    if len(set(classes)) != len(classes):
        raise ManifestError(f"classes must be unique, got {classes!r}")


def _one_of(name: str, value: object, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ManifestError(f"{name} must be one of {list(allowed)}, got {value!r}")


def _obj(
    where: str, value: Any, fields: tuple[str, ...] = (), *, strict: bool = True
) -> dict[str, Any]:
    """Require an object with ``fields``; with ``strict`` no other keys are allowed."""
    if not isinstance(value, dict):
        raise ManifestError(f"{where} must be an object, got {type(value).__name__}")
    missing = [k for k in fields if k not in value]
    if missing:
        raise ManifestError(f"{where} is missing required field(s): {missing}")
    extra = sorted(set(value) - set(fields))
    if strict and extra:
        raise ManifestError(f"{where} has unknown field(s): {extra}")
    return value


def _list(where: str, value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ManifestError(f"{where} must be an array, got {type(value).__name__}")
    return value


def _str(where: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{where} must be a string, got {value!r}")
    return value


def _bool(where: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ManifestError(f"{where} must be a boolean, got {value!r}")
    return value


def _dtype(where: str, value: Any) -> DType:
    if value not in _DTYPES:
        raise ManifestError(f"{where} must be one of {list(_DTYPES)}, got {value!r}")
    return DType(value)


def _shape(where: str, value: Any) -> tuple[Dim, ...]:
    dims: list[Dim] = []
    for dim in _list(where, value):
        if isinstance(dim, bool) or not (dim is None or isinstance(dim, int | str)):
            raise ManifestError(f"{where} dims must be int, str or null, got {dim!r}")
        dims.append(dim)
    return tuple(dims)


# --------------------------------------------------------------------------- JSON Schema

_DIM = {
    "oneOf": [
        {"type": "integer", "minimum": 0},
        {"type": "string", "minLength": 1},
        {"type": "null"},
    ]
}
_ARTIFACT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["path", "sha256", "size_bytes"],
    "properties": {
        "path": {"type": "string", "pattern": f"^{_ARTIFACT_PATH_BODY}$"},
        "sha256": {"type": "string", "pattern": f"^{_SHA256_BODY}$"},
        "size_bytes": {"type": "integer", "minimum": 0},
    },
}


def _closed(required: dict[str, Any], **optional: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(required),
        "properties": {**required, **optional},
    }


_NAME = {"type": "string", "minLength": 1}
_COUNT = {"type": "integer", "minimum": 0}
_SPLIT_SCHEMA = _closed(
    {
        "kind": {"enum": ["dataframe", "ndarray"]},
        "columns": {
            "type": "array",
            "items": _closed(
                {"name": _NAME, "dtype": {"enum": list(_DTYPES)}, "nullable": {"type": "boolean"}},
                temporal={"type": "string", "pattern": TEMPORAL_PATTERN},
            ),
        },
    }
)
_SPLIT = _closed(
    {
        "cut": _COUNT,
        "path": {"type": "array", "items": _NAME},
        "suffix_target": {"const": "onnx-strict"},
        "input_schema": {"oneOf": [_SPLIT_SCHEMA, {"type": "null"}]},
        "handoff_kind": {"enum": ["raw", "ndarray", "sparse", "pandas", "polars"]},
        "handoff_schema": _SPLIT_SCHEMA,
        "output_schema": _closed(
            {
                "names": {"type": "array", "minItems": 1, "items": _NAME},
                "dtype": {"enum": list(_DTYPES)},
                "shape": {"type": "array", "items": _DIM},
            }
        ),
        "prefix_steps": {
            "type": "array",
            "items": _closed(
                {"name": {"type": "string"}, "type": _NAME, "reason": {"type": "string"}}
            ),
        },
        "suffix_steps": {
            "type": "array",
            "items": _closed({"name": {"type": "string"}, "type": _NAME}),
        },
        "onnx": _closed({"nodes": _COUNT, "bytes": _COUNT}),
        "scorecard": _closed(
            {
                "steps_total": {"type": "integer", "minimum": 1},
                "steps_onnx": _COUNT,
                "steps_python": _COUNT,
                "onnx_fraction": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
    }
)
"""``metadata.split`` (split-auto): the handoff contract ``skiln.backend.partitioner``
writes."""

MANIFEST_JSON_SCHEMA_V1: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/skiln/skiln/schemas/manifest-1.0.json",
    "title": "skiln bundle manifest",
    "type": "object",
    "additionalProperties": False,
    "required": list(_TOP_REQUIRED),
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "skiln_version": {"type": "string", "minLength": 1},
        "target": {"enum": list(TARGET_TIERS)},
        "precision": {"enum": list(PRECISIONS)},
        "task": {"enum": list(TASKS)},
        "opsets": {
            "type": "object",
            "required": ["ai.onnx"],
            "additionalProperties": {"type": "integer", "minimum": 1},
        },
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "columns"],
            "properties": {
                "kind": {"enum": ["dataframe", "ndarray"]},
                "columns": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "dtype", "nullable"],
                        "properties": {
                            "name": {"type": "string", "minLength": 1},
                            "dtype": {"enum": list(_DTYPES)},
                            "nullable": {"type": "boolean"},
                        },
                    },
                },
            },
            # ndarray inputs share one dtype. Unique column names cannot be expressed in JSON
            # Schema (uniqueItems compares whole objects); the parser enforces them.
            "if": {"properties": {"kind": {"const": "ndarray"}}},
            "then": {
                "properties": {
                    "columns": {
                        "anyOf": [
                            {"items": {"properties": {"dtype": {"const": d}}}} for d in _DTYPES
                        ]
                    }
                }
            },
        },
        "output_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["names", "dtype", "shape"],
            "properties": {
                "names": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "minLength": 1},
                },
                "dtype": {"enum": list(_DTYPES)},
                "shape": {"type": "array", "items": _DIM},
            },
        },
        "artifacts": {
            "type": "object",
            "required": ["model"],
            "additionalProperties": _ARTIFACT,
        },
        "classes": {
            "oneOf": [
                {"type": "null"},
                *(
                    {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"type": t}}
                    for t in ("integer", "string")
                ),
            ]
        },
        "metadata": {
            "type": "object",
            "properties": {
                TEMPORAL_KEY: {
                    "type": "object",
                    "additionalProperties": {
                        "type": "string",
                        "pattern": TEMPORAL_PATTERN,
                    },
                },
                CATEGORIES_KEY: {
                    "type": "object",
                    "additionalProperties": {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "string"},
                    },
                },
                BOUNDARY_KEY: {
                    "type": "object",
                    "required": ["version", "outputs"],
                    "properties": {
                        "version": {"type": "string"},
                        "outputs": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["name", "source", "type", "ops"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "source": {"type": "string"},
                                    "type": {"type": "string"},
                                    "ops": {"type": "array", "items": {"type": "string"}},
                                },
                            },
                        },
                    },
                },
                SPLIT_KEY: _SPLIT,
            },
        },
    },
    "if": {"properties": {"task": {"const": "classification"}}},
    "then": {"properties": {"classes": {"type": "array"}}},
    "else": {"properties": {"classes": {"type": "null"}}},
}
