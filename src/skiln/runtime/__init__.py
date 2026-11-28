"""Serving runtime: load and run skiln bundles.

HARD INVARIANT: nothing under ``skiln.runtime`` may import scikit-learn, polars, pandas,
xgboost, lightgbm, skrub, onnx or spox. Serving needs only onnxruntime, numpy and the
standard library (enforced by ``tests/unit/test_bundle_roundtrip.py``).
"""

from skiln.runtime.bundle import BundleIntegrityError, read_bundle, write_bundle
from skiln.runtime.manifest import (
    MANIFEST_JSON_SCHEMA_V1,
    ArtifactEntry,
    BundleManifest,
    ManifestError,
    Precision,
    TargetTier,
)
from skiln.runtime.model import InputValidationError, PortableModel, load_bundle

__all__ = [
    "MANIFEST_JSON_SCHEMA_V1",
    "ArtifactEntry",
    "BundleIntegrityError",
    "BundleManifest",
    "InputValidationError",
    "ManifestError",
    "PortableModel",
    "Precision",
    "TargetTier",
    "load_bundle",
    "read_bundle",
    "write_bundle",
]
