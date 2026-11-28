"""On-disk bundle layout, atomic writes and integrity checks.

A bundle is a directory::

    model.onnx           the compiled graph
    manifest.json        BundleManifest, with SHA-256 + size of every artifact
    parity_report.json   optional verification evidence

Serving-runtime module: standard library and ``skiln.runtime.manifest`` only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from skiln.runtime.manifest import ArtifactEntry, BundleManifest, ManifestError

MODEL_FILE = "model.onnx"
MANIFEST_FILE = "manifest.json"
PARITY_FILE = "parity_report.json"


class BundleIntegrityError(ValueError):
    """A bundle on disk is missing files, corrupted, tampered with, or of an unknown version."""


def _entry(path: str, data: bytes) -> ArtifactEntry:
    return ArtifactEntry(path=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))


def write_bundle(
    path: str | os.PathLike[str],
    onnx_bytes: bytes,
    manifest: BundleManifest,
    parity_report: dict[str, Any] | None = None,
) -> BundleManifest:
    """Write a bundle directory atomically and return the manifest as written.

    Files are written and fsynced in a sibling temp directory, then renamed into place,
    so ``path`` never holds a partially written bundle. An existing bundle at ``path`` is
    moved aside only after the new one is complete, and restored if the swap fails.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    tmp = target.parent / f".{target.name}.tmp-{token}"
    old = target.parent / f".{target.name}.old-{token}"
    files = {MODEL_FILE: onnx_bytes}
    if parity_report is not None:
        files[PARITY_FILE] = (
            json.dumps(parity_report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
    artifacts = {
        ("model" if name == MODEL_FILE else "parity_report"): _entry(name, data)
        for name, data in files.items()
    }
    written = dataclasses.replace(manifest, artifacts=artifacts)
    files[MANIFEST_FILE] = written.to_json().encode()

    tmp.mkdir()
    try:
        for name, data in files.items():
            with open(tmp / name, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        if target.exists():
            os.replace(target, old)
        os.replace(tmp, target)
    except BaseException:
        if old.exists() and not target.exists():
            os.replace(old, target)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return written


def read_bundle(
    path: str | os.PathLike[str],
) -> tuple[bytes, BundleManifest, dict[str, Any] | None]:
    """Read and verify a bundle: schema version, then size + SHA-256 of every artifact."""
    root = Path(path)
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"{root} is not a skiln bundle: missing {MANIFEST_FILE}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BundleIntegrityError(f"{manifest_path} is not valid JSON: {exc}") from exc
    try:
        manifest = BundleManifest.from_dict(raw)
    except ManifestError as exc:
        raise BundleIntegrityError(f"{manifest_path}: invalid manifest: {exc}") from exc

    contents: dict[str, bytes] = {}
    for key, entry in manifest.artifacts.items():
        file = root / entry.path
        if not file.is_file():
            raise BundleIntegrityError(f"{root}: artifact {key!r} is missing ({entry.path})")
        data = file.read_bytes()
        if len(data) != entry.size_bytes:
            raise BundleIntegrityError(
                f"{file}: size {len(data)} B does not match manifest {entry.size_bytes} B "
                "(truncated or modified)"
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry.sha256:
            raise BundleIntegrityError(
                f"{file}: sha256 {digest} does not match manifest {entry.sha256} "
                "(corrupted or tampered with)"
            )
        contents[key] = data
    parity = json.loads(contents["parity_report"]) if "parity_report" in contents else None
    return contents["model"], manifest, parity
