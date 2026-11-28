"""On-disk bundle layout, atomic writes and integrity checks.

A bundle is a directory::

    model.onnx           the compiled graph
    manifest.json        BundleManifest, with SHA-256 + size of every artifact
    parity_report.json   optional verification evidence
    boundary.json        onnx-boundary: the ingress ops run before the graph
    prefix.pkl           split-auto: the fitted pipeline prefix run before the graph

Serving-runtime module: standard library and ``skiln.runtime`` only. ``prefix.pkl`` is
returned as bytes (after its SHA-256 is verified); only ``PortableModel`` unpickles it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skiln.runtime.manifest import (
    BOUNDARY_KEY,
    SPLIT_KEY,
    ArtifactEntry,
    BundleManifest,
    ManifestError,
)

MODEL_FILE = "model.onnx"
MANIFEST_FILE = "manifest.json"
PARITY_FILE = "parity_report.json"
BOUNDARY_FILE = "boundary.json"
PREFIX_FILE = "prefix.pkl"
_ARTIFACT_KEYS = {
    MODEL_FILE: "model",
    PARITY_FILE: "parity_report",
    BOUNDARY_FILE: "boundary",
    PREFIX_FILE: "prefix",
}


class BundleIntegrityError(ValueError):
    """A bundle on disk is missing files, corrupted, tampered with, or of an unknown version."""


def _entry(path: str, data: bytes) -> ArtifactEntry:
    return ArtifactEntry(path=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))


def write_bundle(
    path: str | os.PathLike[str],
    onnx_bytes: bytes,
    manifest: BundleManifest,
    parity_report: dict[str, Any] | None = None,
    *,
    boundary_json: str | None = None,
    prefix: bytes | None = None,
) -> BundleManifest:
    """Write a bundle directory atomically and return the manifest as written.

    Files are written and fsynced in a sibling temp directory, then renamed into place,
    so ``path`` never holds a partially written bundle. An existing bundle at ``path`` is
    moved aside only after the new one is complete, and restored if the swap fails. A file
    or symlink at ``path`` is replaced (never a symlink's target); a non-empty directory
    that is not a bundle raises ``FileExistsError``.
    """
    target = Path(os.path.abspath(path))  # absolute, so "." still has a name and a parent
    if target.is_dir() and not target.is_symlink() and not _replaceable_dir(target):
        raise FileExistsError(
            f"{target} is a non-empty directory that is not a skiln bundle; refusing to "
            "replace it. Choose a new or empty directory."
        )
    token = uuid.uuid4().hex[:12]
    tmp = target.parent / f".{target.name}.tmp-{token}"
    old = target.parent / f".{target.name}.old-{token}"
    files = {MODEL_FILE: onnx_bytes}
    if parity_report is not None:
        files[PARITY_FILE] = (
            json.dumps(parity_report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
    if boundary_json is not None:
        files[BOUNDARY_FILE] = boundary_json.encode()
    if prefix is not None:
        files[PREFIX_FILE] = prefix
    artifacts = {_ARTIFACT_KEYS[name]: _entry(name, data) for name, data in files.items()}
    written = dataclasses.replace(manifest, artifacts=artifacts)
    files[MANIFEST_FILE] = written.to_json().encode()

    target.parent.mkdir(parents=True, exist_ok=True)  # only after serialization succeeded
    tmp.mkdir()
    try:
        for name, data in files.items():
            with open(tmp / name, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        if os.path.lexists(target):  # lexists: a broken symlink is replaced too
            os.replace(target, old)
        os.replace(tmp, target)
    except BaseException:
        if os.path.lexists(old) and not os.path.lexists(target):
            os.replace(old, target)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if old.is_dir() and not old.is_symlink():
        shutil.rmtree(old, ignore_errors=True)
    else:  # a replaced file or symlink (never the symlink's target)
        old.unlink(missing_ok=True)
    return written


def _replaceable_dir(path: Path) -> bool:
    """An existing directory may be replaced only if it is empty or already a bundle."""
    return os.path.lexists(path / MANIFEST_FILE) or not any(path.iterdir())


@dataclass(frozen=True)
class BundleFiles:
    """A bundle's verified contents (every artifact's size and SHA-256 checked)."""

    onnx_bytes: bytes
    manifest: BundleManifest
    parity_report: dict[str, Any] | None
    boundary_json: str | None
    """``boundary.json`` (onnx-boundary bundles with boundary steps)."""
    prefix: bytes | None
    """``prefix.pkl`` (split-auto bundles with a Python prefix); never unpickled here."""


def read_bundle(path: str | os.PathLike[str]) -> BundleFiles:
    """Read and verify a bundle: schema version, then size + SHA-256 of every artifact.

    Bundle files must be regular files directly inside ``path``; symlinks are rejected so a
    bundle cannot make the loader read files outside it. A manifest that declares
    boundary steps (``metadata.boundary``) or a split prefix (``metadata.split``) must list
    ``boundary.json`` / ``prefix.pkl`` among its hashed artifacts, and only an
    ``onnx-boundary`` / ``split-auto`` bundle may carry them (checked before any artifact is
    read, so ``prefix.pkl`` is never handed out for another target).
    """
    root = Path(path)
    raw_manifest = _read_bundle_file(root, MANIFEST_FILE)
    if raw_manifest is None:
        raise BundleIntegrityError(f"{root} is not a skiln bundle: missing {MANIFEST_FILE}")
    manifest_path = root / MANIFEST_FILE
    try:
        raw = json.loads(raw_manifest.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BundleIntegrityError(f"{manifest_path} is not valid JSON: {exc}") from exc
    try:
        manifest = BundleManifest.from_dict(raw)
    except ManifestError as exc:
        raise BundleIntegrityError(f"{manifest_path}: invalid manifest: {exc}") from exc

    boundary_meta = manifest.metadata.get(BOUNDARY_KEY)
    split_meta = manifest.metadata.get(SPLIT_KEY)
    for key, meta, owner in (
        (BOUNDARY_KEY, boundary_meta, "onnx-boundary"),
        (SPLIT_KEY, split_meta, "split-auto"),
    ):
        present = key in manifest.metadata
        if present and not isinstance(meta, dict):
            raise BundleIntegrityError(
                f"{manifest_path}: metadata.{key} must be an object, got {type(meta).__name__}"
            )
        artifact = "boundary" if key == BOUNDARY_KEY else "prefix"
        if manifest.target != owner and (present or artifact in manifest.artifacts):
            raise BundleIntegrityError(
                f"{manifest_path}: a target={manifest.target!r} bundle cannot carry "
                f"metadata.{key} or a {artifact} artifact (only {owner} bundles do)"
            )
    declared = {
        "boundary": boundary_meta is not None,
        "prefix": bool((split_meta or {}).get("prefix_steps")),
    }
    for key, needed in declared.items():
        file_name = BOUNDARY_FILE if key == "boundary" else PREFIX_FILE
        if needed and key not in manifest.artifacts:
            raise BundleIntegrityError(
                f"{manifest_path}: the manifest declares {key} steps but lists no hashed "
                f"{file_name} artifact (missing or tampered with)"
            )
        if not needed and key in manifest.artifacts:
            raise BundleIntegrityError(
                f"{manifest_path}: artifact {file_name} is listed but the manifest declares no "
                f"{key} steps"
            )

    contents: dict[str, bytes] = {}
    for key, entry in manifest.artifacts.items():
        file = root / entry.path
        data = _read_bundle_file(root, entry.path)
        if data is None:
            raise BundleIntegrityError(f"{root}: artifact {key!r} is missing ({entry.path})")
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

    parity = None
    if "parity_report" in contents:
        parity_path = root / manifest.artifacts["parity_report"].path
        try:
            parity = json.loads(contents["parity_report"].decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BundleIntegrityError(f"{parity_path} is not valid JSON: {exc}") from exc
        if not isinstance(parity, dict):
            raise BundleIntegrityError(
                f"{parity_path} must hold a JSON object, got {type(parity).__name__}"
            )
    boundary_json = None
    if "boundary" in contents:
        try:
            boundary_json = contents["boundary"].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BundleIntegrityError(f"{root / BOUNDARY_FILE} is not UTF-8: {exc}") from exc
    return BundleFiles(contents["model"], manifest, parity, boundary_json, contents.get("prefix"))


# O_NOFOLLOW makes the open itself refuse a symlink, closing the gap between the checks
# below and the read; O_NONBLOCK stops a FIFO planted in the bundle from hanging the open.
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)


def _read_bundle_file(root: Path, name: str) -> bytes | None:
    """Bytes of the regular file ``root/name``, or None if it does not exist.

    ``name`` is a plain file name (the manifest forbids separators), so the only path
    component that can escape ``root`` is the file itself.
    """
    file = root / name
    if file.is_symlink():
        raise BundleIntegrityError(f"{file} is a symlink; bundle files must be regular files")
    if os.path.lexists(file) and not file.resolve().is_relative_to(root.resolve()):
        raise BundleIntegrityError(f"{file} resolves outside the bundle directory {root}")
    try:
        fd = os.open(file, _OPEN_FLAGS)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:  # ELOOP: swapped for a symlink after the checks above
        raise BundleIntegrityError(f"{file} cannot be opened as a regular file: {exc}") from exc
    try:  # fd must be closed on every path until fdopen owns it
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise BundleIntegrityError(f"{file} is not a regular file")
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        return fh.read()
