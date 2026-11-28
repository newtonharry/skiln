"""Bundle reads cannot escape the bundle directory; writes handle any existing target."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import skiln
from skiln.runtime import BundleIntegrityError, PortableModel
from tests.conftest import linear_reference

needs_symlinks = pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")


def _rewrite_artifact(bundle: Path, key: str, data: bytes) -> None:
    """Replace an artifact and re-pin its hash, as a deliberate (not accidental) edit would."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    entry = manifest["artifacts"][key]
    (bundle / entry["path"]).write_bytes(data)
    entry["sha256"] = hashlib.sha256(data).hexdigest()
    entry["size_bytes"] = len(data)
    (bundle / "manifest.json").write_text(json.dumps(manifest))


# --------------------------------------------------------------------------- reads


@needs_symlinks
def test_symlinked_artifact_is_rejected_even_when_hashes_match(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    outside = tmp_path / "outside.onnx"
    outside.write_bytes((bundle / "model.onnx").read_bytes())  # same bytes, same sha256
    (bundle / "model.onnx").unlink()
    (bundle / "model.onnx").symlink_to(outside)
    with pytest.raises(BundleIntegrityError, match="symlink"):
        skiln.load(bundle)


@needs_symlinks
def test_symlinked_manifest_is_rejected(regression_model: PortableModel, tmp_path: Path) -> None:
    bundle = regression_model.save(tmp_path / "b")
    outside = tmp_path / "manifest.json"
    os.replace(bundle / "manifest.json", outside)
    (bundle / "manifest.json").symlink_to(outside)
    with pytest.raises(BundleIntegrityError, match="symlink"):
        skiln.load(bundle)


@needs_symlinks
@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_symlink_swapped_in_after_checks_is_refused_by_open(
    regression_model: PortableModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate the race: the pre-open checks see a regular file, the open meets a symlink."""
    bundle = regression_model.save(tmp_path / "b")
    outside = tmp_path / "outside.onnx"
    outside.write_bytes((bundle / "model.onnx").read_bytes())
    (bundle / "model.onnx").unlink()
    (bundle / "model.onnx").symlink_to(outside)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self.absolute())
    with pytest.raises(BundleIntegrityError, match="cannot be opened as a regular file"):
        skiln.load(bundle)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_non_regular_artifacts_are_rejected(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    (bundle / "parity_report.json").unlink()
    os.mkfifo(bundle / "parity_report.json")  # must not block the loader
    with pytest.raises(BundleIntegrityError, match="not a regular file"):
        skiln.load(bundle)
    (bundle / "parity_report.json").unlink()
    (bundle / "parity_report.json").mkdir()
    with pytest.raises(BundleIntegrityError, match="not a regular file"):
        skiln.load(bundle)


@needs_symlinks
def test_bundle_root_may_itself_be_a_symlink(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    """``current -> v3`` style deploys: the root is followed, its files must be regular."""
    regression_model.save(tmp_path / "v3")
    (tmp_path / "current").symlink_to(tmp_path / "v3", target_is_directory=True)
    model = skiln.load(tmp_path / "current")
    np.testing.assert_array_equal(model.predict(np.ones((2, 2))), linear_reference(np.ones((2, 2))))


def test_missing_root_is_not_a_bundle(tmp_path: Path) -> None:
    with pytest.raises(BundleIntegrityError, match=r"missing manifest\.json"):
        skiln.load(tmp_path / "nope")
    (tmp_path / "file").write_text("x")
    with pytest.raises(BundleIntegrityError, match=r"missing manifest\.json"):
        skiln.load(tmp_path / "file")


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (b"[1, 2]", "must hold a JSON object, got list"),
        (b"null", "must hold a JSON object, got NoneType"),
    ],
)
def test_corrupt_or_non_object_parity_report_is_rejected(
    regression_model: PortableModel, tmp_path: Path, data: bytes, match: str
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    _rewrite_artifact(bundle, "parity_report", data)
    with pytest.raises(BundleIntegrityError, match=match):
        skiln.load(bundle)


def test_trailing_newline_in_manifest_hash_is_rejected(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["artifacts"]["model"]["sha256"] += "\n"
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="64 lowercase hex"):
        skiln.load(bundle)


def test_load_passes_providers_to_the_session(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    model = skiln.load(bundle, providers=["CPUExecutionProvider"])
    assert model.providers == ("CPUExecutionProvider",)
    assert model.session.get_providers() == ["CPUExecutionProvider"]


# --------------------------------------------------------------------------- writes


def _entries(path: Path) -> set[str]:
    return {p.name for p in path.iterdir()}


def test_save_replaces_a_regular_file(regression_model: PortableModel, tmp_path: Path) -> None:
    (tmp_path / "b").write_text("not a bundle")
    regression_model.save(tmp_path / "b")
    assert _entries(tmp_path) == {"b"}  # no orphaned .b.old-* file
    assert skiln.load(tmp_path / "b").manifest == regression_model.manifest


@needs_symlinks
def test_save_replaces_a_broken_symlink(regression_model: PortableModel, tmp_path: Path) -> None:
    (tmp_path / "b").symlink_to(tmp_path / "gone")
    regression_model.save(tmp_path / "b")
    assert _entries(tmp_path) == {"b"}
    assert not (tmp_path / "b").is_symlink()
    assert skiln.load(tmp_path / "b").manifest == regression_model.manifest


@needs_symlinks
def test_save_replaces_a_symlink_but_not_what_it_points_to(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "data.txt").write_text("user data")
    (tmp_path / "b").symlink_to(keep, target_is_directory=True)
    regression_model.save(tmp_path / "b")
    assert _entries(tmp_path) == {"b", "keep"}
    assert (keep / "data.txt").read_text() == "user data"
    assert not (tmp_path / "b").is_symlink()


def test_save_to_dot_replaces_the_current_bundle_directory(
    regression_model: PortableModel,
    transform_model: PortableModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "b"
    regression_model.save(bundle)
    monkeypatch.chdir(bundle)
    transform_model.save(Path("."))
    assert _entries(tmp_path) == {"b"}
    assert skiln.load(bundle).manifest.task == "transform"


def test_save_refuses_a_non_empty_non_bundle_directory(
    regression_model: PortableModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("keep me")
    monkeypatch.chdir(project)
    with pytest.raises(FileExistsError, match="not a skiln bundle"):
        regression_model.save(Path("."))
    assert _entries(project) == {"notes.txt"}
    assert _entries(tmp_path) == {"project"}


def test_save_fills_an_empty_directory(regression_model: PortableModel, tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    regression_model.save(tmp_path / "b")
    assert _entries(tmp_path / "b") == {"model.onnx", "manifest.json", "parity_report.json"}


def test_nan_in_manifest_metadata_fails_before_touching_disk(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    regression_model.manifest = replace(regression_model.manifest, metadata={"r2": float("nan")})
    with pytest.raises(ValueError, match="JSON compliant"):
        regression_model.save(tmp_path / "b")
    assert _entries(tmp_path) == set()


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd")
@pytest.mark.parametrize("failing", ["fdopen", "fstat"])
def test_bundle_file_descriptor_is_closed_when_reading_fails(
    regression_model: PortableModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    bundle = regression_model.save(tmp_path / "b")
    real = getattr(os, failing)

    def boom(*args: object, **kwargs: object) -> object:
        raise OSError(f"{failing} failed")

    before = _open_fds()
    monkeypatch.setattr(os, failing, boom)
    with pytest.raises(OSError, match=f"{failing} failed"):
        skiln.load(bundle)
    monkeypatch.setattr(os, failing, real)
    assert _open_fds() == before


def test_failed_serialization_creates_no_directories(
    regression_model: PortableModel, tmp_path: Path
) -> None:
    regression_model.parity_report = {"bad": float("inf")}  # not strict JSON
    with pytest.raises(ValueError):
        regression_model.save(tmp_path / "new" / "nested" / "bundle")
    assert list(tmp_path.iterdir()) == []
