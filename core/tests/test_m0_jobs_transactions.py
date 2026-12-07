import hashlib
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import recon3d.jobs as jobs_module
import recon3d.projects as projects
from recon3d.jobs import ImportJobManager
from recon3d.media import MediaCancelled, validate_media
from recon3d.projects import (
    ImportCancelled,
    ProjectBusyError,
    ProjectError,
    create_project,
    import_image_directory,
    open_project,
    project_lock,
)


def _png(path: Path, color: int = 50):
    image = np.full((32, 48, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_image_directory_is_atomic_on_failure_after_first_file_move(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "multi")
    source_dir = tmp_path / "images"
    source_dir.mkdir()
    _png(source_dir / "01.png", 20)
    _png(source_dir / "02.png", 80)
    original = projects.os.replace

    def fail_second_move(source, destination):
        if Path(destination).name == "02.png" and Path(destination).parent.name == "top":
            raise OSError("simulated crash during multi-image publication")
        return original(source, destination)

    monkeypatch.setattr(projects.os, "replace", fail_second_move)
    with pytest.raises(OSError, match="simulated crash"):
        import_image_directory(workspace, "multi", session="top", source_dir=source_dir, validator=validate_media, limit_bytes=1_000_000)
    _, config, manifest = open_project(workspace, "multi")
    assert config["inputs"]["images"] == []
    assert manifest["inputs"]["images"] == []
    assert not (root / "inputs/images/top/01.png").exists()
    assert not (root / "inputs/images/top/02.png").exists()
    assert not list((root / ".transactions").iterdir())
    assert (source_dir / "01.png").is_file() and (source_dir / "02.png").is_file()


def test_recovery_rolls_back_abrupt_interruption_and_preserves_old_manifest(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "recover")
    old_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    old_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    final = root / "inputs/images/top/01.png"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"new file moved before process termination")
    staged = root / ".transactions/txn/staging/02.png"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"not published")
    new_config = json.loads(json.dumps(old_config))
    new_config["inputs"]["images"] = ["inputs/images/top/01.png", "inputs/images/top/02.png"]
    new_manifest = json.loads(json.dumps(old_manifest))
    new_manifest["inputs"]["images"] = [{"path": "inputs/images/top/01.png"}, {"path": "inputs/images/top/02.png"}]
    projects.atomic_json(root / ".transactions/txn/journal.json", {
        "schema_version": 1, "phase": "COMMITTING", "old_config": old_config,
        "old_manifest": old_manifest, "new_config": new_config, "new_manifest": new_manifest,
        "entries": [
            {"staged": ".transactions/txn/staging/01.png", "final": "inputs/images/top/01.png"},
            {"staged": ".transactions/txn/staging/02.png", "final": "inputs/images/top/02.png"},
        ],
    })
    with project_lock(root):
        projects.recover_transactions(root)
    _, config, manifest = open_project(workspace, "recover")
    assert config["inputs"]["images"] == []
    assert manifest["inputs"]["images"] == []
    assert not final.exists()
    assert not (root / ".transactions/txn").exists()


def test_image_permission_denial_is_recorded_and_disk_shortage_is_actionable(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "capacity")
    source_dir = tmp_path / "inputs"
    source_dir.mkdir()
    _png(source_dir / "blocked.png")
    monkeypatch.setattr(projects, "_copy_hash", lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError("access denied")))
    imported = import_image_directory(workspace, "capacity", session="top", source_dir=source_dir, validator=validate_media, limit_bytes=100_000)
    assert imported == []
    _, config, manifest = open_project(workspace, "capacity")
    assert config["inputs"]["images"] == []
    assert any("access denied" in item.get("reason", "") for item in manifest["import_diagnostics"])

    monkeypatch.undo()
    monkeypatch.setattr(projects.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100, 100, 0))
    with pytest.raises(ProjectError, match="Espaço livre insuficiente"):
        import_image_directory(workspace, "capacity", session="top", source_dir=source_dir, validator=validate_media, limit_bytes=1_000_000)
    assert (source_dir / "blocked.png").exists()


def test_async_import_cancel_and_project_lock(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "async")
    source = tmp_path / "images"
    source.mkdir()
    _png(source / "one.png")
    started = threading.Event()

    def wait_until_cancelled(path, kind, *, cancel_event=None):
        started.set()
        while cancel_event is not None and not cancel_event.wait(0.01):
            pass
        raise MediaCancelled("cancel requested")

    monkeypatch.setattr(jobs_module, "validate_media", wait_until_cancelled)
    manager = ImportJobManager(workspace)
    try:
        job_id = manager.enqueue_images("async", session="top", source_dir=source, limit_bytes=10_000_000)
        assert started.wait(5)
        with pytest.raises(ProjectBusyError):
            manager.enqueue_images("async", session="bottom", source_dir=source, limit_bytes=10_000_000)
        assert manager.cancel("async", job_id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and manager.latest("async")["status"] in manager.ACTIVE:
            time.sleep(0.02)
        assert manager.latest("async")["status"] == "CANCELLED"
        _, config, manifest = open_project(workspace, "async")
        assert config["inputs"]["images"] == manifest["inputs"]["images"] == []
        assert not list((root / ".transactions").glob("*"))
    finally:
        manager.shutdown()


def test_async_image_job_persists_and_reports_rejections(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "async_success")
    source = tmp_path / "images"
    source.mkdir()
    _png(source / "one.png")
    (source / "bad.jpg").write_bytes(b"invalid")
    manager = ImportJobManager(workspace)
    try:
        job_id = manager.enqueue_images("async_success", session="top", source_dir=source, limit_bytes=1_000_000)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and manager._read("async_success", job_id)["status"] in manager.ACTIVE:
            time.sleep(.03)
        job = manager._read("async_success", job_id)
        assert job["status"] == "PARTIAL"
        assert len(job["outputs"]) == 1
        _, config, manifest = open_project(workspace, "async_success")
        assert len(config["inputs"]["images"]) == len(manifest["inputs"]["images"]) == 1
    finally:
        manager.shutdown()
