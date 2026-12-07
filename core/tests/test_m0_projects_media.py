import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from recon3d.media import MediaError, validate_media
from recon3d.projects import ProjectBusyError, ProjectError, create_project, delete_project, import_image_directory, list_projects, open_project, project_lock


def test_create_reopen_and_reject_invalid_or_existing_project(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "objeto_01", "Objeto teste")
    (root / "config.json").write_text((root / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    reopened, config, manifest = open_project(workspace, "objeto_01")
    assert reopened == root
    assert config["schema_version"] == manifest["schema_version"] == 1
    assert config["project_id"] == manifest["project_id"] == "objeto_01"
    assert manifest["title"] == "Objeto teste"
    assert root.joinpath("inputs").is_dir()
    assert list_projects(workspace) == ["objeto_01"]
    with pytest.raises(ProjectError, match="já existe"):
        create_project(workspace, "objeto_01")
    for invalid in ("../escape", "a/b", "", ".", "has spaces"):
        with pytest.raises(ProjectError):
            create_project(workspace, invalid)


def test_image_import_keeps_source_hashes_and_rejects_corrupt_image(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "images")
    source_dir = tmp_path / "original com espaços"
    source_dir.mkdir()
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[:, :, 1] = 127
    valid = source_dir / "objeto principal.png"
    assert cv2.imwrite(str(valid), image)
    original_bytes = valid.read_bytes()
    corrupt = source_dir / "quebrada.jpg"
    corrupt.write_bytes(b"not an image")
    records = import_image_directory(workspace, "images", session="top", source_dir=source_dir, validator=validate_media, limit_bytes=10_000_000)
    assert len(records) == 1
    record = records[0]
    assert record["sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert valid.read_bytes() == original_bytes
    assert record["validation"]["width"] == 32
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"]["images"][0]["path"] == "inputs/images/top/objeto principal.png"
    assert any(item["status"] == "REJECTED" for item in manifest["import_diagnostics"])



def test_image_validator_rejects_non_image_input(tmp_path):
    source = tmp_path / "entrada.bin"
    source.write_bytes(b"unsupported content")
    with pytest.raises(MediaError, match="Somente imagens"):
        validate_media(source, "video")


def test_delete_project_preserves_other_projects_and_originals(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "delete_me")
    other = create_project(workspace, "keep_me")
    original = tmp_path / "original.png"
    original.write_bytes(b"original")
    (root / "inputs" / "copy.png").write_bytes(b"copy")
    with project_lock(root), pytest.raises(ProjectBusyError):
        delete_project(workspace, "delete_me")
    delete_project(workspace, "delete_me")
    assert not root.exists()
    assert other.is_dir()
    assert original.read_bytes() == b"original"
    assert list_projects(workspace) == ["keep_me"]
    with pytest.raises(ProjectError):
        delete_project(workspace, "../keep_me")
    (workspace / "alias").symlink_to(other, target_is_directory=True)
    with pytest.raises(ProjectError, match="simbólico"):
        delete_project(workspace, "alias")
    assert other.is_dir()
