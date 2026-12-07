import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import recon3d.selection as selection_module
from recon3d.media import validate_media
from recon3d.projects import ProjectError, create_project, import_image_directory
from recon3d.selection import analyze_project, apply_proposal, get_selection, preview_proposal, set_decision


def _images(directory: Path, *, grayscale: bool = False):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(47)
    textured = rng.integers(0, 256, (80, 96), dtype=np.uint8)
    if not grayscale:
        textured = cv2.cvtColor(textured, cv2.COLOR_GRAY2BGR)
    assert cv2.imwrite(str(directory / ("gray.png" if grayscale else "color.png")), textured)
    flat = np.full((80, 96), 117, dtype=np.uint8)
    if not grayscale:
        flat = cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR)
    assert cv2.imwrite(str(directory / "flat.png"), flat)


def _import(workspace: Path, project: str, source: Path, session="top"):
    return import_image_directory(workspace, project, session=session, source_dir=source,
                                  validator=validate_media, limit_bytes=20_000_000)


def test_m0_project_opens_without_selection_and_analysis_handles_color_gray(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "legacy")
    source = tmp_path / "images"
    _images(source, grayscale=True)
    _import(workspace, "legacy", source)

    _, _, _, empty = get_selection(workspace, "legacy")
    assert {item["status"] for item in empty["entries"].values()} == {"UNANALYZED"}
    contract = analyze_project(workspace, "legacy", max_dimension=64)

    assert contract["schema_version"] == 1
    assert {item["analysis"]["max_dimension"] for item in contract["entries"].values()} == {64}
    assert {item["analysis"]["color_mode"] for item in contract["entries"].values()} == {"grayscale_input"}
    assert len(contract["accepted_output"]["images"]) == 2
    assert all(row["path"].startswith("inputs/images/top/") and len(row["sha256"]) == 64
               for row in contract["accepted_output"]["images"])
    assert (root / "image_selection.json").is_file()


def test_sessions_manual_decisions_proposals_and_atomic_persistence(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "selection")
    top = tmp_path / "top"
    bottom = tmp_path / "bottom"
    _images(top)
    _images(bottom, grayscale=True)
    _import(workspace, "selection", top, "top")
    _import(workspace, "selection", bottom, "bottom")
    contract = analyze_project(workspace, "selection")
    assert {item["session"] for item in contract["entries"].values()} == {"top", "bottom"}
    entries = list(contract["entries"].values())
    flat = next(item for item in entries if item["path"].endswith("flat.png"))
    assert flat["score"] == 0
    assert any(item["analysis"]["color_mode"] == "grayscale_from_color" for item in entries)

    contract = set_decision(workspace, "selection", flat["image_id"], status="REJECTED", reason="desfocada")
    proposal = preview_proposal(contract, mode="max_images", value=2)
    assert all(row["proposed_status"] == "REJECTED" for row in proposal["preview"] if row["preserved_manual"])
    applied = apply_proposal(workspace, "selection", proposal, expected_revision=contract["revision"])
    assert applied["limit"]["max_images"] == 2
    assert applied["entries"][flat["image_id"]]["status"] == "REJECTED"
    assert applied["entries"][flat["image_id"]]["decision_source"] == "manual"
    assert len(applied["accepted_output"]["images"]) == 2
    reopened = json.loads((workspace / "selection" / "image_selection.json").read_text())
    assert reopened["revision"] == applied["revision"]

    stale_preview = preview_proposal(applied, mode="absolute_threshold", value=1)
    set_decision(workspace, "selection", entries[0]["image_id"], status="REJECTED")
    with pytest.raises(ProjectError, match="mudou desde a prévia"):
        apply_proposal(workspace, "selection", stale_preview, expected_revision=applied["revision"])


def test_missing_and_changed_images_are_stale_without_mutating_source(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "stale")
    source = tmp_path / "original"
    _images(source)
    original_hash = __import__("hashlib").sha256((source / "color.png").read_bytes()).hexdigest()
    _import(workspace, "stale", source)
    contract = analyze_project(workspace, "stale")
    item = next(row for row in contract["entries"].values() if row["path"].endswith("color.png"))
    imported_file = root / item["path"]
    imported_file.write_bytes(b"changed after import")
    flat = next(row for row in contract["entries"].values() if row["path"].endswith("flat.png"))
    (root / flat["path"]).unlink()
    updated = analyze_project(workspace, "stale")
    assert updated["entries"][item["image_id"]]["status"] == "STALE"
    assert updated["entries"][flat["image_id"]]["status"] == "STALE"
    assert len(updated["accepted_output"]["images"]) == 0
    assert __import__("hashlib").sha256((source / "color.png").read_bytes()).hexdigest() == original_hash


def test_relative_threshold_is_consistent_and_manual_is_never_overwritten(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "threshold")
    top = tmp_path / "top"
    _images(top)
    _import(workspace, "threshold", top)
    contract = analyze_project(workspace, "threshold")
    manual = next(iter(contract["entries"].values()))
    contract = set_decision(workspace, "threshold", manual["image_id"], status="ACCEPTED", reason="revisada")
    proposal = preview_proposal(contract, mode="relative_threshold", value=1.0)
    assert proposal["parameters"]["per_session"].keys() == {"top"}
    result = apply_proposal(workspace, "threshold", proposal, expected_revision=contract["revision"])
    assert result["entries"][manual["image_id"]]["reason"] == "revisada"
    assert result["entries"][manual["image_id"]]["decision_source"] == "manual"
    reanalyzed = analyze_project(workspace, "threshold", max_dimension=512)
    assert reanalyzed["analysis_parameters"]["max_dimension"] == 512
    assert reanalyzed["entries"][manual["image_id"]]["reason"] == "revisada"
    assert reanalyzed["entries"][manual["image_id"]]["decision_source"] == "manual"
    assert reanalyzed["entries"][manual["image_id"]]["analysis"]["max_dimension"] == 512


def test_absolute_threshold_generates_explicit_per_session_preview(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "absolute")
    source = tmp_path / "images"
    _images(source)
    _import(workspace, "absolute", source)
    contract = analyze_project(workspace, "absolute")
    proposal = preview_proposal(contract, mode="absolute_threshold", value=1)
    assert proposal["parameters"] == {"mode": "absolute_threshold", "value": 1.0, "per_session": {"top": 1.0}}
    flat = next(row for row in proposal["preview"] if row["path"].endswith("flat.png"))
    assert flat["proposed_status"] == "REJECTED"


def test_invalid_analysis_scale_and_limit_conflicting_manual_acceptance(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "bounds")
    with pytest.raises(ProjectError, match="dimensão máxima"):
        analyze_project(workspace, "bounds", max_dimension=10)


def test_small_image_error_and_failed_atomic_save_preserve_last_selection(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    create_project(workspace, "failure")
    source = tmp_path / "small"
    source.mkdir()
    assert cv2.imwrite(str(source / "tiny.png"), np.full((2, 2), 20, dtype=np.uint8))
    assert cv2.imwrite(str(source / "valid.png"), np.random.default_rng(19).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "failure", source)
    contract = analyze_project(workspace, "failure")
    entry = next(iter(contract["entries"].values()))
    assert entry["status"] == "ERROR"
    assert "3×3" in entry["error"]
    valid_entry = next(row for row in contract["entries"].values() if row["path"].endswith("valid.png"))
    before = json.loads((workspace / "failure" / "image_selection.json").read_text())
    monkeypatch.setattr(selection_module, "atomic_json", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk unavailable")))
    with pytest.raises(OSError, match="disk unavailable"):
        set_decision(workspace, "failure", valid_entry["image_id"], status="REJECTED")
    after = json.loads((workspace / "failure" / "image_selection.json").read_text())
    assert after == before


def test_manual_acceptance_cannot_exceed_limit_and_limit_is_integral(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "manual_limit")
    source = tmp_path / "images"
    _images(source)
    _import(workspace, "manual_limit", source)
    contract = analyze_project(workspace, "manual_limit")
    entries = list(contract["entries"].values())
    for entry in entries:
        contract = set_decision(workspace, "manual_limit", entry["image_id"], status="ACCEPTED")
    with pytest.raises(ProjectError, match="decisões manuais aceitas"):
        preview_proposal(contract, mode="max_images", value=1)
    with pytest.raises(ProjectError, match="número inteiro"):
        preview_proposal(contract, mode="max_images", value=1.5)


def test_zero_rule_is_invalidated_without_accepting_on_reanalysis(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "zero")
    source = tmp_path / "images"
    source.mkdir()
    assert cv2.imwrite(str(source / "view.png"), np.random.default_rng(25).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "zero", source)
    contract = analyze_project(workspace, "zero")
    proposal = preview_proposal(contract, mode="max_images", value=0)
    applied = apply_proposal(workspace, "zero", proposal, expected_revision=contract["revision"])
    assert applied["accepted_output"]["images"] == []
    assert applied["limit"]["max_images"] == 0

    reanalyzed = analyze_project(workspace, "zero", max_dimension=512)
    assert reanalyzed["entries"][proposal["preview"][0]["image_id"]]["status"] == "UNANALYZED"
    assert reanalyzed["entries"][proposal["preview"][0]["image_id"]]["score"] is not None
    assert reanalyzed["accepted_output"]["images"] == []
    assert reanalyzed["limit"]["max_images"] is None
    assert reanalyzed["threshold"]["mode"] == "none"
    assert reanalyzed["selection_notice"]

    again = analyze_project(workspace, "zero", max_dimension=512)
    assert again["entries"][proposal["preview"][0]["image_id"]]["status"] == "UNANALYZED"
    assert again["accepted_output"]["images"] == []
    _, _, _, reopened = get_selection(workspace, "zero")
    confirmed_again = preview_proposal(reopened, mode="max_images", value=1)
    restored = apply_proposal(workspace, "zero", confirmed_again, expected_revision=reopened["revision"])
    assert len(restored["accepted_output"]["images"]) == 1


def test_new_import_invalidates_rule_and_preserves_manual_decision(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "added")
    source = tmp_path / "initial"
    source.mkdir()
    assert cv2.imwrite(str(source / "view_a.png"), np.random.default_rng(31).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "added", source)
    contract = analyze_project(workspace, "added")
    entry = next(iter(contract["entries"].values()))
    contract = set_decision(workspace, "added", entry["image_id"], status="REJECTED", reason="revisão pessoal")
    proposal = preview_proposal(contract, mode="max_images", value=0)
    applied = apply_proposal(workspace, "added", proposal, expected_revision=contract["revision"])
    assert applied["entries"][entry["image_id"]]["decision_source"] == "manual"

    extra = tmp_path / "additional"
    extra.mkdir()
    assert cv2.imwrite(str(extra / "view_b.png"), np.random.default_rng(32).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "added", extra)
    refreshed = analyze_project(workspace, "added")
    assert refreshed["entries"][entry["image_id"]]["status"] == "REJECTED"
    assert refreshed["entries"][entry["image_id"]]["reason"] == "revisão pessoal"
    assert refreshed["entries"][entry["image_id"]]["decision_source"] == "manual"
    new = next(row for row in refreshed["entries"].values() if row["path"].endswith("view_b.png"))
    assert new["status"] == "UNANALYZED"
    assert refreshed["accepted_output"]["images"] == []
    assert refreshed["limit"]["max_images"] is None


def test_preview_is_bound_to_project_inventory_and_analysis_revision(tmp_path):
    workspace = tmp_path / "workspace"
    create_project(workspace, "preview_a")
    create_project(workspace, "preview_b")
    source = tmp_path / "first"
    source.mkdir()
    assert cv2.imwrite(str(source / "one.png"), np.random.default_rng(40).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "preview_a", source)
    _import(workspace, "preview_b", source)
    a = analyze_project(workspace, "preview_a")
    b = analyze_project(workspace, "preview_b")
    proposal = preview_proposal(a, mode="max_images", value=1)
    with pytest.raises(ProjectError, match="outro projeto"):
        apply_proposal(workspace, "preview_b", proposal, expected_revision=b["revision"])

    added = tmp_path / "added"
    added.mkdir()
    assert cv2.imwrite(str(added / "two.png"), np.random.default_rng(41).integers(0, 256, (32, 32), dtype=np.uint8))
    _import(workspace, "preview_a", added)
    with pytest.raises(ProjectError, match="inventário mudou"):
        apply_proposal(workspace, "preview_a", proposal, expected_revision=a["revision"])

    refreshed = analyze_project(workspace, "preview_a")
    new_proposal = preview_proposal(refreshed, mode="max_images", value=1)
    changed = analyze_project(workspace, "preview_a", max_dimension=512)
    with pytest.raises(ProjectError, match="seleção mudou"):
        apply_proposal(workspace, "preview_a", new_proposal, expected_revision=refreshed["revision"])


def test_relative_threshold_combines_legacy_groups():
    entries = {
        "a": {"image_id": "a", "session": "top", "path": "a.png", "score": 10.0, "current": True, "status": "ACCEPTED", "decision_source": "default"},
        "b": {"image_id": "b", "session": "bottom", "path": "b.png", "score": 100.0, "current": True, "status": "ACCEPTED", "decision_source": "default"},
    }
    proposal = preview_proposal({"entries": entries}, mode="relative_threshold", value=1.0)
    assert proposal["decisions"]["a"]["status"] == "REJECTED"
    assert proposal["decisions"]["b"]["status"] == "ACCEPTED"
    assert set(proposal["parameters"]["per_session"].values()) == {55.0}

