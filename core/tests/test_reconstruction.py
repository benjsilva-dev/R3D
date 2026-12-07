import json
import os
import sys
import threading
import time
import queue
import fcntl
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from recon3d.projects import ProjectBusyError, ProjectError, create_project, atomic_json, ensure_reconstruction_idle
from recon3d.selection import inventory_signature, _invalidate_reconstruction_history
from recon3d.reconstruction import (_safe_path, clean_mesh_components, export_standard_point_cloud,
                                    inspect_point_cloud, preview_point_cloud_crop, process_point_cloud,
                                    reconstruct_mesh, _run_command, ReconstructionJobManager, _now,
                                    _mark_derived_stale)


def _colored_cloud(path: Path):
    axis = np.linspace(-1, 1, 11)
    points = np.array([(x, y, z) for x in axis for y in axis for z in axis], dtype=float)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(np.tile([[0.2, 0.5, 0.8]], (len(points), 1)))
    assert o3d.io.write_point_cloud(str(path), cloud)


def test_reconstruction_input_path_rejects_traversal_and_accepts_project_file(tmp_path):
    root = create_project(tmp_path / "workspace", "safe")
    (root / "inputs" / "a.png").write_bytes(b"image")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (root / "inputs" / "escape.png").symlink_to(outside)
    assert _safe_path(root, "inputs/a.png").read_bytes() == b"image"
    with pytest.raises(ProjectError):
        _safe_path(root, "inputs/escape.png")
    with pytest.raises((ProjectError, FileNotFoundError)):
        _safe_path(root, "../outside.png")


def test_cloud_crop_and_export_keep_colors_and_create_new_artifact(tmp_path):
    source = tmp_path / "source.ply"
    target = tmp_path / "treated.ply"
    _colored_cloud(source)
    before = source.read_bytes()
    result = process_point_cloud(source, target, bounds={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)}, voxel_size=0.1)
    assert result["input_points"] == 1331
    assert 0 < result["output_points"] < result["input_points"]
    assert result["has_colors"] is True
    assert inspect_point_cloud(target)["points"] == result["output_points"]
    assert source.read_bytes() == before


def test_cloud_crop_rejects_empty_box_and_invalid_limits(tmp_path):
    source = tmp_path / "source.ply"
    _colored_cloud(source)
    with pytest.raises(ProjectError, match="não contém pontos"):
        process_point_cloud(source, tmp_path / "empty.ply", bounds={"x": (3, 4), "y": (3, 4), "z": (3, 4)})
    with pytest.raises(ProjectError, match="limite espacial"):
        process_point_cloud(source, tmp_path / "invalid.ply", bounds={"x": (2, 1), "y": (0, 1), "z": (0, 1)})


@pytest.mark.parametrize("with_colors", [False, True])
def test_standard_point_export_reopens_without_list_properties_and_preserves_color(tmp_path, with_colors):
    source, target = tmp_path / "source.ply", tmp_path / "standard.ply"
    if with_colors:
        _colored_cloud(source)
    else:
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        assert o3d.io.write_point_cloud(str(source), cloud)
    result = export_standard_point_cloud(source, target)
    header = target.read_bytes().split(b"end_header", 1)[0].lower()
    assert b"property list" not in header
    assert all(f"property double {axis}".encode() in header for axis in ("x", "y", "z"))
    assert result["has_colors"] is with_colors
    assert all((f"property uchar {color}".encode() in header) is with_colors for color in ("red", "green", "blue"))
    assert inspect_point_cloud(target)["points"] == result["points"]


def test_poisson_mesh_reopens_as_colored_vertex_ply(tmp_path):
    axis = np.linspace(-1, 1, 15)
    points = np.array([(np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)) for a in axis for b in np.linspace(0, 2 * np.pi, 30, endpoint=False)])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(np.tile([[0.8, 0.3, 0.2]], (len(points), 1)))
    cloud.estimate_normals()
    source = tmp_path / "sphere.ply"
    o3d.io.write_point_cloud(str(source), cloud)
    result = reconstruct_mesh(source, tmp_path / "mesh.ply", depth=5, smoothing_iterations=1,
                             color_distance=0.001, clean_components=True, minimum_component_faces=2)
    assert result["vertices"] > 0
    assert result["faces"] > 0
    assert result["has_vertex_colors"] is True
    assert result["without_color_support"] > 0
    assert result["color_unavailable_policy"] == "magenta_marker"
    colors = np.asarray(o3d.io.read_triangle_mesh(str(tmp_path / "mesh.ply")).vertex_colors)
    assert int(np.all(np.isclose(colors, [1, 0, 1]), axis=1).sum()) == result["without_color_support"]
    assert o3d.io.read_triangle_mesh(str(tmp_path / "mesh.ply")).has_vertex_colors()


def _two_component_mesh():
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # square, two connected faces
        [3, 0, 0], [4, 0, 0], [3, 1, 0],             # isolated one-face component
    ], dtype=float))
    mesh.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int32))
    return mesh


def test_component_cleanup_removes_small_component_and_unreferenced_vertices():
    mesh = _two_component_mesh()
    removed, remaining = clean_mesh_components(mesh, 2)
    assert (removed, remaining) == (1, 2)
    assert len(mesh.vertices) == 4


def test_component_cleanup_zero_threshold_and_remove_all_behavior():
    mesh = _two_component_mesh()
    assert clean_mesh_components(mesh, 0) == (0, 3)
    mesh = _two_component_mesh()
    removed, remaining = clean_mesh_components(mesh, 4)
    assert (removed, remaining) == (3, 0)
    assert len(mesh.vertices) == 0
    single = o3d.geometry.TriangleMesh()
    single.vertices = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float))
    single.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2]], dtype=np.int32))
    assert clean_mesh_components(single, 0) == (0, 1)
    duplicate = o3d.geometry.TriangleMesh()
    duplicate.vertices = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float))
    duplicate.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int32))
    assert clean_mesh_components(duplicate, 0) == (0, 1)


def test_crop_preview_counts_exactly_without_modifying_source(tmp_path):
    source = tmp_path / "source.ply"
    _colored_cloud(source)
    before = source.read_bytes()
    preview = preview_point_cloud_crop(source, {"x": (-.5, .5), "y": (-.5, .5), "z": (-.5, .5)}, maximum=10)
    assert preview["input_points"] == 1331
    assert preview["cropped_points"] == 125
    assert preview["sampled_points"] == 10
    assert preview["removed_points"] == 1206
    assert len(preview["removed_sample"]) == 10
    assert source.read_bytes() == before
    empty = preview_point_cloud_crop(source, {"x": (10, 11), "y": (10, 11), "z": (10, 11)}, maximum=10)
    assert empty["empty"] and empty["cropped_points"] == 0
    assert len(empty["removed_sample"]) == 10
    assert source.read_bytes() == before


def test_run_command_cancels_process_group_including_child(tmp_path):
    pid_file = tmp_path / "child.pid"
    child_code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    parent_code = ("import subprocess,sys,time,pathlib; "
                   f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
                   f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(60)")
    with pytest.raises(ProjectError, match="cancelada"):
        _run_command([sys.executable, "-c", parent_code], cwd=tmp_path, log_path=tmp_path / "cancel.log",
                     cancelled=lambda: pid_file.exists(), process_hook=lambda process: None)
    child_pid = int(pid_file.read_text())
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        proc_stat = Path(f"/proc/{child_pid}/stat")
        if not proc_stat.exists() or proc_stat.read_text().split()[2] == "Z":
            break
        time.sleep(.05)
    assert not proc_stat.exists() or proc_stat.read_text().split()[2] == "Z"


def test_run_command_cancellation_wins_if_process_exits_at_commit_boundary(tmp_path):
    calls = 0
    def cancelled():
        nonlocal calls
        calls += 1
        return calls >= 2
    with pytest.raises(ProjectError, match="cancelada"):
        _run_command([sys.executable, "-c", "pass"], cwd=tmp_path, log_path=tmp_path / "race.log",
                     cancelled=cancelled, process_hook=lambda process: None)


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_or_cancelled_retry_keeps_last_successful_stage(tmp_path, monkeypatch, cancelled):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "history")
    signature = inventory_signature([])
    atomic_json(root / "image_selection.json", {"revision": 1, "source_manifest": signature})
    run_id = "20261206T120000-acde1234"
    run_dir = root / "reconstructions" / run_id
    (run_dir / "mesh").mkdir(parents=True)
    artifact = run_dir / "mesh" / "malha-v001.ply"
    artifact.write_bytes(b"last-good")
    run = {"run_id": run_id, "selection_revision": 1, "selection_manifest": signature,
           "stages": {"sparse": {"status": "SUCCESS"}, "mesh": {"status": "SUCCESS", "output": "malha-v001.ply", "artifact_id": "old-id", "attempts": 1}}}
    atomic_json(run_dir / "run.json", run)
    job_id = "job-history"
    job = {"job_id": job_id, "project_id": "history", "run_id": run_id, "stage": "mesh", "status": "RUNNING",
           "options": {}, "progress": 0.5, "created_at": _now(), "updated_at": _now()}
    jobs = root / "jobs" / "reconstruction"; jobs.mkdir(parents=True)
    atomic_json(jobs / f"{job_id}.json", job)
    event = threading.Event()
    def fail_retry(self, *args, **kwargs):
        if cancelled: event.set()
        raise ProjectError("cancelada no teste" if cancelled else "falha no teste")
    monkeypatch.setattr(ReconstructionJobManager, "_do_mesh", fail_retry)
    manager = ReconstructionJobManager.__new__(ReconstructionJobManager)
    manager.workspace = workspace.resolve(); manager._queue = queue.Queue(); manager._lock = threading.RLock()
    manager._events = {job_id: event}; manager._processes = {}; manager._running_project = None
    manager._queue.put({"record": job, "run_dir": run_dir, "event": event, "selection": {}, "accepted": []})
    manager._queue.put(None)
    manager._loop()
    persisted = json.loads((run_dir / "run.json").read_text())
    assert persisted["stages"]["mesh"]["status"] == "SUCCESS"
    assert persisted["stages"]["mesh"]["artifact_id"] == "old-id"
    assert persisted["stages"]["mesh"]["last_attempt"]["status"] == ("CANCELLED" if cancelled else "FAILED")
    assert artifact.read_bytes() == b"last-good"
    job_after = json.loads((jobs / f"{job_id}.json").read_text())
    assert job_after["status"] == ("CANCELLED" if cancelled else "FAILED")


def test_recovery_does_not_interrupt_job_with_live_reconstruction_lock(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "locked")
    jobs = root / "jobs" / "reconstruction"; jobs.mkdir(parents=True)
    job_path = jobs / "active.json"
    atomic_json(job_path, {"status": "RUNNING", "job_id": "active"})
    lock_fd = os.open(root / ".reconstruction.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manager = ReconstructionJobManager.__new__(ReconstructionJobManager); manager.workspace = workspace.resolve()
    try:
        manager._recover()
        assert json.loads(job_path.read_text())["status"] == "RUNNING"
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN); os.close(lock_fd)
    manager._recover()
    assert json.loads(job_path.read_text())["status"] == "INTERRUPTED"


def test_recovery_preserves_pending_job_owned_by_live_supervisor(tmp_path):
    workspace = tmp_path / "workspace"
    root = create_project(workspace, "pending_live")
    jobs = root / "jobs" / "reconstruction"; jobs.mkdir(parents=True)
    job_path = jobs / "pending.json"
    atomic_json(job_path, {"status": "PENDING", "supervisor_pid": os.getpid()})
    manager = ReconstructionJobManager.__new__(ReconstructionJobManager); manager.workspace = workspace.resolve()
    manager._recover()
    assert json.loads(job_path.read_text())["status"] == "PENDING"
    with pytest.raises(ProjectBusyError, match="reconstrução pendente"):
        ensure_reconstruction_idle(root)
    atomic_json(job_path, {"status": "PENDING", "supervisor_pid": 2_147_483_647})
    manager._recover()
    assert json.loads(job_path.read_text())["status"] == "INTERRUPTED"


def test_new_upstream_artifacts_mark_only_derived_outputs_stale():
    run = {"stages": {
        "process": {"status": "SUCCESS", "artifact_id": "processed-old"},
        "mesh": {"status": "SUCCESS", "artifact_id": "mesh-current",
                 "history": [{"status": "SUCCESS", "artifact_id": "mesh-old"}]},
    }}
    _mark_derived_stale(run, "dense")
    assert run["stages"]["process"]["stale"] is True
    assert run["stages"]["mesh"]["stale"] is True
    assert run["stages"]["mesh"]["history"][0]["stale"] is True
    run["stages"]["process"]["stale"] = False
    _mark_derived_stale(run, "process")
    assert run["stages"]["process"]["stale"] is False
    assert run["stages"]["mesh"]["stale"] is True


def test_selection_change_persists_stale_markers_for_existing_run(tmp_path):
    root = create_project(tmp_path / "workspace", "selection_stale")
    run_dir = root / "reconstructions" / "20261206T120000-acde1234"
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / "run.json", {"selection_revision": 1, "stages": {
        name: {"status": "SUCCESS", "artifact_id": name} for name in ("sparse", "dense", "process", "mesh")}})
    _invalidate_reconstruction_history(root, 2)
    saved = json.loads((run_dir / "run.json").read_text())
    assert all(stage.get("stale") is True for stage in saved["stages"].values())
    assert all("seleção" in stage.get("stale_reason", "") for stage in saved["stages"].values())

