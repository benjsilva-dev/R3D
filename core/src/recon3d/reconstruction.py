"""Execução local versionada de SfM, densificação e tratamento geométrico."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import fcntl
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .projects import ProjectBusyError, ProjectError, atomic_json, ensure_reconstruction_idle, open_project, project_lock, project_root
from .selection import SELECTION_FILE, inventory_signature
from .visualization import read_colmap_point_reprojection_errors, read_colmap_registered_image_names, summarize_reprojection_errors


ACTIVE = {"PENDING", "RUNNING", "CANCEL_REQUESTED"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if root.resolve() not in path.parents or not path.is_file():
        raise ProjectError("Uma imagem selecionada aponta para fora do projeto ou não é um arquivo regular.")
    return path


def _load_current_inputs(workspace: Path, project_id: str, *, lock_held: bool = False) -> tuple[Path, dict, list[dict]]:
    root, _, manifest = open_project(workspace, project_id, lock_held=lock_held)
    selection_path = root / SELECTION_FILE
    if not selection_path.is_file():
        raise ProjectError("Analise e selecione imagens antes de iniciar a reconstrução.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    inventory = manifest.get("inputs", {}).get("images", [])
    if selection.get("source_manifest") != inventory_signature(inventory):
        raise ProjectError("A seleção está desatualizada. Atualize a análise das imagens antes de reconstruir.")
    accepted = selection.get("accepted_output", {}).get("images", [])
    if len(accepted) < 3:
        raise ProjectError("São necessárias pelo menos três imagens aceitas para iniciar SfM.")
    imported = {(item.get("session"), item.get("path"), item.get("sha256")): item for item in inventory}
    validated = []
    for item in accepted:
        key = (item.get("session"), item.get("path"), item.get("sha256"))
        source = imported.get(key)
        if source is None:
            raise ProjectError("A seleção contém uma imagem que não pertence ao inventário atual.")
        path = _safe_path(root, item["path"])
        if _sha256(path) != item["sha256"]:
            raise ProjectError(f"A imagem {item['path']} mudou após a seleção. Reimporte ou atualize o inventário.")
        validated.append({**item, "source_path": path})
    if len({item["path"] for item in validated}) != len(validated):
        raise ProjectError("Há nomes repetidos no conjunto aceito; revise a importação antes de executar.")
    return root, selection, validated


def _run_command(args: list[str], *, cwd: Path, log_path: Path, cancelled: Callable[[], bool], process_hook: Callable[[subprocess.Popen | None], None], timeout: int | None = None) -> tuple[float, str]:
    start = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(args) + "\n\n")
        log.flush()
        if cancelled():
            raise ProjectError("Operação cancelada antes de iniciar o subprocesso.")
        process = subprocess.Popen(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True,
                                   start_new_session=True, env={**os.environ, "OMP_NUM_THREADS": os.environ.get("RECON3D_THREADS", "4")})
        process_hook(process)
        try:
            while process.poll() is None:
                if cancelled() or (timeout is not None and time.monotonic() - start > timeout):
                    was_cancelled = cancelled()
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=3)
                    # Reap remaining children in the group before releasing the stage lock.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if was_cancelled or cancelled():
                        raise ProjectError("Operação cancelada; os artefatos desta etapa não foram publicados como concluídos.")
                    raise ProjectError(f"Comando excedeu o limite de {timeout} segundos; consulte o log {log_path.name}.")
                time.sleep(0.2)
            process.wait()
            if cancelled():
                raise ProjectError("Operação cancelada durante a finalização; o resultado não foi publicado como concluído.")
        finally:
            process_hook(None)
        duration = time.monotonic() - start
        if process.returncode:
            try: log_name = str(log_path.relative_to(cwd.parent))
            except ValueError: log_name = log_path.name
            raise ProjectError(f"Comando terminou com código {process.returncode}; consulte o log {log_name}.")
    return duration, log_path.read_text(encoding="utf-8", errors="replace")


def clean_mesh_components(mesh, minimum_component_faces: int) -> tuple[int, int]:
    """Remove degeneradas e componentes pequenas; retorna (faces removidas, faces restantes)."""
    import numpy as np
    mesh.remove_degenerate_triangles()
    triangles = np.asarray(mesh.triangles)
    if len(triangles):
        # Canonical vertex order catches duplicate faces even if winding differs.
        _, first_indices = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
        keep = np.zeros(len(triangles), dtype=bool)
        keep[first_indices] = True
        mesh.remove_triangles_by_mask(~keep)
    mesh.remove_duplicated_vertices()
    if minimum_component_faces > 0 and len(mesh.triangles):
        triangle_clusters, cluster_face_counts, _cluster_areas = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters, dtype=np.int64)
        cluster_face_counts = np.asarray(cluster_face_counts, dtype=np.int64)
        remove_mask = cluster_face_counts[triangle_clusters] < minimum_component_faces
        removed = int(remove_mask.sum())
        mesh.remove_triangles_by_mask(remove_mask)
        mesh.remove_unreferenced_vertices()
    else:
        removed = 0
        mesh.remove_unreferenced_vertices()
    return removed, len(mesh.triangles)


def _count_mask_regions(mesh, vertex_mask) -> int:
    import numpy as np
    mask = np.asarray(vertex_mask, dtype=bool)
    if not mask.any():
        return 0
    mesh.compute_adjacency_list()
    adjacency = mesh.adjacency_list
    remaining = set(np.flatnonzero(mask).tolist())
    regions = 0
    while remaining:
        regions += 1
        stack = [remaining.pop()]
        while stack:
            vertex = stack.pop()
            for neighbor in adjacency[vertex]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return regions


def _tool_version(executable: str, args: list[str], cwd: Path) -> str:
    found = shutil.which(executable)
    if not found:
        raise ProjectError(f"Executável obrigatório indisponível: {executable}.")
    try:
        result = subprocess.run([found, *args], cwd=cwd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProjectError(f"Não foi possível diagnosticar {executable}: {exc}") from exc
    return next((line.strip() for line in (result.stdout + result.stderr).splitlines() if line.strip()), executable)


def _model_stats(model_dir: Path, colmap: str, run_dir: Path, cancelled, hook) -> tuple[int, str]:
    _, output = _run_command([colmap, "model_analyzer", "--path", str(model_dir)], cwd=run_dir,
                              log_path=run_dir / "logs" / f"model-{model_dir.name}.log", cancelled=cancelled, process_hook=hook)
    match = re.search(r"Registered images:\s*(\d+)", output, re.I)
    return int(match.group(1)) if match else 0, output


def _write_run(run_dir: Path, run: dict) -> None:
    atomic_json(run_dir / "run.json", run)


def _mark_derived_stale(run: dict, source_stage: str) -> None:
    targets = {"dense": ("process", "mesh"), "process": ("mesh",)}.get(source_stage, ())
    reasons = {"dense": "Uma nova nuvem densa foi gerada depois deste artefato.",
               "process": "Uma nova versão tratada foi gerada depois desta malha."}
    for target in targets:
        prior = run.get("stages", {}).get(target, {})
        for item in prior.get("history", []) + [prior]:
            if item.get("status") == "SUCCESS":
                item["stale"] = True
                item["stale_reason"] = reasons[source_stage]


def _run_geometry_worker(stage: str, run_dir: Path, params: dict, *, cancelled, hook) -> dict:
    worker_dir = run_dir / ".worker_tmp" / uuid.uuid4().hex
    worker_dir.mkdir(parents=True, exist_ok=False)
    params_path, result_path = worker_dir / "params.json", worker_dir / "result.json"
    atomic_json(params_path, params)
    log_path = run_dir / "logs" / f"{stage}-geometry-{worker_dir.name}.log"
    try:
        try:
            _run_command([sys.executable, "-m", "recon3d.reconstruction_worker", stage, str(params_path), str(result_path)],
                         cwd=run_dir, log_path=log_path, cancelled=cancelled, process_hook=hook)
        except ProjectError as exc:
            if result_path.is_file():
                try:
                    worker_result = json.loads(result_path.read_text(encoding="utf-8"))
                    if worker_result.get("error"):
                        raise ProjectError(worker_result["error"]) from exc
                except json.JSONDecodeError:
                    pass
            raise
        if not result_path.is_file():
            raise ProjectError(f"O worker de {stage} terminou sem retornar métricas; consulte {log_path.name}.")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("error"):
            raise ProjectError(result["error"])
        return result
    finally:
        shutil.rmtree(worker_dir, ignore_errors=True)


def _do_sparse(root: Path, run_dir: Path, selection: dict, accepted: list[dict], options: dict, cancelled, hook, progress) -> dict:
    started = time.monotonic()
    colmap = shutil.which("colmap")
    if not colmap:
        raise ProjectError("COLMAP não está disponível neste ambiente Docker.")
    image_dir = run_dir / "inputs"
    image_dir.mkdir(parents=True, exist_ok=False)
    input_records = []
    for index, item in enumerate(accepted):
        if cancelled():
            raise ProjectError("Operação cancelada antes da extração de características.")
        suffix = Path(item["path"]).suffix.lower()
        name = f"image_{index + 1:04d}{suffix}"
        source_path = _safe_path(root, item["path"])
        if _sha256(source_path) != item["sha256"]:
            raise ProjectError(f"A imagem {item['path']} mudou após o enfileiramento. Atualize a seleção e inicie novamente.")
        shutil.copy2(source_path, image_dir / name)
        if _sha256(image_dir / name) != item["sha256"]:
            raise ProjectError(f"A imagem {item['path']} mudou durante a cópia para a execução.")
        input_records.append({"name": name, "source_path": item["path"], "sha256": item["sha256"], "image_id": item["image_id"]})
    atomic_json(run_dir / "inputs.json", {"selection_revision": selection.get("revision"), "source_manifest": selection.get("source_manifest"), "images": input_records})
    database = run_dir / "database.db"
    sparse_root = run_dir / "sparse_models"
    sparse_root.mkdir()
    log_dir = run_dir / "logs"
    common = {"cwd": run_dir, "cancelled": cancelled, "process_hook": hook}
    progress("Extraindo características das imagens", 0.12)
    _run_command([colmap, "feature_extractor", "--database_path", str(database), "--image_path", str(image_dir),
                  "--ImageReader.camera_model", str(options.get("camera_model", "SIMPLE_RADIAL")),
                  "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", str(options["threads"]),
                  "--SiftExtraction.max_image_size", str(options["max_image_size"]),
                  "--SiftExtraction.max_num_features", str(options["max_features"])], log_path=log_dir / "features.log", **common)
    progress("Comparando pares de imagens em CPU", 0.32)
    matcher = options.get("matcher", "exhaustive")
    matcher_name = "sequential_matcher" if matcher == "sequential" else "exhaustive_matcher"
    matcher_flags = (["--SequentialMatching.overlap", str(options.get("sequential_overlap", 10)), "--SequentialMatching.loop_detection", "0"]
                     if matcher == "sequential" else [])
    _run_command([colmap, matcher_name, "--database_path", str(database), "--SiftMatching.use_gpu", "0",
                  "--SiftMatching.num_threads", str(options["threads"]), *matcher_flags], log_path=log_dir / "matching.log", **common)
    progress("Estimando câmeras e pontos esparsos", 0.52)
    _run_command([colmap, "mapper", "--database_path", str(database), "--image_path", str(image_dir),
                  "--output_path", str(sparse_root), "--Mapper.num_threads", str(options["threads"])],
                 log_path=log_dir / "mapper.log", **common)
    models = []
    for model_dir in sorted(path for path in sparse_root.iterdir() if path.is_dir()):
        registered, analyzer = _model_stats(model_dir, colmap, run_dir, cancelled, hook)
        points = re.search(r"Points:\s*(\d+)", analyzer, re.I)
        reproj = re.search(r"mean reprojection error:\s*([\d.eE+-]+)", analyzer, re.I)
        models.append({"path": model_dir.name, "registered_images": registered,
                       "points": int(points.group(1)) if points else None,
                       "mean_reprojection_error_px": float(reproj.group(1)) if reproj else None})
    if not models:
        raise ProjectError("COLMAP não produziu nenhum modelo. Revise iluminação, textura e sobreposição das imagens.")
    selected = max(models, key=lambda item: (item["registered_images"], item["points"] or 0))
    if selected["registered_images"] < 3:
        raise ProjectError("Menos de três imagens foram registradas. O modelo não pode avançar para densificação.")
    model_dir = sparse_root / selected["path"]
    sparse_ply = run_dir / "sparse.ply"
    _run_command([colmap, "model_converter", "--input_path", str(model_dir), "--output_path", str(sparse_ply), "--output_type", "PLY"],
                 log_path=log_dir / "sparse-export.log", **common)
    text_model = run_dir / "sparse_text"
    text_model.mkdir()
    _run_command([colmap, "model_converter", "--input_path", str(model_dir), "--output_path", str(text_model), "--output_type", "TXT"],
                 log_path=log_dir / "cameras-export.log", **common)
    registered_image_names = read_colmap_registered_image_names(text_model / "images.txt")
    camera_centers = []
    try:
        from scipy.spatial.transform import Rotation
        import numpy as np
        lines = (text_model / "images.txt").read_text(encoding="utf-8").splitlines()
        for line in lines:
            fields = line.split()
            if not fields or fields[0].startswith("#") or not fields[0].isdigit() or len(fields) < 10:
                continue
            try:
                qw, qx, qy, qz, tx, ty, tz = map(float, fields[1:8])
                rotation = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                center = -rotation.T @ np.array([tx, ty, tz])
                if np.isfinite(center).all():
                    camera_centers.append({"image": " ".join(fields[9:]), "xyz": [float(value) for value in center]})
            except ValueError:
                continue
    except (OSError, ImportError):
        camera_centers = []
    point_errors = read_colmap_point_reprojection_errors(text_model / "points3D.txt")
    progress("Validando a nuvem esparsa", 0.68)
    stats = inspect_point_cloud(sparse_ply)
    if stats["points"] < 1:
        raise ProjectError("A nuvem esparsa exportada não contém pontos válidos.")
    return {"status": "SUCCESS", "finished_at": _now(), "duration_seconds": time.monotonic() - started,
            "configuration": {key: options.get(key) for key in ("matcher", "threads", "max_image_size", "max_features", "camera_model", "sequential_overlap")},
            "tools": {"colmap": _tool_version("colmap", ["-h"], run_dir)}, "input_count": len(accepted),
            "registered_images": selected["registered_images"], "registration_rate": selected["registered_images"] / len(accepted),
            "models": models, "selected_model": selected["path"],
            "registered_image_names": registered_image_names, "camera_centers": camera_centers,
            "point_reprojection_error": {"count": len(point_errors), "summary": summarize_reprojection_errors(point_errors),
                                          "units": "px", "source": "sparse_text/points3D.txt"},
            "sparse_cloud": {"path": "sparse.ply", **stats},
            "matcher": matcher, "threads": options["threads"], "warnings": (["COLMAP produziu modelos desconectados; somente o maior foi escolhido." ] if len(models) > 1 else [])}


def inspect_point_cloud(path: Path) -> dict:
    try:
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(str(path))
        points = __import__("numpy").asarray(cloud.points)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not __import__("numpy").isfinite(points).all():
            raise ValueError("a nuvem não contém coordenadas XYZ finitas")
        colors = __import__("numpy").asarray(cloud.colors)
        return {"points": int(len(points)), "has_colors": bool(len(colors) == len(points)),
                "bounds": [[float(x) for x in points.min(axis=0)], [float(x) for x in points.max(axis=0)]], "bytes": path.stat().st_size}
    except Exception as exc:
        raise ProjectError(f"Não foi possível reabrir/validar a nuvem {path.name}: {exc}") from exc


def export_standard_point_cloud(source: Path, output: Path) -> dict:
    """Exporta somente os atributos XYZ/RGB da nuvem para PLY de pontos interoperável."""
    import numpy as np
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(source))
    points = np.asarray(cloud.points)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ProjectError("A nuvem de origem está vazia ou contém coordenadas não finitas.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output), cloud, write_ascii=False):
        raise ProjectError("Open3D não conseguiu exportar o PLY padrão de pontos.")
    header = output.read_bytes().split(b"end_header", 1)[0].lower()
    if b"property list" in header:
        raise ProjectError("O PLY exportado ainda contém propriedades de lista incompatíveis com nuvem padrão.")
    stats = inspect_point_cloud(output)
    if stats["points"] != len(points) or stats["has_colors"] != (len(cloud.colors) == len(points)):
        raise ProjectError("A validação do PLY exportado diverge da nuvem de origem.")
    return stats


def process_point_cloud(source: Path, output: Path, *, bounds: dict[str, tuple[float, float]] | None = None,
                        voxel_size: float = 0, statistical_neighbors: int = 0, std_ratio: float = 2.0) -> dict:
    import numpy as np
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(source))
    points = np.asarray(cloud.points)
    if not len(points) or not np.isfinite(points).all():
        raise ProjectError("A nuvem de entrada está vazia ou contém valores não finitos.")
    original_points = len(points)
    if bounds:
        limits = np.asarray([bounds[key] for key in ("x", "y", "z")], dtype=float)
        if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ProjectError("Cada limite espacial deve ter valores finitos com mínimo menor que máximo.")
        box = o3d.geometry.AxisAlignedBoundingBox(min_bound=limits[:, 0], max_bound=limits[:, 1])
        cloud = cloud.crop(box)
        if not len(cloud.points):
            raise ProjectError("O recorte não contém pontos; ajuste os limites e tente novamente.")
    cropped_points = len(cloud.points)
    if voxel_size < 0 or not math.isfinite(voxel_size) or statistical_neighbors < 0 or std_ratio <= 0:
        raise ProjectError("Parâmetros de filtro inválidos.")
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size)
    if statistical_neighbors >= 3 and len(cloud.points) > statistical_neighbors:
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=statistical_neighbors, std_ratio=std_ratio)
    if not len(cloud.points):
        raise ProjectError("Os filtros removeram todos os pontos; diminua sua intensidade.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output), cloud, write_ascii=False):
        raise ProjectError("Open3D não conseguiu gravar a nuvem tratada.")
    reopened = inspect_point_cloud(output)
    return {"source": source.name, "output": output.name, "input_points": original_points,
            "cropped_points": cropped_points, "output_points": len(cloud.points), "has_colors": reopened["has_colors"],
            "bounds": reopened["bounds"], "voxel_size": voxel_size, "statistical_neighbors": statistical_neighbors}


def preview_point_cloud_crop(source: Path, bounds: dict | None, *, maximum: int = 5000) -> dict:
    """Calcula uma prévia determinística sem escrever ou alterar arquivos."""
    import numpy as np
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(source))
    points = np.asarray(cloud.points)
    if not len(points):
        raise ProjectError("A nuvem selecionada está vazia.")
    mask = np.ones(len(points), dtype=bool)
    if bounds:
        limits = np.asarray([bounds[axis] for axis in ("x", "y", "z")], dtype=float)
        if limits.shape != (3, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ProjectError("Cada limite espacial deve ter valores finitos com mínimo menor que máximo.")
        mask = np.all((points >= limits[:, 0]) & (points <= limits[:, 1]), axis=1)
    cropped = points[mask]
    if not len(cropped):
        rejected_ids = np.flatnonzero(~mask)
        excluded = np.sort(np.random.default_rng(43).choice(len(rejected_ids), min(maximum, len(rejected_ids)), replace=False))
        return {"input_points": len(points), "cropped_points": 0, "removed_points": len(points), "points": [], "colors": None,
                "sampled_points": 0, "removed_sample": points[rejected_ids[excluded]].tolist(), "empty": True}
    ids = np.flatnonzero(mask)
    sample = np.sort(np.random.default_rng(42).choice(len(cropped), min(maximum, len(cropped)), replace=False))
    rejected_ids = np.flatnonzero(~mask)
    excluded = np.sort(np.random.default_rng(43).choice(len(rejected_ids), min(maximum, len(rejected_ids)), replace=False))
    all_colors = np.asarray(cloud.colors)
    sampled_colors = all_colors[ids[sample]] if len(all_colors) == len(points) else None
    return {"input_points": len(points), "cropped_points": len(cropped), "removed_points": len(points) - len(cropped),
            "points": cropped[sample].tolist(), "colors": sampled_colors.tolist() if sampled_colors is not None else None,
            "sampled_points": len(sample), "removed_sample": points[rejected_ids[excluded]].tolist(), "empty": False}


def reconstruct_mesh(source: Path, output: Path, *, depth: int = 8, smoothing_iterations: int = 0,
                     color_distance: float | None = None, clean_components: bool = False,
                     minimum_component_faces: int = 0, target_faces: int = 0) -> dict:
    import numpy as np
    import open3d as o3d
    if not 5 <= depth <= 12 or not 0 <= smoothing_iterations <= 30:
        raise ProjectError("Profundidade Poisson deve ficar entre 5–12 e suavização entre 0–30 iterações.")
    cloud = o3d.io.read_point_cloud(str(source))
    if len(cloud.points) < 30:
        raise ProjectError("A nuvem tem menos de 30 pontos; não há suporte suficiente para gerar uma malha.")
    if not cloud.has_normals():
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(cloud.get_max_bound().max() - cloud.get_min_bound().min(), 1e-6) * 0.05, max_nn=30))
        cloud.orient_normals_consistent_tangent_plane(min(50, len(cloud.points) - 1))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    if not len(mesh.vertices) or not len(mesh.triangles):
        raise ProjectError("Poisson não produziu faces válidas para esta nuvem.")
    generated_faces = len(mesh.triangles)
    removed_component_faces = 0
    removed_invalid_faces = 0
    if clean_components:
        faces_before_clean = len(mesh.triangles)
        removed_component_faces, _remaining_faces = clean_mesh_components(mesh, minimum_component_faces)
        removed_invalid_faces = faces_before_clean - removed_component_faces - _remaining_faces
    if not len(mesh.triangles):
        raise ProjectError("A limpeza removeu todas as faces; reduza o limite ou desative a limpeza.")
    if target_faces > 0:
        if target_faces < 4:
            raise ProjectError("Simplificação precisa manter pelo menos quatro faces.")
        if target_faces < len(mesh.triangles):
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
            if not len(mesh.triangles):
                raise ProjectError("A simplificação não preservou faces.")
    density = np.asarray(densities)
    # Preserve all geometry unless the user explicitly requests smoothing.
    if smoothing_iterations:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smoothing_iterations)
    source_colors = np.asarray(cloud.colors)
    unsupported = 0
    unsupported_regions = 0
    if len(source_colors) == len(cloud.points):
        tree = o3d.geometry.KDTreeFlann(cloud)
        # Magenta is a visible sentinel for unsupported transfer, not observed color.
        colors = np.tile(np.array([[1.0, 0.0, 1.0]]), (len(mesh.vertices), 1))
        unsupported_mask = np.ones(len(mesh.vertices), dtype=bool)
        for index, point in enumerate(np.asarray(mesh.vertices)):
            count, ids, d2 = tree.search_knn_vector_3d(point, 1)
            if count and (color_distance is None or math.sqrt(d2[0]) <= color_distance):
                colors[index] = source_colors[ids[0]]
                unsupported_mask[index] = False
            else:
                unsupported += 1
        unsupported_regions = _count_mask_regions(mesh, unsupported_mask)
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output), mesh, write_ascii=False):
        raise ProjectError("Open3D não conseguiu exportar a malha PLY.")
    reopened = o3d.io.read_triangle_mesh(str(output))
    if not len(reopened.vertices) or not len(reopened.triangles):
        raise ProjectError("A malha exportada não pôde ser reaberta com vértices e faces.")
    return {"source": source.name, "output": output.name, "vertices": len(reopened.vertices),
            "generated_faces": generated_faces, "faces": len(reopened.triangles),
            "removed_component_faces": removed_component_faces,
            "removed_degenerate_or_duplicate_faces": removed_invalid_faces,
            "has_vertex_colors": reopened.has_vertex_colors(),
            "color_supported_vertices": max(0, len(reopened.vertices) - unsupported), "without_color_support": unsupported,
            "without_color_support_regions": unsupported_regions,
            "color_unavailable_policy": "magenta_marker", "color_unavailable_rgb": [1.0, 0.0, 1.0],
            "poisson_depth": depth, "smoothing_iterations": smoothing_iterations,
            "low_density_vertices": int((density < np.quantile(density, 0.05)).sum()), "bytes": output.stat().st_size}


class ReconstructionJobManager:
    """Fila única e persistente para subprocessos de reconstrução e processamento."""

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.RLock()
        self._events: dict[str, threading.Event] = {}
        self._processes: dict[str, subprocess.Popen | None] = {}
        self._running_project: str | None = None
        self._recover()
        self._worker = threading.Thread(target=self._loop, name="recon3d-reconstruction-worker", daemon=True)
        self._worker.start()

    def _jobs_path(self, project_id: str) -> Path:
        return project_root(self.workspace, project_id) / "jobs" / "reconstruction"

    def _recover(self) -> None:
        for path in self.workspace.glob("*/jobs/reconstruction/*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") in ACTIVE:
                    owner_pid = record.get("supervisor_pid")
                    if record.get("status") == "PENDING" and owner_pid:
                        try:
                            os.kill(int(owner_pid), 0)
                            continue
                        except (ProcessLookupError, ValueError):
                            pass
                        except PermissionError:
                            continue
                    root = path.parents[2]
                    lock_fd = os.open(root / ".reconstruction.lock", os.O_CREAT | os.O_RDWR, 0o600)
                    try:
                        try:
                            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            # A live supervisor owns this project; never recover its job.
                            continue
                        record.update(status="INTERRUPTED", stage="interrompido", finished_at=_now(),
                                      message="A execução foi interrompida quando o supervisor parou. Saídas parciais não são tratadas como concluídas.")
                        atomic_json(path, record)
                    finally:
                        try: fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        except OSError: pass
                        os.close(lock_fd)
            except (OSError, json.JSONDecodeError):
                continue

    def history(self, project_id: str, limit: int = 20) -> list[dict]:
        directory = self._jobs_path(project_id)
        records = []
        if directory.exists():
            for path in directory.glob("*.json"):
                try: records.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError): pass
        return sorted(records, key=lambda item: item.get("created_at", ""), reverse=True)[:limit]

    def latest(self, project_id: str) -> dict | None:
        return next(iter(self.history(project_id, 1)), None)

    def enqueue(self, project_id: str, stage: str, options: dict) -> str:
        if stage not in {"sparse", "dense", "process", "mesh"}:
            raise ProjectError("Etapa de reconstrução inválida.")
        root = project_root(self.workspace, project_id)
        with project_lock(root):
            ensure_reconstruction_idle(root)
            _, selection, accepted = _load_current_inputs(self.workspace, project_id, lock_held=True)
            if stage == "sparse":
                run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
                run_dir = root / "reconstructions" / run_id
                run_dir.mkdir(parents=True, exist_ok=False)
                run = {"schema_version": 1, "run_id": run_id, "project_id": project_id, "created_at": _now(),
                       "selection_revision": selection.get("revision"), "selection_manifest": selection.get("source_manifest"),
                       "accepted_images": len(accepted), "status": "RUNNING", "stages": {}, "threads": int(options.get("threads", 4))}
                _write_run(run_dir, run)
            else:
                pointer = root / "reconstructions" / "latest.json"
                requested_run = options.get("run_id")
                if requested_run:
                    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}-[0-9a-f]{8}", str(requested_run)):
                        raise ProjectError("Identificador de execução inválido.")
                    run_id = str(requested_run)
                elif pointer.is_file():
                    run_id = json.loads(pointer.read_text(encoding="utf-8"))["run_id"]
                else:
                    raise ProjectError("Execute a reconstrução esparsa antes desta etapa.")
                run_dir = root / "reconstructions" / run_id
                if not (run_dir / "run.json").is_file():
                    raise ProjectError("A execução selecionada não existe mais.")
                run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                if run.get("selection_revision") != selection.get("revision") or run.get("selection_manifest") != selection.get("source_manifest"):
                    raise ProjectError("A seleção mudou; gere uma nova reconstrução esparsa para atualizar os resultados.")
                if stage == "dense" and run.get("stages", {}).get("sparse", {}).get("status") != "SUCCESS":
                    raise ProjectError("A etapa esparsa precisa terminar com sucesso antes da densificação.")
                if stage in {"process", "mesh"} and not any(run.get("stages", {}).get(s, {}).get("status") == "SUCCESS" for s in ("dense", "sparse")):
                    raise ProjectError("É necessária uma nuvem esparsa ou densa concluída.")
            job_id = uuid.uuid4().hex
            directory = self._jobs_path(project_id)
            directory.mkdir(parents=True, exist_ok=True)
            if any(item.get("status") in ACTIVE for item in self.history(project_id, 1000)):
                raise ProjectBusyError("Já há uma etapa de reconstrução ativa neste projeto.")
            if any(json.loads(path.read_text(encoding="utf-8")).get("status") in ACTIVE
                   for path in (root / "jobs").glob("*.json")):
                raise ProjectBusyError("Há uma importação ativa neste projeto.")
            record = {"schema_version": 1, "job_id": job_id, "project_id": project_id, "run_id": run_id,
                      "stage": stage, "status": "PENDING", "message": "Aguardando o worker local.",
                      "progress": 0.0, "options": options, "created_at": _now(), "updated_at": _now(),
                      "finished_at": None, "error": None, "supervisor_pid": os.getpid()}
            atomic_json(directory / f"{job_id}.json", record)
            event = threading.Event()
            with self._lock:
                self._events[job_id] = event
                self._queue.put({"record": record, "run_dir": run_dir, "selection": selection,
                                 "accepted": accepted, "event": event})
            return job_id

    def cancel(self, project_id: str, job_id: str) -> bool:
        with self._lock:
            event = self._events.get(job_id)
            if not event:
                return False
            event.set()
            process = self._processes.get(job_id)
            if process and process.poll() is None:
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass
            record = self._read_job(project_id, job_id)
            record.update(status="CANCEL_REQUESTED", updated_at=_now(), message="Cancelamento solicitado; subprocesso será encerrado.")
            self._write_job(project_id, record)
            return True

    def _job_file(self, project_id: str, job_id: str) -> Path:
        return self._jobs_path(project_id) / f"{job_id}.json"

    def _read_job(self, project_id: str, job_id: str) -> dict:
        return json.loads(self._job_file(project_id, job_id).read_text(encoding="utf-8"))

    def _write_job(self, project_id: str, record: dict) -> None:
        record["updated_at"] = _now()
        atomic_json(self._job_file(project_id, record["job_id"]), record)

    def _loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                return
            record, run_dir, event = task["record"], task["run_dir"], task["event"]
            project_id, job_id, stage = record["project_id"], record["job_id"], record["stage"]
            status, error = "FAILED", None
            result, attempt = None, None
            stage_started = time.monotonic()
            try:
                root = project_root(self.workspace, project_id)
                lock_path = root / ".reconstruction.lock"
                with project_lock(root):
                    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        os.close(lock_fd)
                        raise ProjectBusyError("Outra etapa de reconstrução está ativa neste projeto.") from exc
                try:
                    record.update(status="RUNNING", started_at=_now(), message="Executando no worker local.")
                    self._write_job(project_id, record)
                    with self._lock: self._running_project = project_id
                    hook = lambda process: self._processes.__setitem__(job_id, process)
                    progress = lambda message, fraction: self._progress(project_id, job_id, message, fraction)
                    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    self._ensure_selection_current(root, run)
                    previous_stage = run.get("stages", {}).get(stage, {})
                    attempt = int(previous_stage.get("attempts", 0)) + 1
                    stage_started = time.monotonic()
                    if stage == "sparse":
                        result = _do_sparse(root, run_dir, task["selection"], task["accepted"], record["options"], event.is_set, hook, progress)
                    elif stage == "dense":
                        result = self._do_dense(run_dir, record["options"], event.is_set, hook, progress, attempt)
                    elif stage == "process":
                        result = self._do_process(run_dir, record["options"], event.is_set, hook)
                    else:
                        result = self._do_mesh(run_dir, record["options"], event.is_set, hook)
                    with self._lock:
                        if event.is_set():
                            raise ProjectError("Operação cancelada antes da publicação do resultado.")
                        result.setdefault("duration_seconds", time.monotonic() - stage_started)
                        self._ensure_selection_current(root, run)
                        result.setdefault("artifact_id", uuid.uuid4().hex)
                        result["selection_revision"] = run.get("selection_revision")
                        result["selection_manifest"] = run.get("selection_manifest")
                        result["parameters"] = dict(record.get("options", {}))
                        result["run_id"] = run_dir.name
                        if previous_stage:
                            history = list(previous_stage.get("history", []))
                            history.append({key: value for key, value in previous_stage.items() if key != "history"})
                        else:
                            history = []
                        result["attempts"] = attempt
                        if history:
                            result["history"] = history
                        run.setdefault("stages", {})[stage] = result
                        _mark_derived_stale(run, stage)
                        run["updated_at"] = _now()
                        run["status"] = "SUCCESS"
                        run["units"] = "unidades arbitrárias; escala de referência desconhecida"
                        if stage == "process":
                            atomic_json(run_dir / "processed" / f"v{result['version']:03d}" / "processing.json", result)
                        elif stage == "mesh":
                            atomic_json(run_dir / "mesh" / f"malha-v{result['version']:03d}.json", result)
                        _write_run(run_dir, run)
                        if stage == "sparse":
                            atomic_json(root / "reconstructions" / "latest.json", {"run_id": run_dir.name, "updated_at": _now()})
                        record.update(progress=1.0, result=result, message="Etapa concluída e artefatos validados.")
                        self._events.pop(job_id, None)
                        status = "SUCCESS"
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
            except Exception as exc:
                error = str(exc)
                committed = False
                try:
                    stored = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    committed = bool(result and stored.get("stages", {}).get(stage, {}).get("artifact_id") == result.get("artifact_id"))
                except (OSError, json.JSONDecodeError):
                    pass
                if committed:
                    pass
                elif stage == "dense" and attempt is not None:
                    shutil.rmtree(run_dir / "dense" / f"v{attempt:03d}", ignore_errors=True)
                elif stage == "process" and result and result.get("version"):
                    shutil.rmtree(run_dir / "processed" / f"v{int(result['version']):03d}", ignore_errors=True)
                elif stage == "mesh" and result and result.get("version"):
                    (run_dir / "mesh" / f"malha-v{int(result['version']):03d}.ply").unlink(missing_ok=True)
                    (run_dir / "mesh" / f"malha-v{int(result['version']):03d}.json").unlink(missing_ok=True)
                try:
                    run_path = run_dir / "run.json"
                    if run_path.exists():
                        run = json.loads(run_path.read_text(encoding="utf-8"))
                        stages = run.setdefault("stages", {})
                        previous = stages.get(stage, {})
                        failure = {"status": "CANCELLED" if event.is_set() else "FAILED", "error": error,
                                   "finished_at": _now(), "duration_seconds": time.monotonic() - stage_started,
                                   "attempts": int(previous.get("attempts", 0)) + 1}
                        if previous.get("status") == "SUCCESS":
                            # Last good artifact remains current and downloadable; expose failed retry separately.
                            previous["last_attempt"] = failure
                        else:
                            history = list(previous.get("history", []))
                            if history: failure["history"] = history
                            stages[stage] = failure
                        run["status"] = "PARTIAL" if any(x.get("status") == "SUCCESS" for x in run["stages"].values()) else "FAILED"
                        run["updated_at"] = _now()
                        _write_run(run_dir, run)
                except (OSError, json.JSONDecodeError): pass
                status = "CANCELLED" if event.is_set() else "FAILED"
            finally:
                record.update(status=status, error=error, finished_at=_now(), message=error or record.get("message"))
                self._write_job(project_id, record)
                with self._lock:
                    self._events.pop(job_id, None)
                    self._processes.pop(job_id, None)
                    self._running_project = None
                self._queue.task_done()

    def _progress(self, project_id: str, job_id: str, message: str, fraction: float) -> None:
        record = self._read_job(project_id, job_id)
        record.update(message=message, progress=fraction)
        self._write_job(project_id, record)

    @staticmethod
    def _ensure_selection_current(root: Path, run: dict) -> None:
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            selection = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError("Não foi possível confirmar o estado atual das imagens selecionadas.") from exc
        if (selection.get("revision") != run.get("selection_revision")
                or selection.get("source_manifest") != run.get("selection_manifest")
                or selection.get("source_manifest") != inventory_signature(manifest.get("inputs", {}).get("images", []))):
            raise ProjectError("A seleção ou as imagens mudaram durante a operação. O resultado foi preservado, mas marcado como desatualizado.")

    def _do_dense(self, run_dir: Path, options: dict, cancelled, hook, progress, attempt: int) -> dict:
        colmap, interface, densify = shutil.which("colmap"), shutil.which("InterfaceCOLMAP"), shutil.which("DensifyPointCloud")
        if not colmap or not interface or not densify:
            raise ProjectError("A densificação CPU requer COLMAP e OpenMVS oficial pré-compilado. Consulte o diagnóstico do ambiente.")
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        model_dir = run_dir / "sparse_models" / str(run["stages"]["sparse"]["selected_model"])
        if not model_dir.is_dir():
            raise ProjectError("O modelo esparso desta execução não está disponível.")
        dense_dir = run_dir / "dense" / f"v{attempt:03d}"
        dense_dir.mkdir(parents=True, exist_ok=False)
        threads = max(1, min(16, int(options.get("threads", 4))))
        max_resolution = max(640, min(2400, int(options.get("max_resolution", 1200))))
        log_prefix = f"dense-v{attempt:03d}"
        started = time.monotonic()
        progress("Preparando imagens e poses para OpenMVS", 0.15)
        _run_command([colmap, "image_undistorter", "--image_path", str(run_dir / "inputs"), "--input_path", str(model_dir),
                      "--output_path", str(dense_dir / "undistorted"), "--output_type", "COLMAP", "--max_image_size", str(max_resolution)],
                     cwd=run_dir, log_path=run_dir / "logs" / f"{log_prefix}-undistorter.log", cancelled=cancelled, process_hook=hook)
        progress("Convertendo o modelo para OpenMVS", 0.35)
        _run_command([interface, "-i", str(dense_dir / "undistorted"), "-o", str(dense_dir / "scene.mvs"),
                      "--image-folder", str(run_dir / "inputs"), "--max-threads", str(threads)], cwd=run_dir,
                     log_path=run_dir / "logs" / f"{log_prefix}-interface-colmap.log", cancelled=cancelled, process_hook=hook)
        progress("Estimando profundidade e fundindo vistas em CPU", 0.52)
        _run_command([densify, str(dense_dir / "scene.mvs"), "-o", str(dense_dir / "dense.mvs"),
                      "--max-threads", str(threads), "--resolution-level", str(options.get("resolution_level", 2)),
                      "--max-resolution", str(max_resolution), "--min-resolution", str(min(800, max_resolution)),
                      "--number-views", str(max(2, min(8, int(options.get("number_views", 3))))),
                      "--iters", "1", "--geometric-iters", "0", "--sub-resolution-levels", "1", "--tower-mode", "0", "--estimate-roi", "0"],
                     cwd=dense_dir, log_path=run_dir / "logs" / f"{log_prefix}-densify-point-cloud.log", cancelled=cancelled, process_hook=hook)
        candidates = [dense_dir / "dense.ply", dense_dir / "scene_dense.ply", dense_dir / "dense_dense.ply"]
        ply = next((path for path in candidates if path.is_file() and path.stat().st_size > 0), None)
        if ply is None:
            raise ProjectError("OpenMVS terminou sem produzir a nuvem PLY esperada; os logs foram preservados.")
        raw_stats = inspect_point_cloud(ply)
        export_ply = dense_dir / "dense-export.ply"
        stats = export_standard_point_cloud(ply, export_ply)
        if stats["points"] < 1:
            raise ProjectError("OpenMVS produziu uma nuvem vazia.")
        progress("Validando a nuvem densa", 0.9)
        return {"status": "SUCCESS", "finished_at": _now(), "backend": "OpenMVS v2.4.0 CPU", "threads": threads,
                "resolution": max_resolution, "dense_cloud": {"path": str(export_ply.relative_to(run_dir)), "backend_output": str(ply.relative_to(run_dir)), **stats},
                "raw_dense_cloud": raw_stats,
                "duration_seconds": time.monotonic() - started,
                "configuration": {"threads": threads, "max_resolution": max_resolution, "resolution_level": options.get("resolution_level", 2), "number_views": options.get("number_views", 3)},
                "tools": {"colmap": _tool_version("colmap", ["-h"], run_dir),
                          "interface_colmap": _tool_version("InterfaceCOLMAP", ["--help"], run_dir),
                          "densify_point_cloud": _tool_version("DensifyPointCloud", ["--help"], run_dir)},
                "warnings": ["Escala e referencial são desconhecidos.", "Contagem de pontos não comprova precisão geométrica."]}

    def _do_process(self, run_dir: Path, options: dict, cancelled, hook) -> dict:
        started = time.monotonic()
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        source_mode = options.get("source", "dense")
        source_stage = run.get("stages", {}).get(source_mode, {})
        source_info = source_stage.get("dense_cloud" if source_mode == "dense" else "sparse_cloud", {})
        source_rel = source_info.get("path")
        if not source_rel:
            raise ProjectError("Não existe nuvem concluída para tratar.")
        source = run_dir / source_rel
        processed_dir = run_dir / "processed"
        processed_dir.mkdir(exist_ok=True)
        version = max([int(p.name[1:]) for p in processed_dir.glob("v[0-9]*") if p.name[1:].isdigit()] or [0]) + 1
        target_dir = processed_dir / f"v{version:03d}"
        target_dir.mkdir()
        bounds = options.get("bounds") if options.get("crop_enabled") else None
        bounds = {axis: tuple(map(float, pair)) for axis, pair in bounds.items()} if bounds else None
        try:
            result = _run_geometry_worker("process", run_dir, {"source": str(source), "output": str(target_dir / "treated.ply"),
                                      "bounds": bounds, "voxel_size": float(options.get("voxel_size", 0)),
                                      "statistical_neighbors": int(options.get("statistical_neighbors", 0)),
                                      "std_ratio": float(options.get("std_ratio", 2.0))}, cancelled=cancelled, hook=hook)
        except Exception:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise
        result.update(status="SUCCESS", source_path=source_rel, version=version, created_at=_now(),
                      duration_seconds=time.monotonic() - started, source_artifact_id=source_stage.get("artifact_id"),
                      source_stage=source_mode)
        atomic_json(target_dir / "processing.json", result)
        return result

    def _do_mesh(self, run_dir: Path, options: dict, cancelled, hook) -> dict:
        started = time.monotonic()
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        source_mode = options.get("source", "processed")
        processed = sorted((run_dir / "processed").glob("v*/treated.ply"))
        if source_mode == "processed" and processed:
            requested_version = options.get("processed_version")
            source = next((path for path in processed if path.parent.name == f"v{int(requested_version):03d}"), processed[-1])
            source_stage = json.loads((source.parent / "processing.json").read_text(encoding="utf-8"))
        elif source_mode == "dense":
            source_stage = run.get("stages", {}).get("dense", {})
            source = run_dir / source_stage.get("dense_cloud", {}).get("path", "")
        elif source_mode == "sparse":
            source_stage = run.get("stages", {}).get("sparse", {})
            source = run_dir / source_stage.get("sparse_cloud", {}).get("path", "")
        else:
            raise ProjectError("A nuvem tratada selecionada ainda não está disponível.")
        if not source.is_file():
            raise ProjectError("Não existe nuvem de pontos para reconstruir a malha.")
        mesh_dir = run_dir / "mesh"
        mesh_dir.mkdir(exist_ok=True)
        version = max([int(path.stem.split("-v")[-1]) for path in mesh_dir.glob("malha-v*.ply") if path.stem.split("-v")[-1].isdigit()] or [0]) + 1
        target = mesh_dir / f"malha-v{version:03d}.ply"
        try:
            result = _run_geometry_worker("mesh", run_dir, {"source": str(source), "output": str(target),
                                      "depth": int(options.get("depth", 8)), "smoothing_iterations": int(options.get("smoothing_iterations", 0)),
                                      "color_distance": options.get("color_distance"),
                                      "clean_components": bool(options.get("clean_components", False)),
                                      "minimum_component_faces": int(options.get("minimum_component_faces", 0)),
                                      "target_faces": int(options.get("target_faces", 0))}, cancelled=cancelled, hook=hook)
        except Exception:
            target.unlink(missing_ok=True)
            (mesh_dir / f"malha-v{version:03d}.json").unlink(missing_ok=True)
            raise
        result.update(status="SUCCESS", source_path=str(source.relative_to(run_dir)), version=version, created_at=_now(),
                      duration_seconds=time.monotonic() - started, source_artifact_id=source_stage.get("artifact_id"),
                      source_stage=source_mode, processed_version=source_stage.get("version") if source_mode == "processed" else None)
        atomic_json(mesh_dir / f"malha-v{version:03d}.json", result)
        return result


_MANAGERS: dict[str, ReconstructionJobManager] = {}
_MANAGERS_LOCK = threading.Lock()


def get_reconstruction_manager(workspace: Path) -> ReconstructionJobManager:
    key = str(workspace.resolve())
    with _MANAGERS_LOCK:
        if key not in _MANAGERS:
            _MANAGERS[key] = ReconstructionJobManager(workspace)
        return _MANAGERS[key]
