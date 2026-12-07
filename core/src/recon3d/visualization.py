"""Visual previews derived from persisted reconstruction artifacts."""

from __future__ import annotations

import math
import sqlite3
import statistics
from pathlib import Path


class MeshPreviewError(ValueError):
    """The complete mesh cannot be represented safely as a preview."""


def map_registered_cameras(
    input_records: list[dict],
    camera_records: list[dict],
    registered_image_names: list[str] | None = None,
) -> list[dict]:
    """Join actual COLMAP image names to immutable copied-input records.

    Registration and a valid camera center are separate facts. If the model's
    image-name list is absent, an absent camera center leaves the state unknown.
    Camera records that cannot be joined remain visible with an unknown source.
    """
    by_name = {record.get("name"): record for record in input_records if record.get("name")}
    cameras = {record.get("image"): record for record in camera_records if record.get("image")}
    registered_names = set(registered_image_names) if registered_image_names is not None else None
    result = []
    for name, source in by_name.items():
        camera = cameras.get(name)
        xyz = camera.get("xyz") if camera else None
        valid_xyz = (isinstance(xyz, (list, tuple)) and len(xyz) == 3
                     and all(isinstance(value, (int, float)) and math.isfinite(value) for value in xyz))
        if registered_names is not None:
            registered = name in registered_names
        elif valid_xyz:
            registered = True
        else:
            registered = None
        result.append({"name": name, "source_path": source.get("source_path"),
                       "image_id": source.get("image_id"), "registered": registered,
                       "camera_xyz": list(xyz) if valid_xyz else None})
    for name, camera in cameras.items():
        if name not in by_name and (registered_names is None or name in registered_names):
            xyz = camera.get("xyz")
            valid_xyz = (isinstance(xyz, (list, tuple)) and len(xyz) == 3
                         and all(isinstance(value, (int, float)) and math.isfinite(value) for value in xyz))
            result.append({"name": name, "source_path": None, "image_id": None,
                           "registered": True, "camera_xyz": list(xyz) if valid_xyz else None})
    if registered_names is not None:
        present = {item["name"] for item in result}
        for name in sorted(registered_names):
            if name not in present:
                result.append({"name": name, "source_path": None, "image_id": None,
                               "registered": True, "camera_xyz": None})
    return result


def read_colmap_registered_image_names(images_text_path: str | Path) -> list[str] | None:
    """Read registered image names from COLMAP images.txt independently of poses."""
    try:
        lines = Path(images_text_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    names: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("#"):
            index += 1
            continue
        fields = line.split()
        if fields and fields[0].isdigit():
            if len(fields) < 10:
                return None
            try:
                [float(value) for value in fields[1:8]]
                int(fields[8])
            except ValueError:
                return None
            image_name = " ".join(fields[9:])
            if not image_name:
                return None
            names.append(image_name)
            index += 2  # the next line contains 2D observations, possibly empty
        else:
            index += 1
    return names or None


def read_colmap_model_observation_counts(images_text_path: str | Path) -> dict[str, dict] | None:
    """Count 2D observations and their 3D-track links from COLMAP images.txt."""
    try:
        lines = Path(images_text_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    observations: dict[str, dict] = {}
    index = 0
    while index < len(lines):
        header = lines[index].strip()
        index += 1
        if not header or header.startswith("#"):
            continue
        fields = header.split(maxsplit=9)
        if len(fields) < 10:
            return None
        try:
            image_id = int(fields[0])
            pose = [float(value) for value in fields[1:8]]
            camera_id = int(fields[8])
        except ValueError:
            return None
        if not all(math.isfinite(value) for value in pose) or index >= len(lines):
            return None
        values = lines[index].split()
        index += 1
        if len(values) % 3:
            return None
        linked = 0
        for start in range(0, len(values), 3):
            try:
                x, y = float(values[start]), float(values[start + 1])
                point3d_id = int(values[start + 2])
            except ValueError:
                return None
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            linked += point3d_id != -1
        name = fields[9]
        observations[name] = {"image_id": image_id, "camera_id": camera_id,
                              "observations_2d": len(values) // 3,
                              "observations_linked_to_3d": linked}
    return observations


def read_colmap_point_reprojection_errors(points_text_path: str | Path) -> list[float]:
    """Read COLMAP points3D.txt ERROR values (pixel reprojection error per 3D point)."""
    values = []
    try:
        lines = Path(points_text_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8:
            continue
        try:
            value = float(fields[7])
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            values.append(value)
    return values


def summarize_reprojection_errors(values: list[float]) -> dict:
    """Summarize a point-level reprojection error distribution in pixels."""
    clean = sorted(value for value in values if math.isfinite(value) and value >= 0)
    if not clean:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    p95 = clean[max(0, math.ceil(0.95 * len(clean)) - 1)]
    return {"count": len(clean), "mean": statistics.fmean(clean),
            "median": statistics.median(clean), "p95": p95}


def threshold_display_lines(selection: dict, entries: list[dict], proposal: dict | None = None) -> dict:
    """Resolve persisted cutoffs or reproduce the core's global legacy median."""
    grouped: dict[str, list[float]] = {}
    for entry in entries:
        score = entry.get("score")
        if entry.get("current", True) and isinstance(score, (int, float)) and math.isfinite(score):
            grouped.setdefault(str(entry.get("session") or "padrão"), []).append(float(score))

    def resolve(parameters: dict | None) -> tuple[list[dict], bool]:
        if not parameters or parameters.get("mode") in {None, "none"}:
            return [], False
        mode = parameters.get("mode")
        stored = parameters.get("per_session")
        if isinstance(stored, dict) and stored:
            values = {str(group): value for group, value in stored.items() if not grouped or str(group) in grouped
                      if isinstance(value, (int, float)) and math.isfinite(value)}
            incomplete = len(values) != len(stored) or bool(set(grouped) - set(values)) or bool(set(stored) - set(grouped))
        elif mode == "absolute_threshold" and isinstance(parameters.get("value"), (int, float)):
            value = float(parameters["value"])
            values = {group: value for group in grouped} or {"padrão": value}
            incomplete = False
        elif mode == "relative_threshold" and isinstance(parameters.get("value"), (int, float)):
            multiplier = float(parameters["value"])
            all_scores = [score for scores in grouped.values() for score in scores]
            values = ({", ".join(sorted(grouped)): statistics.median(all_scores) * multiplier}
                      if all_scores else {})
            incomplete = not bool(values)
        else:
            return [], True
        label = ("relativo à mediana global" if mode == "relative_threshold" and not stored
                 else ("relativo à mediana" if mode == "relative_threshold" else "absoluto"))
        merged: dict[float, list[str]] = {}
        for group, value in values.items():
            if math.isfinite(value):
                merged.setdefault(float(value), []).append(group)
        lines = [{"group": ", ".join(sorted(groups)), "value": value, "rule": label}
                 for value, groups in sorted(merged.items())]
        return lines, incomplete

    confirmed, confirmed_incomplete = resolve(selection.get("threshold"))
    proposed_parameters = proposal.get("parameters") if proposal else None
    proposed, proposed_incomplete = resolve(proposed_parameters)
    return {"confirmed": confirmed, "proposed": proposed,
            "confirmed_incomplete": confirmed_incomplete,
            "proposed_incomplete": proposed_incomplete}


COLMAP_MAX_IMAGE_ID = 2_147_483_647


def list_verified_match_pairs(database_path: str | Path) -> list[dict]:
    """List actual COLMAP geometrically verified image pairs from two_view_geometries."""
    uri = f"file:{Path(database_path).resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        images = dict(connection.execute("SELECT image_id, name FROM images"))
        rows = connection.execute(
            "SELECT pair_id, rows, cols, config FROM two_view_geometries WHERE rows > 0 AND cols = 2"
        ).fetchall()
        result = []
        for pair_id, count, _cols, config in rows:
            image_id1, image_id2 = divmod(pair_id, COLMAP_MAX_IMAGE_ID)
            if image_id1 in images and image_id2 in images:
                result.append({"image_1": images[image_id1], "image_2": images[image_id2],
                               "verified_matches": int(count), "config": int(config)})
    return sorted(result, key=lambda pair: (-pair["verified_matches"], pair["image_1"], pair["image_2"]))


def render_verified_match_pair(
    database_path: str | Path,
    image_directory: str | Path,
    image_name_1: str,
    image_name_2: str,
    maximum_displayed_matches: int = 100,
):
    """Render a deterministic sample of COLMAP's two-view verified matches on source images."""
    import numpy as np
    from PIL import Image, ImageDraw

    if maximum_displayed_matches < 1:
        raise ValueError("A amostra precisa conter ao menos uma correspondência.")
    uri = f"file:{Path(database_path).resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        image_rows = connection.execute(
            "SELECT image_id, name FROM images WHERE name IN (?, ?)",
            (image_name_1, image_name_2),
        ).fetchall()
        by_name = {name: image_id for image_id, name in image_rows}
        if image_name_1 not in by_name or image_name_2 not in by_name:
            raise ValueError("Um dos nomes de imagem não existe no banco COLMAP.")
        id1, id2 = by_name[image_name_1], by_name[image_name_2]
        if id1 > id2:
            id1, id2 = id2, id1
            image_name_1, image_name_2 = image_name_2, image_name_1
        pair_id = id1 * COLMAP_MAX_IMAGE_ID + id2
        verified = connection.execute(
            "SELECT rows, cols, data, config FROM two_view_geometries WHERE pair_id=?",
            (pair_id,),
        ).fetchone()
        if not verified:
            raise ValueError("Não há pares com geometria verificada para essas imagens.")
        match_count, cols, match_blob, config = verified
        raw = connection.execute("SELECT rows FROM matches WHERE pair_id=?", (pair_id,)).fetchone()
        keypoint_rows = {}
        for image_id in (id1, id2):
            item = connection.execute(
                "SELECT rows, cols, data FROM keypoints WHERE image_id=?", (image_id,)
            ).fetchone()
            if not item or item[2] is None:
                raise ValueError("Keypoints não disponíveis para esse par.")
            row_count, column_count, blob = item
            points = np.frombuffer(blob, dtype="<f4")
            if len(points) != row_count * column_count or column_count < 2:
                raise ValueError("Formato de keypoints COLMAP inválido.")
            keypoint_rows[image_id] = points.reshape(row_count, column_count)[:, :2].copy()
    if cols != 2 or match_blob is None or len(match_blob) != match_count * 2 * 4:
        raise ValueError("Formato das correspondências geométricas COLMAP inválido.")
    matches = np.frombuffer(match_blob, dtype="<u4").reshape(match_count, 2)
    points1, points2 = keypoint_rows[id1], keypoint_rows[id2]
    if matches.size and (matches[:, 0].max() >= len(points1) or matches[:, 1].max() >= len(points2)):
        raise ValueError("Índices de keypoint fora dos limites do modelo COLMAP.")

    root = Path(image_directory).resolve()
    paths = []
    for name in (image_name_1, image_name_2):
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError("Imagem original do par indisponível dentro da pasta da execução.")
        paths.append(path)
    source_images = [Image.open(path).convert("RGB") for path in paths]
    maximum_width = 720
    resized = []
    for image in source_images:
        scale = min(1.0, maximum_width / image.width)
        resized.append(image.resize((round(image.width * scale), round(image.height * scale))))
    gutter, header = 28, 38
    pane_width = max(image.width for image in resized)
    pane_height = max(image.height for image in resized)
    canvas = Image.new("RGB", (pane_width * 2 + gutter, pane_height + header), "white")
    canvas.paste(resized[0], (0, header))
    canvas.paste(resized[1], (pane_width + gutter, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), image_name_1, fill=(22, 50, 80))
    draw.text((pane_width + gutter + 8, 10), image_name_2, fill=(22, 50, 80))
    stride = max(1, math.ceil(len(matches) / maximum_displayed_matches))
    selected = matches[::stride][:maximum_displayed_matches]
    scale1 = resized[0].width / source_images[0].width
    scale2 = resized[1].width / source_images[1].width
    for index, (feature1, feature2) in enumerate(selected):
        x1, y1 = points1[int(feature1), :2] * scale1
        x2, y2 = points2[int(feature2), :2] * scale2
        start = (int(x1), int(y1 + header))
        end = (int(x2 + pane_width + gutter), int(y2 + header))
        color = (30 + (index * 29) % 180, 80 + (index * 47) % 150, 170)
        draw.line((start, end), fill=color, width=1)
        draw.ellipse((start[0] - 3, start[1] - 3, start[0] + 3, start[1] + 3), fill=color)
        draw.ellipse((end[0] - 3, end[1] - 3, end[0] + 3, end[1] + 3), fill=color)
    return canvas, {"image_1": image_name_1, "image_2": image_name_2,
                    "verified_matches": int(match_count), "raw_matches": int(raw[0]) if raw else None,
                    "displayed_matches": len(selected), "config": int(config),
                    "keypoint_columns": [int(keypoint_rows[id1].shape[1]), int(keypoint_rows[id2].shape[1])],
                    "keypoint_counts": [len(points1), len(points2)]}


def simplify_mesh_preview(path: str | Path, maximum_faces: int = 10_000) -> dict:
    """Return a deterministic connected QEM mesh preview without editing the PLY.

    Open3D's quadric-error decimator preserves the input mesh connectivity; it
    may smooth away small structures and does not promise topology preservation.
    Failure is explicit: callers should leave the complete file downloadable.
    """
    import numpy as np
    import open3d as o3d

    if maximum_faces < 4:
        raise MeshPreviewError("O limite da prévia precisa ser de pelo menos 4 faces.")
    mesh_path = Path(path)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=False)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or triangles.ndim != 2 or triangles.shape[1:] != (3,):
        raise MeshPreviewError("O arquivo não contém vértices e faces triangulares válidos.")
    if not len(vertices) or not len(triangles):
        raise MeshPreviewError("A malha está vazia; o arquivo integral permanece disponível.")
    if not np.isfinite(vertices).all():
        raise MeshPreviewError("A malha contém coordenadas não finitas; prévia simplificada indisponível.")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise MeshPreviewError("A malha contém índices de face inválidos.")

    total_faces = len(triangles)
    simplified = mesh
    if total_faces > maximum_faces:
        try:
            simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=maximum_faces)
        except TypeError:
            simplified = mesh.simplify_quadric_decimation(maximum_faces)
        except Exception as exc:
            raise MeshPreviewError(f"Falha na simplificação QEM: {exc}") from exc
    out_vertices = np.asarray(simplified.vertices)
    out_triangles = np.asarray(simplified.triangles)
    if not len(out_vertices) or not len(out_triangles):
        raise MeshPreviewError("A simplificação não produziu uma malha utilizável.")
    if not np.isfinite(out_vertices).all():
        raise MeshPreviewError("A prévia simplificada contém coordenadas não finitas.")

    colors = np.asarray(simplified.vertex_colors)
    has_colors = colors.shape == out_vertices.shape and np.isfinite(colors).all()
    color_values = None
    if has_colors:
        colors = np.clip(colors, 0.0, 1.0)
        color_values = [f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})" for c in colors]
    return {
        "vertices": out_vertices.tolist(), "triangles": out_triangles.tolist(),
        "colors": color_values, "has_vertex_colors": bool(has_colors),
        "total_faces": int(total_faces), "displayed_faces": int(len(out_triangles)),
        "simplified": bool(len(out_triangles) < total_faces),
        "method": "decimação quadric-error (QEM)" if len(out_triangles) < total_faces else "malha integral (abaixo do limite)",
    }
