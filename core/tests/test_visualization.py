from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from recon3d.visualization import (
    MeshPreviewError,
    list_verified_match_pairs,
    map_registered_cameras,
    read_colmap_model_observation_counts,
    read_colmap_point_reprojection_errors,
    read_colmap_registered_image_names,
    render_verified_match_pair,
    simplify_mesh_preview,
    summarize_reprojection_errors,
    threshold_display_lines,
)


def test_registered_cameras_map_real_names_and_keep_unknown_causes_unknown():
    inputs = [
        {"name": "image_1.png", "source_path": "inputs/a.jpg", "image_id": "a"},
        {"name": "image_2.png", "source_path": "inputs/b.jpg", "image_id": "b"},
    ]
    model_a = [{"image": "image_1.png", "xyz": [1.0, 2.0, 3.0]}]
    model_b = [{"image": "image_2.png", "xyz": [4.0, 5.0, 6.0]}]

    first = map_registered_cameras(inputs, model_a)
    second = map_registered_cameras(inputs, model_b)
    legacy = map_registered_cameras([], model_a)

    assert first[0] == {"name": "image_1.png", "source_path": "inputs/a.jpg", "image_id": "a", "registered": True, "camera_xyz": [1.0, 2.0, 3.0]}
    assert first[1]["registered"] is None and first[1]["camera_xyz"] is None
    assert second[0]["registered"] is None and second[1]["registered"] is True
    assert legacy[0]["source_path"] is None and legacy[0]["registered"] is True

    exact = map_registered_cameras(inputs, [], ["image_1.png"])
    assert exact[0]["registered"] is True and exact[0]["camera_xyz"] is None
    assert exact[1]["registered"] is False
    malformed = map_registered_cameras(inputs, [{"image": "image_1.png", "xyz": [float("nan"), 2, 3]}])
    assert malformed[0]["registered"] is None and malformed[0]["camera_xyz"] is None


def test_colmap_registered_names_are_parsed_independently_of_camera_centers(tmp_path):
    path = tmp_path / "images.txt"
    path.write_text(
        "# Image list\n"
        "1 1 0 0 0 0 0 0 1 image_a.png\n"
        "10.0 20.0 -1 -1\n"
        "2 1 0 0 0 0 0 0 1 image_b.png\n\n",
        encoding="utf-8",
    )
    assert read_colmap_registered_image_names(path) == ["image_a.png", "image_b.png"]
    assert read_colmap_registered_image_names(tmp_path / "missing.txt") is None


def test_colmap_model_observations_distinguish_2d_from_3d_track_links(tmp_path):
    path = tmp_path / "images.txt"
    path.write_text(
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n"
        "1 1 0 0 0 0 0 0 1 a.png\n"
        "10 20 7 30 40 -1\n"
        "2 1 0 0 0 0 0 0 1 b.png\n"
        "1 2 7\n"
        "3 1 0 0 0 0 0 0 1 no-observations.png\n\n",
        encoding="utf-8",
    )
    counts = read_colmap_model_observation_counts(path)
    assert counts["a.png"]["observations_2d"] == 2
    assert counts["a.png"]["observations_linked_to_3d"] == 1
    assert counts["b.png"]["observations_linked_to_3d"] == 1
    assert counts["no-observations.png"]["observations_2d"] == 0
    assert read_colmap_model_observation_counts(tmp_path / "missing.txt") is None
    path.write_text("1 1 0 0 0 0 0 0 1 a.png\n10 20", encoding="utf-8")
    assert read_colmap_model_observation_counts(path) is None


def test_colmap_point_reprojection_error_statistics_are_explicit_and_stable(tmp_path):
    path = tmp_path / "points3D.txt"
    path.write_text(
        "# POINT3D_ID X Y Z R G B ERROR TRACK[]\n"
        "1 0 0 0 0 0 0 0.1 1 0\n"
        "2 0 0 0 0 0 0 0.2 1 1\n"
        "3 0 0 0 0 0 0 0.9 1 2\n"
        "4 0 0 0 0 0 0 nan 1 3\n",
        encoding="utf-8",
    )
    values = read_colmap_point_reprojection_errors(path)
    assert values == [0.1, 0.2, 0.9]
    assert summarize_reprojection_errors(values) == {
        "count": 3, "mean": pytest.approx(0.4), "median": 0.2, "p95": 0.9
    }
    assert summarize_reprojection_errors([])["count"] == 0


@pytest.mark.parametrize("mode,params,expected", [
    ("relative_threshold", {"mode": "relative_threshold", "value": 1.0}, 75.0),
    ("absolute_threshold", {"mode": "absolute_threshold", "value": 42.5}, 42.5),
    ("absolute_threshold", {"mode": "absolute_threshold", "value": 0.0}, 0.0),
])
def test_histogram_cutoff_uses_effective_session_score(mode, params, expected):
    entries = [{"session": "a", "score": 50.0}, {"session": "a", "score": 123.2},
               {"session": "b", "score": 20.0}, {"session": "b", "score": 100.0}]
    result = threshold_display_lines({"threshold": params}, entries)
    assert any(line["value"] == pytest.approx(expected) for line in result["confirmed"])
    groups = {group for line in result["confirmed"] for group in line["group"].split(", ")}
    assert groups == {"a", "b"}


def test_histogram_legacy_relative_cutoff_matches_global_core_median():
    entries = [{"session": "a", "score": 50.0}, {"session": "a", "score": 100.0},
               {"session": "b", "score": 80.0}, {"session": "b", "score": 120.0}]
    result = threshold_display_lines(
        {"threshold": {"mode": "relative_threshold", "value": 1.0}}, entries,
        {"parameters": {"mode": "relative_threshold", "value": 0.5}},
    )
    assert result["confirmed"] == [{"group": "a, b", "value": 90.0, "rule": "relativo à mediana global"}]
    assert result["proposed"] == [{"group": "a, b", "value": 45.0, "rule": "relativo à mediana global"}]
    assert threshold_display_lines({"threshold": {"mode": "none", "value": None}}, entries)["confirmed"] == []


def test_histogram_preserves_explicit_legacy_cutoffs_per_session():
    entries = [{"session": "a", "score": 50.0}, {"session": "b", "score": 120.0}]
    result = threshold_display_lines(
        {"threshold": {"mode": "relative_threshold", "value": 1.0, "per_session": {"a": 37.5, "b": 100.0}}},
        entries,
    )
    assert result["confirmed"] == [
        {"group": "a", "value": 37.5, "rule": "relativo à mediana"},
        {"group": "b", "value": 100.0, "rule": "relativo à mediana"},
    ]


def test_histogram_rebuilds_relative_cutoff_after_reanalysis():
    prior = [{"session": "a", "score": 10.0}, {"session": "a", "score": 20.0}]
    reanalyzed = [{"session": "a", "score": 20.0}, {"session": "a", "score": 40.0}]
    threshold = {"mode": "relative_threshold", "value": 1.0}
    before = threshold_display_lines({"threshold": threshold}, prior)
    after = threshold_display_lines({"threshold": threshold}, reanalyzed)
    assert before["confirmed"][0]["value"] == 15.0
    assert after["confirmed"][0]["value"] == 30.0


def test_histogram_legacy_partial_threshold_is_flagged_without_inventing_missing_group():
    entries = [{"session": "a", "score": 10.0}, {"session": "b", "score": 30.0}]
    result = threshold_display_lines(
        {"threshold": {"mode": "absolute_threshold", "value": 5.0, "per_session": {"a": 5.0}}},
        entries,
    )
    assert result["confirmed"] == [{"group": "a", "value": 5.0, "rule": "absoluto"}]
    assert result["confirmed_incomplete"] is True


def test_real_verified_pair_uses_database_indices_and_keypoints(tmp_path):
    import sqlite3
    from PIL import Image

    database = tmp_path / "database.db"
    root = tmp_path / "inputs"
    root.mkdir()
    Image.new("RGB", (32, 24), "white").save(root / "a.png")
    Image.new("RGB", (32, 24), "white").save(root / "b.png")
    with sqlite3.connect(database) as connection:
        connection.executescript("""
          CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT);
          CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
          CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
          CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER);
        """)
        connection.executemany("INSERT INTO images VALUES (?,?)", [(1, "a.png"), (2, "b.png")])
        kp1 = np.asarray([[2, 3, 1, 0, 0, 0], [15, 10, 1, 0, 0, 0]], dtype="<f4")
        kp2 = np.asarray([[4, 5, 1, 0, 0, 0], [18, 12, 1, 0, 0, 0]], dtype="<f4")
        connection.executemany("INSERT INTO keypoints VALUES (?,?,?,?)", [
            (1, 2, 6, kp1.tobytes()), (2, 2, 6, kp2.tobytes())])
        pair_id = 1 * 2_147_483_647 + 2
        raw = np.asarray([[0, 0], [1, 1], [0, 1]], dtype="<u4")
        verified = np.asarray([[0, 0], [1, 1]], dtype="<u4")
        connection.execute("INSERT INTO matches VALUES (?,?,?,?)", (pair_id, 3, 2, raw.tobytes()))
        connection.execute("INSERT INTO two_view_geometries VALUES (?,?,?,?,?)", (pair_id, 2, 2, verified.tobytes(), 3))

    pairs = list_verified_match_pairs(database)
    assert pairs == [{"image_1": "a.png", "image_2": "b.png", "verified_matches": 2, "config": 3}]
    image, metadata = render_verified_match_pair(database, root, "a.png", "b.png", maximum_displayed_matches=1)
    assert image.width > 64 and metadata["verified_matches"] == 2
    assert metadata["raw_matches"] == 3 and metadata["displayed_matches"] == 1
    assert metadata["keypoint_columns"] == [2, 2]


def test_verified_pair_missing_database_rows_or_bad_indices_fails_explicitly(tmp_path):
    import sqlite3
    from PIL import Image

    database = tmp_path / "database.db"
    root = tmp_path / "inputs"
    root.mkdir()
    Image.new("RGB", (8, 8), "white").save(root / "a.png")
    Image.new("RGB", (8, 8), "white").save(root / "b.png")
    with sqlite3.connect(database) as connection:
        connection.executescript("CREATE TABLE images(image_id INTEGER PRIMARY KEY,name TEXT); CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB); CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB,config INTEGER); CREATE TABLE matches(pair_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB);")
        connection.executemany("INSERT INTO images VALUES (?,?)", [(1,"a.png"),(2,"b.png")])
    with pytest.raises(ValueError, match="Não há pares"):
        render_verified_match_pair(database, root, "a.png", "b.png")


def _torus(path: Path, *, colors: bool) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=1.0, tube_radius=0.35, radial_resolution=32, tubular_resolution=20
    )
    if colors:
        vertices = np.asarray(mesh.vertices)
        values = (vertices - vertices.min(axis=0)) / np.maximum(np.ptp(vertices, axis=0), 1e-6)
        mesh.vertex_colors = o3d.utility.Vector3dVector(values)
    assert o3d.io.write_triangle_mesh(str(path), mesh)
    return mesh


def _component_count(triangles: np.ndarray) -> int:
    parent: dict[int, int] = {}

    def root(value: int) -> int:
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for face in triangles:
        a, b, c = map(int, face)
        ra, rb, rc = root(a), root(b), root(c)
        parent[rb] = ra
        parent[rc] = ra
    return len({root(value) for value in parent})


def test_qem_preview_stays_connected_preserves_color_and_source(tmp_path):
    path = tmp_path / "connected.ply"
    _torus(path, colors=True)
    original = path.read_bytes()

    result = simplify_mesh_preview(path, maximum_faces=300)

    triangles = np.asarray(result["triangles"])
    assert result["simplified"]
    assert result["method"] == "decimação quadric-error (QEM)"
    assert result["displayed_faces"] <= 300 < result["total_faces"]
    assert _component_count(triangles) == 1
    assert result["has_vertex_colors"]
    assert len(result["colors"]) == len(result["vertices"])
    assert path.read_bytes() == original


def test_preview_uses_full_small_mesh_and_explicit_neutral_for_missing_color(tmp_path):
    path = tmp_path / "small.ply"
    mesh = o3d.geometry.TriangleMesh.create_tetrahedron()
    assert o3d.io.write_triangle_mesh(str(path), mesh)

    result = simplify_mesh_preview(path, maximum_faces=100)

    assert not result["simplified"]
    assert result["displayed_faces"] == result["total_faces"]
    assert result["colors"] is None
    assert not result["has_vertex_colors"]


def test_preview_rejects_empty_and_invalid_limits(tmp_path):
    path = tmp_path / "empty.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n",
        encoding="ascii",
    )
    with pytest.raises(MeshPreviewError, match="pelo menos 4"):
        simplify_mesh_preview(path, maximum_faces=3)
    with pytest.raises(MeshPreviewError, match="vazia"):
        simplify_mesh_preview(path, maximum_faces=100)


def test_preview_reflects_replaced_artifact_and_new_parameters(tmp_path):
    path = tmp_path / "mesh.ply"
    _torus(path, colors=False)
    before = simplify_mesh_preview(path, maximum_faces=600)
    first_signature = (path.stat().st_mtime_ns, path.stat().st_size, 600)

    larger = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=1.0, tube_radius=0.35, radial_resolution=48, tubular_resolution=32
    )
    assert o3d.io.write_triangle_mesh(str(path), larger)
    after = simplify_mesh_preview(path, maximum_faces=300)
    second_signature = (path.stat().st_mtime_ns, path.stat().st_size, 300)

    assert first_signature != second_signature
    assert before["total_faces"] != after["total_faces"]
    assert after["displayed_faces"] <= 300
