"""Worker isolado de geometria Open3D, cancelável pelo processo supervisor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .reconstruction import process_point_cloud, reconstruct_mesh


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in {"process", "mesh"}:
        return 2
    stage = sys.argv[1]
    params_path, result_path = Path(sys.argv[2]), Path(sys.argv[3])
    try:
        params = json.loads(params_path.read_text(encoding="utf-8"))
        if stage == "process":
            result = process_point_cloud(Path(params["source"]), Path(params["output"]),
                                         bounds={key: tuple(value) for key, value in params["bounds"].items()} if params.get("bounds") else None,
                                         voxel_size=float(params.get("voxel_size", 0)),
                                         statistical_neighbors=int(params.get("statistical_neighbors", 0)),
                                         std_ratio=float(params.get("std_ratio", 2.0)))
        else:
            result = reconstruct_mesh(Path(params["source"]), Path(params["output"]),
                                      depth=int(params.get("depth", 8)),
                                      smoothing_iterations=int(params.get("smoothing_iterations", 0)),
                                      color_distance=params.get("color_distance"),
                                      clean_components=bool(params.get("clean_components", False)),
                                      minimum_component_faces=int(params.get("minimum_component_faces", 0)),
                                      target_faces=int(params.get("target_faces", 0)))
        result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:
        result_path.write_text(json.dumps({"error": str(exc)}, ensure_ascii=False), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
