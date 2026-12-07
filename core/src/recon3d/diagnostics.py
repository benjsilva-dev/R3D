"""Diagnóstico observável do contêiner, sem instalar ou baixar dependências."""

from __future__ import annotations

import ctypes.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _run(args: list[str], timeout: int = 12) -> tuple[int | None, str]:
    try:
        # OpenMVS cria arquivos de log mesmo ao exibir --help. Mantê-los
        # em diretório temporário evita poluir o projeto a cada diagnóstico.
        with tempfile.TemporaryDirectory(prefix="recon3d-diagnostic-") as directory:
            result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False, cwd=directory)
            return result.returncode, (result.stdout + result.stderr).strip()
    except FileNotFoundError:
        return None, "executável ausente"
    except subprocess.TimeoutExpired:
        return None, f"diagnóstico excedeu {timeout}s"


def _tool_status(name: str, args: list[str]) -> dict:
    executable = shutil.which(name)
    if not executable:
        return {"status": "indisponível", "reason": "executável não encontrado no PATH", "path": None, "version": None}
    code, output = _run([executable, *args])
    line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    # OpenMVS v2.4.0 imprime ajuda e versão mas retorna 1 com --help.
    loaded = code is not None and bool(output) and not any(marker in output.lower() for marker in ("error while loading shared libraries", "cannot open shared object", "not found"))
    if name in {"InterfaceCOLMAP", "DensifyPointCloud"}:
        loaded = loaded and "openmvs" in output.lower()
    return {"status": "disponível" if loaded else "indisponível", "reason": "binário executou diagnóstico" if loaded else f"diagnóstico falhou (código {code})", "path": executable, "version": line[:300], "diagnostic_exit_code": code}


def _dynamic_dependencies(executable: str | None) -> dict:
    ldd = shutil.which("ldd")
    if not executable or not ldd:
        return {"status": "não verificado", "missing": []}
    code, output = _run([ldd, executable])
    missing = [line.strip() for line in output.splitlines() if "not found" in line]
    return {"status": "indisponível" if missing or code is None else "disponível", "missing": missing}


def environment_diagnostics() -> dict:
    colmap = _tool_status("colmap", ["-h"])
    colmap_text = colmap.get("version", "")
    _, colmap_full = _run([shutil.which("colmap"), "-h"]) if colmap.get("path") else (None, "")
    no_cuda = "without cuda" in colmap_full.lower() or "without cuda" in colmap_text.lower()
    cuda_present = any(Path(f"/dev/nvidia{index}").exists() for index in range(16)) or shutil.which("nvidia-smi") is not None
    openmvs_interface = _tool_status("InterfaceCOLMAP", ["--help"])
    openmvs_densify = _tool_status("DensifyPointCloud", ["--help"])
    densify_help = ""
    if openmvs_densify.get("path"):
        _, densify_help = _run([openmvs_densify["path"], "--help"])
    openmvs_interface["dynamic_dependencies"] = _dynamic_dependencies(openmvs_interface.get("path"))
    openmvs_densify["dynamic_dependencies"] = _dynamic_dependencies(openmvs_densify.get("path"))
    try:
        import cv2

        opencv = {"status": "disponível", "version": cv2.__version__}
    except ImportError:
        opencv = {"status": "indisponível", "reason": "módulo Python cv2 não importável"}
    try:
        import open3d

        open3d_status = {"status": "disponível", "version": open3d.__version__}
    except Exception as exc:
        open3d_status = {"status": "indisponível", "reason": f"importação falhou: {exc}"}
    return {
        "checked_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "runtime": {"python": __import__("platform").python_version(), "platform": __import__("platform").platform(), "cpu_logical_count": os.cpu_count(), "gpu": {"status": "detectada" if cuda_present else "não detectada", "reason": "dispositivo NVIDIA ou nvidia-smi presente" if cuda_present else "nenhum dispositivo NVIDIA/nvidia-smi exposto ao contêiner"}},
        "dependencies": {
            "opencv_python": opencv,
            "colmap": {**colmap, "cuda_reported": ("CUDA detectada" if not no_cuda and colmap["status"] == "disponível" else "sem CUDA") if colmap["status"] == "disponível" else "não verificado", "cpu_sfm": "disponível" if colmap["status"] == "disponível" else "indisponível"},
            "colmap_patch_match_stereo": {"status": "indisponível" if no_cuda else "não verificado", "reason": "COLMAP foi compilado sem CUDA; patch_match_stereo não oferece backend CPU nesta imagem" if no_cuda else "execute o diagnóstico do comando denso para confirmar suporte"},
            "openmvs_interface_colmap": openmvs_interface,
            "openmvs_densify_point_cloud": {**openmvs_densify, "cpu_option_max_threads": "--max-threads" in densify_help, "gpu_support": "não verificado; opção --max-threads confirma limite de CPU, não capacidade CUDA" if openmvs_densify["status"] == "disponível" else "não verificado"},
            "libgomp": {"status": "disponível" if ctypes.util.find_library("gomp") else "indisponível", "reason": "biblioteca encontrada" if ctypes.util.find_library("gomp") else "biblioteca não encontrada"},
            "open3d": open3d_status,
        },
        "interpretation": "As ferramentas e etapas do fluxo estão integradas localmente; disponibilidade ou conclusão não comprovam precisão, cobertura completa ou escala métrica.",
    }
