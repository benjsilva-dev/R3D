"""Persistência de projetos e importação validada de mídia."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
import fcntl
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
PROJECT_DIRS = (
    "inputs", "frames/top", "frames/bottom", "sfm/top", "sfm/bottom",
    "dense/top", "dense/bottom", "processed", "registration", "mesh",
    "exports", "logs",
)
DEFAULT_CONFIG = {
    "schema_version": 1,
    "project_id": "",
    "inputs": {"images": []},
    "frames": {"max_images": 180, "blur_filter": True},
    "sfm": {"backend": "colmap", "camera_model": "SIMPLE_RADIAL", "shared_intrinsics": True, "matcher": "sequential", "gpu": "auto"},
    "dense": {"enabled": True, "backend": "openmvs-cpu"},
    "scale": {"mode": "manual_reference", "unit": "m"},
    "registration": {"mode": "manual_then_icp", "min_correspondences": 3},
    "fusion": {"voxel_size_relative": 0.002},
    "mesh": {"method": "poisson", "poisson_depth": 8, "target_faces": 100000},
    "appearance": {"mode": "vertex_color"},
    "seed": 42,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class ProjectError(ValueError):
    pass


class ProjectBusyError(ProjectError):
    pass


def ensure_reconstruction_idle(root: Path) -> None:
    """Must be called while holding project_lock to serialize mutations with recon startup."""
    for job_path in (root / "jobs" / "reconstruction").glob("*.json"):
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError("Não foi possível verificar o estado das reconstruções deste projeto.") from exc
        if job.get("status") in {"PENDING", "RUNNING", "CANCEL_REQUESTED"}:
            raise ProjectBusyError("Há uma reconstrução pendente ou em execução neste projeto.")
    lock_fd = os.open(root / ".reconstruction.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProjectBusyError("Há uma reconstrução ativa neste projeto; aguarde ou cancele antes de alterar os dados.") from exc
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)


class ImportCancelled(Exception):
    pass


@contextmanager
def project_lock(root: Path):
    """Lock exclusivo entre abas, threads e processos no host Docker/Linux."""
    fd = acquire_project_lock(root)
    try:
        yield
    finally:
        release_project_lock(fd)


def acquire_project_lock(root: Path) -> int:
    """Adquire e devolve o descritor para operações enfileiradas."""
    if not root.is_dir():
        raise ProjectError(f"Projeto não encontrado: {root.name}")
    lock_path = root / ".project.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ProjectBusyError("Este projeto já possui uma operação em execução. Aguarde o estado do job ou tente novamente.") from exc
    except Exception:
        os.close(fd)
        raise
    return fd


def release_project_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _remove_transaction(root: Path, journal: dict, tx_dir: Path) -> None:
    for item in journal.get("entries", []):
        relative = Path(item["final"])
        target = (root / relative).resolve()
        if target.parent != root.resolve() and root.resolve() not in target.parents:
            continue
        target.unlink(missing_ok=True)
    shutil.rmtree(tx_dir, ignore_errors=True)


def _recover_transaction(root: Path, tx_dir: Path, journal: dict) -> None:
    if journal.get("phase") == "COMMITTED":
        atomic_json(root / "config.json", journal["new_config"])
        atomic_json(root / "manifest.json", journal["new_manifest"])
        shutil.rmtree(tx_dir, ignore_errors=True)
        return
    atomic_json(root / "config.json", journal["old_config"])
    atomic_json(root / "manifest.json", journal["old_manifest"])
    _remove_transaction(root, journal, tx_dir)


def recover_transactions(root: Path) -> list[str]:
    """Roll back transactions interrupted before the durable commit marker."""
    recovered: list[str] = []
    tx_root = root / ".transactions"
    if not tx_root.exists():
        return recovered
    for tx_dir in sorted(tx_root.iterdir()):
        if not tx_dir.is_dir():
            tx_dir.unlink(missing_ok=True)
            continue
        journal_path = tx_dir / "journal.json"
        if not journal_path.exists():
            shutil.rmtree(tx_dir, ignore_errors=True)
            recovered.append(tx_dir.name)
            continue
        try:
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            _recover_transaction(root, tx_dir, journal)
            recovered.append(tx_dir.name)
        except Exception as exc:
            raise ProjectError(f"Não foi possível recuperar a transação {tx_dir.name}: {exc}") from exc
    return recovered


def _commit_transaction(root: Path, tx_id: str, *, old_config: dict, old_manifest: dict, new_config: dict, new_manifest: dict, entries: list[dict]) -> None:
    tx_dir = root / ".transactions" / tx_id
    journal = {
        "schema_version": 1,
        "transaction_id": tx_id,
        "phase": "PREPARED",
        "created_at": now_iso(),
        "old_config": old_config,
        "old_manifest": old_manifest,
        "new_config": new_config,
        "new_manifest": new_manifest,
        "entries": entries,
    }
    atomic_json(tx_dir / "journal.json", journal)
    try:
        journal["phase"] = "COMMITTING"
        atomic_json(tx_dir / "journal.json", journal)
        for entry in entries:
            staged = (root / entry["staged"]).resolve()
            final = (root / entry["final"]).resolve()
            if root.resolve() not in staged.parents or root.resolve() not in final.parents:
                raise ProjectError("Caminho de transação fora do projeto.")
            if final.exists():
                raise ProjectError(f"O destino já existe: {entry['final']}")
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, final)
        atomic_json(root / "config.json", new_config)
        atomic_json(root / "manifest.json", new_manifest)
        journal["phase"] = "COMMITTED"
        atomic_json(tx_dir / "journal.json", journal)
        shutil.rmtree(tx_dir, ignore_errors=True)
    except Exception:
        # Use the same recovery path as abrupt process termination.
        if tx_dir.exists():
            saved = json.loads((tx_dir / "journal.json").read_text(encoding="utf-8"))
            _recover_transaction(root, tx_dir, saved)
        raise


def project_root(workspace: Path, project_id: str) -> Path:
    if not PROJECT_ID.fullmatch(project_id) or project_id in {".", ".."}:
        raise ProjectError("Identificador inválido. Use até 64 letras, números, '_' ou '-'.")
    root = (workspace / project_id).resolve()
    if root.parent != workspace.resolve():
        raise ProjectError("O projeto precisa permanecer dentro de workspace.")
    return root


def create_project(workspace: Path, project_id: str, title: str | None = None) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    root = project_root(workspace, project_id)
    try:
        root.mkdir()
    except FileExistsError as exc:
        raise ProjectError(f"O projeto {project_id} já existe; escolha outro identificador ou abra o existente.") from exc
    try:
        for relative in PROJECT_DIRS:
            (root / relative).mkdir(parents=True, exist_ok=True)
        config = json.loads(json.dumps(DEFAULT_CONFIG))
        config["project_id"] = project_id
        manifest = {
            "schema_version": 1,
            "project_id": project_id,
            "title": title or project_id,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "status": "READY",
            "inputs": {"images": []},
            "import_diagnostics": [],
            "jobs": [],
        }
        atomic_json(root / "config.json", config)
        atomic_json(root / "manifest.json", manifest)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def list_projects(workspace: Path) -> list[str]:
    if not workspace.exists():
        return []
    return sorted(path.name for path in workspace.iterdir() if path.is_dir() and PROJECT_ID.fullmatch(path.name) and (path / "manifest.json").is_file())


def delete_project(workspace: Path, project_id: str) -> None:
    """Remove somente um projeto válido, sem tocar nos arquivos originais dos datasets."""
    root = project_root(workspace, project_id)
    if (workspace / project_id).is_symlink():
        raise ProjectError("Não é possível excluir um projeto por meio de um link simbólico.")
    with project_lock(root):
        reconstruction_lock_fd = None
        try:
            reconstruction_lock = root / ".reconstruction.lock"
            if reconstruction_lock.exists():
                reconstruction_lock_fd = os.open(reconstruction_lock, os.O_RDWR)
                try:
                    fcntl.flock(reconstruction_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    os.close(reconstruction_lock_fd)
                    reconstruction_lock_fd = None
                    raise ProjectBusyError("Há uma reconstrução em andamento. Aguarde ou cancele antes de excluir o projeto.") from exc
            open_project(workspace, project_id, lock_held=True)
            jobs_dir = root / "jobs"
            if jobs_dir.is_dir():
                for path in jobs_dir.rglob("*.json"):
                    try:
                        job = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ProjectError("Não foi possível verificar as operações do projeto; exclusão cancelada.") from exc
                    if job.get("status") in {"PENDING", "RUNNING", "CANCEL_REQUESTED", "FINALIZING"}:
                        raise ProjectBusyError("Há uma operação em andamento. Aguarde ou cancele antes de excluir.")
            retired = root.parent / f".deleted-{project_id}-{uuid.uuid4().hex}"
            os.rename(root, retired)
            try:
                shutil.rmtree(retired)
            except OSError as exc:
                raise ProjectError(f"O projeto foi removido da lista, mas a limpeza de {retired.name} falhou: {exc}") from exc
        finally:
            if reconstruction_lock_fd is not None:
                fcntl.flock(reconstruction_lock_fd, fcntl.LOCK_UN)
                os.close(reconstruction_lock_fd)


def open_project(workspace: Path, project_id: str, *, lock_held: bool = False) -> tuple[Path, dict, dict]:
    root = project_root(workspace, project_id)
    if not root.is_dir():
        raise ProjectError(f"Projeto '{project_id}' não encontrado ou incompleto.")

    def read_locked():
        recover_transactions(root)
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ProjectError(f"Projeto '{project_id}' não encontrado ou incompleto.") from exc
        except (json.JSONDecodeError, OSError) as exc:
            raise ProjectError(f"Projeto '{project_id}' tem configuração ou manifest inválido: {exc}") from exc
        if manifest.get("project_id") != project_id or config.get("project_id") != project_id or manifest.get("schema_version") != 1 or config.get("schema_version") != 1:
            raise ProjectError("Versão ou identificador dos arquivos do projeto não confere.")
        return root, config, manifest

    if lock_held:
        return read_locked()
    with project_lock(root):
        return read_locked()


def record_import_failure(workspace: Path, project_id: str, *, session: str, kind: str, source_name: str, reason: str) -> None:
    """Persiste rejeições de entrada sem modificar arquivos de origem.

    Falha de disco ao registrar o diagnóstico é ignorada para preservar a causa original.
    """
    try:
        root, _, manifest = open_project(workspace, project_id)
        manifest.setdefault("import_diagnostics", []).append({
            "recorded_at": now_iso(), "status": "REJECTED", "session": session,
            "kind": kind, "source_name": source_name, "reason": reason,
        })
        manifest["updated_at"] = now_iso()
        atomic_json(root / "manifest.json", manifest)
    except Exception:
        return


def _safe_filename(name: str) -> str:
    clean = Path(name).name.strip()
    if not clean or clean in {".", ".."} or "\x00" in clean:
        raise ProjectError("Nome de arquivo inválido.")
    return clean


def _copy_hash(source: Path, destination: Path, limit: int, *, progress=None, cancel_event=None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with destination.open("xb") as target:
        if isinstance(source, Path):
            stream = source.open("rb")
            close = True
        else:
            stream = source
            close = False
            if hasattr(stream, "seek"):
                stream.seek(0)
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ImportCancelled("Importação cancelada pelo usuário.")
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise ProjectError(f"Arquivo excede o limite de {limit / (1024**3):.2f} GiB.")
                digest.update(chunk)
                target.write(chunk)
                if progress:
                    progress(size)
            target.flush()
            os.fsync(target.fileno())
        finally:
            if close:
                stream.close()
    if size == 0:
        raise ProjectError("Arquivo vazio não pode ser importado.")
    return digest.hexdigest(), size


def import_image_directory(workspace: Path, project_id: str, *, session: str, source_dir: Path, validator, limit_bytes: int, progress=None, cancel_event=None, lock_held: bool = False, job_id: str | None = None) -> list[dict]:
    """Valida um diretório e publica o conjunto aceito em uma transação recuperável."""
    if session not in {"top", "bottom"}:
        raise ProjectError("Sessão inválida.")
    root = project_root(workspace, project_id)
    if not lock_held:
        with project_lock(root):
            return import_image_directory(workspace, project_id, session=session, source_dir=source_dir, validator=validator, limit_bytes=limit_bytes, progress=progress, cancel_event=cancel_event, lock_held=True, job_id=job_id)
    root, config, manifest = open_project(workspace, project_id, lock_held=True)
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise ProjectError(f"Diretório de imagens não encontrado: {source_dir}")
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    candidates = [p for p in files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    unsupported = [p for p in files if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise ProjectError("Nenhuma imagem JPG/PNG encontrada no diretório.")
    total = sum(p.stat().st_size for p in candidates)
    if total > limit_bytes:
        raise ProjectError(f"Diretório excede o limite de importação de {limit_bytes / (1024**3):.2f} GiB.")
    if progress:
        progress(0, total)
    free = shutil.disk_usage(root).free
    if free < total + 64 * 1024**2:
        raise ProjectError("Espaço livre insuficiente para importar as imagens com margem de segurança de 64 MiB.")
    tx_id = uuid.uuid4().hex
    tx_dir = root / ".transactions" / tx_id
    stage_dir = tx_dir / "staging"
    stage_dir.mkdir(parents=True, exist_ok=False)
    destination = root / "inputs" / "images" / session
    imported: list[dict] = []
    entries = []
    diagnostics = [{"recorded_at": now_iso(), "status": "REJECTED", "session": session, "source_name": item.name, "reason": "Extensão não aceita; use JPG, JPEG ou PNG.", "job_id": job_id} for item in unsupported]
    completed = 0
    try:
        for index, source in enumerate(candidates):
            if cancel_event is not None and cancel_event.is_set():
                raise ImportCancelled("Importação de imagens cancelada pelo usuário.")
            name = _safe_filename(source.name)
            target = destination / name
            staged = stage_dir / f"{index:06d}-{name}"
            try:
                if target.exists():
                    raise ProjectError(f"Já existe uma imagem com este nome: {name}")
                sha256, size = _copy_hash(source, staged, limit_bytes, progress=(lambda current, base=completed: progress(base + current, total) if progress else None), cancel_event=cancel_event)
                details = validator(staged, "image", cancel_event=cancel_event)
                record = {"session": session, "kind": "image", "path": target.relative_to(root).as_posix(), "original_name": name, "size_bytes": size, "sha256": sha256, "imported_at": now_iso(), "validation": details, "job_id": job_id}
                imported.append(record)
                entries.append({"staged": staged.relative_to(root).as_posix(), "final": target.relative_to(root).as_posix()})
                diagnostics.append({"recorded_at": now_iso(), "status": "SUCCESS", **record})
            except ImportCancelled:
                raise
            except OSError as exc:
                if getattr(exc, "errno", None) in {28, 122, 30}:  # ENOSPC, EDQUOT, EROFS: transaction cannot continue.
                    raise
                staged.unlink(missing_ok=True)
                diagnostics.append({"recorded_at": now_iso(), "status": "REJECTED", "session": session, "source_name": name, "reason": f"Falha de leitura/gravação: {exc}", "job_id": job_id})
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise ImportCancelled("Importação de imagens cancelada pelo usuário.") from exc
                staged.unlink(missing_ok=True)
                diagnostics.append({"recorded_at": now_iso(), "status": "REJECTED", "session": session, "source_name": name, "reason": str(exc), "job_id": job_id})
            completed += source.stat().st_size
            if progress:
                progress(completed, total)
        if cancel_event is not None and cancel_event.is_set():
            raise ImportCancelled("Importação de imagens cancelada antes da publicação.")
        manifest["inputs"]["images"].extend(imported)
        manifest["import_diagnostics"].extend(diagnostics)
        manifest["updated_at"] = now_iso()
        config["inputs"]["images"].extend(item["path"] for item in imported)
        old_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        old_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        _commit_transaction(root, tx_id, old_config=old_config, old_manifest=old_manifest, new_config=config, new_manifest=manifest, entries=entries)
        return imported
    finally:
        if tx_dir.exists() and not (tx_dir / "journal.json").exists():
            shutil.rmtree(tx_dir, ignore_errors=True)
