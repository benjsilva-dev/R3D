"""Fila local de importação persistente, concorrência por projeto e cancelamento."""

from __future__ import annotations

import atexit
import json
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .media import MediaCancelled, validate_media
from .projects import (
    ImportCancelled,
    ProjectBusyError,
    ProjectError,
    acquire_project_lock,
    atomic_json,
    ensure_reconstruction_idle,
    import_image_directory,
    open_project,
    project_root,
    recover_transactions,
    release_project_lock,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ImportJobManager:
    """Executa uma importação por vez no processo Streamlit e grava cada estado em disco."""

    ACTIVE = {"PENDING", "RUNNING", "CANCEL_REQUESTED", "FINALIZING"}

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self._queue: queue.Queue = queue.Queue()
        self._mutex = threading.RLock()
        self._events: dict[str, threading.Event] = {}
        self._stopped = False
        self._recover_interrupted_jobs()
        self._thread = threading.Thread(target=self._worker, name=f"recon3d-import-worker-{self.workspace.name}", daemon=True)
        self._thread.start()
        atexit.register(self.shutdown)

    def _job_path(self, project_id: str, job_id: str) -> Path:
        return project_root(self.workspace, project_id) / "jobs" / f"{job_id}.json"

    def _read(self, project_id: str, job_id: str) -> dict:
        return json.loads(self._job_path(project_id, job_id).read_text(encoding="utf-8"))

    def _write(self, project_id: str, record: dict) -> None:
        atomic_json(self._job_path(project_id, record["job_id"]), record)

    def _recover_interrupted_jobs(self) -> None:
        if not self.workspace.exists():
            return
        for project in self.workspace.iterdir():
            if not project.is_dir() or not (project / "manifest.json").exists():
                continue
            try:
                lock = acquire_project_lock(project)
            except (ProjectBusyError, ProjectError, OSError):
                continue
            try:
                recover_transactions(project)
                jobs_dir = project / "jobs"
                if not jobs_dir.exists():
                    continue
                for path in jobs_dir.glob("*.json"):
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        if record.get("status") in self.ACTIVE:
                            manifest = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
                            committed = [item for item in manifest.get("import_diagnostics", []) if item.get("job_id") == record.get("job_id")]
                            if committed:
                                outputs = [item["path"] for item in committed if item.get("status") == "SUCCESS" and item.get("path")]
                                rejected = any(item.get("status") == "REJECTED" for item in committed)
                                status = "SUCCESS" if outputs and not rejected else "PARTIAL"
                                record.update({
                                    "status": status,
                                    "stage": "commit recuperado",
                                    "message": "O commit estava íntegro no manifest; o estado do job foi reconciliado após reinício.",
                                    "outputs": outputs,
                                    "progress": {"bytes_done": record.get("progress", {}).get("bytes_total", 0), "bytes_total": record.get("progress", {}).get("bytes_total", 0), "fraction": 1.0},
                                    "finished_at": _now(),
                                    "recovered_at": _now(),
                                })
                                atomic_json(path, record)
                                continue
                            record.update({
                                "status": "INTERRUPTED",
                                "stage": "interrompido",
                                "message": "O servidor foi reiniciado antes da conclusão. A transação foi recuperada e nenhuma saída parcial foi publicada.",
                                "updated_at": _now(),
                                "recovered_at": _now(),
                            })
                            record["retry_available"] = bool(record.get("type") == "image_directory" and record.get("source_path") and Path(record["source_path"]).is_dir())
                            if not record.get("retry_available"):
                                record["retry_message"] = "Selecione um diretório de imagens para uma nova importação."
                            atomic_json(path, record)
                    except (OSError, json.JSONDecodeError):
                        continue
            finally:
                release_project_lock(lock)

    def latest(self, project_id: str) -> dict | None:
        jobs_dir = project_root(self.workspace, project_id) / "jobs"
        if not jobs_dir.exists():
            return None
        records = []
        for path in jobs_dir.glob("*.json"):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return max(records, key=lambda item: item.get("created_at", ""), default=None)

    def history(self, project_id: str, limit: int = 10) -> list[dict]:
        jobs_dir = project_root(self.workspace, project_id) / "jobs"
        if not jobs_dir.exists():
            return []
        records = []
        for path in jobs_dir.glob("*.json"):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(records, key=lambda item: item.get("created_at", ""), reverse=True)[:limit]

    def _enqueue(self, project_id: str, *, job_type: str, session: str, source_kind: str, source_path: Path | None, source_name: str, expected_bytes: int, limit_bytes: int) -> str:
        root = project_root(self.workspace, project_id)
        lock = acquire_project_lock(root)
        try:
            ensure_reconstruction_idle(root)
            if not (root / "config.json").is_file() or not (root / "manifest.json").is_file():
                raise ProjectError(f"Projeto '{project_id}' não encontrado ou incompleto.")
            jobs_dir = root / "jobs"
            jobs_dir.mkdir(parents=True, exist_ok=True)
            if expected_bytes > limit_bytes:
                raise ProjectError(f"Entrada excede o limite de {limit_bytes / (1024**3):.2f} GiB.")
            for path in jobs_dir.glob("*.json"):
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if existing.get("status") in self.ACTIVE:
                    raise ProjectBusyError("Já existe uma operação pendente ou em execução neste projeto.")
            job_id = uuid.uuid4().hex
            record = {
                "schema_version": 1,
                "job_id": job_id,
                "project_id": project_id,
                "type": job_type,
                "session": session,
                "source_kind": source_kind,
                "source_path": str(source_path.resolve()) if source_path else None,
                "source_name": source_name,
                "retry_available": bool(source_path and source_path.exists()),
                "status": "PENDING",
                "stage": "na fila",
                "message": "Importação aguardando execução local.",
                "progress": {"bytes_done": 0, "bytes_total": expected_bytes, "fraction": 0.0},
                "limit_bytes": limit_bytes,
                "created_at": _now(),
                "updated_at": _now(),
                "started_at": None,
                "finished_at": None,
                "error": None,
                "cancel_requested": False,
            }
            self._write(project_id, record)
            event = threading.Event()
            with self._mutex:
                self._events[job_id] = event
                self._queue.put({"job_id": job_id, "project_id": project_id, "lock": lock, "event": event, "record": record})
            return job_id
        except Exception:
            release_project_lock(lock)
            raise

    def enqueue_images(self, project_id: str, *, session: str, source_dir: Path, limit_bytes: int) -> str:
        source_dir = source_dir.resolve()
        return self._enqueue(project_id, job_type="image_directory", session=session, source_kind="mounted_directory", source_path=source_dir, source_name=source_dir.name, expected_bytes=0, limit_bytes=limit_bytes)

    def retry(self, project_id: str, record: dict, *, limit_bytes: int) -> str:
        if record.get("type") == "image_directory":
            path = record.get("source_path")
            if path and Path(path).is_dir():
                return self.enqueue_images(project_id, session=record["session"], source_dir=Path(path), limit_bytes=limit_bytes)
        raise ProjectError("A origem não está mais disponível. Selecione o arquivo ou diretório novamente.")

    def cancel(self, project_id: str, job_id: str) -> bool:
        with self._mutex:
            event = self._events.get(job_id)
            if event is None:
                return False
            event.set()
            record = self._read(project_id, job_id)
            if record.get("status") in self.ACTIVE:
                record["status"] = "CANCEL_REQUESTED"
                record["cancel_requested"] = True
                record["stage"] = "cancelando"
                record["message"] = "Cancelamento solicitado; o worker está encerrando a etapa atual."
                record["updated_at"] = _now()
                self._write(project_id, record)
            return True

    def can_cancel(self, job_id: str) -> bool:
        with self._mutex:
            return job_id in self._events

    def _update(self, task: dict, **changes) -> dict:
        with self._mutex:
            record = self._read(task["project_id"], task["job_id"])
            record.update(changes)
            record["updated_at"] = _now()
            self._write(task["project_id"], record)
            task["record"] = record
            return record

    def _progress_callback(self, task: dict):
        total = task["record"]["progress"]["bytes_total"]
        last_write = 0.0
        last_fraction = -1.0

        def progress(done: int, reported_total: int | None = None):
            nonlocal last_write, last_fraction
            event = task["event"]
            if event.is_set():
                raise ImportCancelled("Importação cancelada pelo usuário.")
            effective_total = reported_total if reported_total is not None else total
            if effective_total != total:
                task["record"]["progress"]["bytes_total"] = effective_total
            fraction = min(0.99, done / total) if total else 0.0
            if effective_total:
                fraction = min(0.99, done / effective_total)
            now = time.monotonic()
            if now - last_write >= 0.75 or fraction - last_fraction >= 0.03:
                self._update(task, progress={"bytes_done": done, "bytes_total": effective_total, "fraction": fraction}, stage="copiando e validando", message=f"{done:,} de {effective_total:,} bytes lidos" if effective_total else f"{done:,} bytes lidos; volume estimado pelo worker")
                last_write, last_fraction = now, fraction
        return progress

    def _worker(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                return
            project_id, job_id = task["project_id"], task["job_id"]
            event = task["event"]
            terminal: dict | None = None
            try:
                self._update(task, status="RUNNING", stage="iniciando", started_at=_now(), message="Operação iniciada no worker local.")
                if event.is_set():
                    raise ImportCancelled("Importação cancelada antes de iniciar.")
                progress = self._progress_callback(task)
                if task["record"]["type"] != "image_directory":
                    raise ProjectError("Este tipo de importação não é mais suportado; selecione um diretório de imagens.")
                source_dir = Path(task["record"]["source_path"])
                results = import_image_directory(
                    self.workspace, project_id, session=task["record"]["session"], source_dir=source_dir,
                    validator=validate_media, limit_bytes=task["record"]["limit_bytes"],
                    progress=progress, cancel_event=event, lock_held=True, job_id=job_id,
                )
                outputs = [item["path"] for item in results]
                _, _, committed_manifest = open_project(self.workspace, project_id, lock_held=True)
                rejected = any(item.get("job_id") == job_id and item.get("status") == "REJECTED" for item in committed_manifest.get("import_diagnostics", []))
                if event.is_set() and task["record"]["status"] == "CANCEL_REQUESTED":
                    # Once transaction commit returns successfully, success wins over a late cancel click.
                    pass
                status = "SUCCESS"
                message = f"Importação concluída: {len(outputs)} arquivo(s) persistido(s)."
                if task["record"]["type"] == "image_directory" and rejected and outputs:
                    status, message = "PARTIAL", f"{len(outputs)} imagem(ns) importada(s); arquivos rejeitados estão listados no diagnóstico do projeto."
                if not outputs:
                    status, message = "PARTIAL", "A operação terminou sem arquivos aceitos; rejeições e motivos foram registrados."
                terminal = {"status": status, "stage": "concluído", "message": message, "outputs": outputs, "progress": {"bytes_done": task["record"]["progress"]["bytes_total"], "bytes_total": task["record"]["progress"]["bytes_total"], "fraction": 1.0}, "finished_at": _now(), "error": None}
            except (ImportCancelled, MediaCancelled) as exc:
                terminal = {"status": "CANCELLED", "stage": "cancelado", "message": str(exc), "finished_at": _now(), "error": None}
            except Exception as exc:
                terminal = {"status": "FAILED", "stage": "falhou", "message": "Importação falhou; nenhum arquivo parcial foi publicado.", "finished_at": _now(), "error": f"{type(exc).__name__}: {exc}"}
            finally:
                try:
                    self._update(task, status="FINALIZING", stage="finalizando", message="Liberando o lock do projeto e consolidando o estado.")
                except Exception:
                    pass
                release_project_lock(task["lock"])
                if terminal:
                    try:
                        self._update(task, **terminal)
                    except Exception:
                        # Startup reconciliation will compare the job id in the manifest.
                        pass
                with self._mutex:
                    self._events.pop(job_id, None)
                self._queue.task_done()

    def shutdown(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        with self._mutex:
            for event in self._events.values():
                event.set()
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=5)


_MANAGERS: dict[Path, ImportJobManager] = {}
_MANAGERS_LOCK = threading.Lock()


def get_job_manager(workspace: Path) -> ImportJobManager:
    key = workspace.resolve()
    with _MANAGERS_LOCK:
        if key not in _MANAGERS:
            _MANAGERS[key] = ImportJobManager(key)
        return _MANAGERS[key]
