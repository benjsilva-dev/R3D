"""Inventário, análise de nitidez e seleção persistente das imagens importadas."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median

from recon3d.projects import ProjectError, atomic_json, ensure_reconstruction_idle, now_iso, open_project, project_lock, project_root

SELECTION_FILE = "image_selection.json"
SELECTION_SCHEMA_VERSION = 1
DEFAULT_ANALYSIS = {"method": "variance_of_laplacian", "max_dimension": 1024, "color_mode": "grayscale"}
VALID_DECISIONS = {"ACCEPTED", "REJECTED"}


def _empty_contract(project_id: str) -> dict:
    return {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "project_id": project_id,
        "revision": 0,
        "updated_at": now_iso(),
        "source_manifest": None,
        "analysis_parameters": dict(DEFAULT_ANALYSIS),
        "threshold": {"mode": "none", "value": None, "per_session": {}},
        "limit": {"max_images": None, "tie_break": "score_desc_then_image_id_asc"},
        "coverage": {"grouping": None, "preserved": False, "notice": "Sem agrupamento confiável de vistas; reduzir a quantidade pode remover cobertura angular."},
        "entries": {},
        "accepted_output": {"images": [], "generated_at": now_iso()},
    }


def _load_contract(root: Path, project_id: str) -> dict:
    path = root / SELECTION_FILE
    if not path.exists():
        return _empty_contract(project_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectError(f"Contrato de seleção inválido: {exc}") from exc
    if data.get("schema_version") != SELECTION_SCHEMA_VERSION or data.get("project_id") != project_id:
        raise ProjectError("Versão ou projeto do contrato de seleção não confere.")
    return data


def _image_identity(item: dict) -> str:
    raw = f"{item['session']}\0{item['path']}\0{item['sha256']}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def inventory_signature(images: list[dict]) -> str:
    canonical = [{"session": x.get("session"), "path": x.get("path"), "sha256": x.get("sha256")} for x in images]
    canonical.sort(key=lambda x: (x["session"] or "", x["path"] or "", x["sha256"] or ""))
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_output(contract: dict) -> None:
    accepted = []
    for entry in contract["entries"].values():
        if entry.get("status") == "ACCEPTED" and entry.get("current") is not False:
            accepted.append({"image_id": entry["image_id"], "session": entry["session"], "path": entry["path"], "sha256": entry["sha256"]})
    accepted.sort(key=lambda x: (x["session"], x["path"], x["sha256"]))
    contract["accepted_output"] = {"schema_version": 1, "generated_at": now_iso(),
                                   "source_manifest": contract.get("source_manifest"), "images": accepted}


def _save(root: Path, contract: dict, *, expected_revision: int | None = None) -> dict:
    path = root / SELECTION_FILE
    disk = None
    if path.exists():
        disk = json.loads(path.read_text(encoding="utf-8"))
    revision = disk.get("revision", 0) if disk else 0
    if expected_revision is not None and revision != expected_revision:
        raise ProjectError("A seleção foi alterada em outra aba. Recarregue antes de salvar para evitar sobrescrever decisões.")
    contract["revision"] = revision + 1
    contract["updated_at"] = now_iso()
    _publish_output(contract)
    atomic_json(path, contract)
    return contract


def _invalidate_reconstruction_history(root: Path, revision: int) -> None:
    reconstructions = root / "reconstructions"
    if not reconstructions.exists():
        return
    for run_path in reconstructions.glob("*/run.json"):
        try:
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if run.get("selection_revision") == revision:
                continue
            changed = False
            for stage, result in run.get("stages", {}).items():
                if result.get("status") == "SUCCESS" and not result.get("stale"):
                    result["stale"] = True
                    result["stale_reason"] = "A seleção de imagens foi alterada depois desta execução."
                    changed = True
            if changed:
                run["updated_at"] = now_iso()
                atomic_json(run_path, run)
        except (OSError, json.JSONDecodeError):
            continue


def get_selection(workspace: Path, project_id: str) -> tuple[Path, dict, dict, dict]:
    """Carrega a seleção junto ao inventário; projeto M0 sem contrato é válido."""
    root, config, manifest = open_project(workspace, project_id)
    with project_lock(root):
        contract = _load_contract(root, project_id)
        # Imported inputs without a saved analysis are visible and counted, but not yet accepted.
        for item in manifest.get("inputs", {}).get("images", []):
            image_id = _image_identity(item)
            if image_id not in contract["entries"]:
                contract["entries"][image_id] = {"image_id": image_id, "session": item.get("session", "unknown"),
                    "path": item.get("path", ""), "sha256": item.get("sha256", ""), "size_bytes": item.get("size_bytes"),
                    "status": "UNANALYZED", "decision_source": "default", "reason": "Importada; análise de nitidez pendente.",
                    "score": None, "analysis": None, "current": True}
        return root, config, manifest, contract


def analyze_project(workspace: Path, project_id: str, *, max_dimension: int = 1024) -> dict:
    """Analisa/reconcilia o inventário, mantendo decisões manuais ainda válidas."""
    if not 64 <= max_dimension <= 4096:
        raise ProjectError("A dimensão máxima de análise deve ficar entre 64 e 4096 pixels.")
    try:
        import cv2
    except ImportError as exc:
        raise ProjectError("OpenCV indisponível no ambiente; instale o grupo vision no Docker.") from exc

    root = project_root(workspace, project_id)
    with project_lock(root):
        ensure_reconstruction_idle(root)
        root, _, manifest = open_project(workspace, project_id, lock_held=True)
        contract = _load_contract(root, project_id)
        previous = contract["entries"]
        source_images = manifest.get("inputs", {}).get("images", [])
        source_signature = inventory_signature(source_images)
        rule_was_applied = (contract.get("threshold", {}).get("mode") not in {None, "none"}
                            or contract.get("limit", {}).get("max_images") is not None
                            or bool(contract.get("selection_notice"))
                            or any(item.get("decision_source") == "rule" for item in previous.values()))
        invalidate_selection = rule_was_applied
        current: dict[str, dict] = {}
        failures = []
        for item in source_images:
            relative = Path(item.get("path", ""))
            file_path = (root / relative).resolve()
            if root.resolve() not in file_path.parents:
                failures.append(f"Caminho inválido: {relative}")
                continue
            image_id = _image_identity(item)
            old = previous.get(image_id, {})
            previous_decision = old.get("preserved_decision")
            manual_decision = ({"status": old.get("status"), "reason": old.get("reason", ""),
                                "decision_source": "manual"}
                               if old.get("decision_source") == "manual"
                               else previous_decision if previous_decision and previous_decision.get("decision_source") == "manual" else None)
            rule_decision = ({"status": old.get("status"), "reason": old.get("reason", ""),
                              "decision_source": "rule"}
                             if old.get("decision_source") == "rule"
                             else previous_decision if previous_decision and previous_decision.get("decision_source") == "rule" else None)
            base = {
                "image_id": image_id, "session": item.get("session", "unknown"),
                "path": relative.as_posix(), "sha256": item.get("sha256", ""),
                "size_bytes": item.get("size_bytes"), "validation": item.get("validation", {}),
                "status": old.get("status", "ACCEPTED"),
                "decision_source": old.get("decision_source", "default"),
                "reason": old.get("reason", "Aceita por padrão; não avaliada pelo usuário."),
                "score": None, "analysis": None, "current": True,
            }
            if not file_path.is_file():
                base.update(status="STALE", decision_source="system", reason="Arquivo importado ausente.", current=False,
                            error="Arquivo não encontrado no caminho persistido.")
                if manual_decision or rule_decision:
                    base["preserved_decision"] = manual_decision or rule_decision
                current[image_id] = base
                failures.append(relative.as_posix())
                continue
            actual_hash = _sha256(file_path)
            if actual_hash != item.get("sha256"):
                base.update(status="STALE", decision_source="system", reason="O conteúdo mudou desde a importação.", current=False,
                            error="SHA-256 não corresponde ao manifest de importação.")
                base["actual_sha256"] = actual_hash
                if manual_decision or rule_decision:
                    base["preserved_decision"] = manual_decision or rule_decision
                current[image_id] = base
                failures.append(relative.as_posix())
                continue
            try:
                image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
                if image is None or image.size == 0:
                    raise ValueError("OpenCV não conseguiu decodificar a imagem.")
                height, width = image.shape[:2]
                if min(width, height) < 3:
                    raise ValueError("Imagem pequena demais para calcular o Laplaciano (mínimo 3×3 pixels).")
                factor = min(1.0, max_dimension / max(width, height))
                if factor < 1:
                    image = cv2.resize(image, (max(1, round(width * factor)), max(1, round(height * factor))), interpolation=cv2.INTER_AREA)
                if image.ndim == 2:
                    gray = image
                    color_mode = "grayscale_input"
                elif image.ndim == 3 and image.shape[2] in (3, 4):
                    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
                    color_mode = "grayscale_from_color"
                else:
                    raise ValueError(f"Número de canais não suportado: {image.shape}.")
                score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if not math.isfinite(score):
                    raise ValueError("Pontuação de nitidez não finita.")
                base.update(score=score, analysis={"method": "variance_of_laplacian", "input_size": [width, height],
                    "analysis_size": [gray.shape[1], gray.shape[0]], "max_dimension": max_dimension,
                    "color_mode": color_mode, "computed_at": now_iso()})
                if manual_decision and old.get("sha256") == item.get("sha256"):
                    base.update(status=manual_decision["status"], reason=manual_decision.get("reason", ""), decision_source="manual")
                elif invalidate_selection:
                    base.update(status="UNANALYZED", decision_source="system",
                                reason="Regra anterior invalidada após reanálise; gere e confirme uma nova prévia.")
                    if rule_decision:
                        base["previous_rule_decision"] = rule_decision
                else:
                    base.update(status="ACCEPTED", decision_source="default", reason="Aceita por padrão; nitidez é apenas um indicativo.")
            except Exception as exc:
                base.update(status="ERROR", decision_source="system", reason="Falha ao analisar a imagem.", error=str(exc), current=False)
                if manual_decision or rule_decision:
                    base["preserved_decision"] = manual_decision or rule_decision
                failures.append(relative.as_posix())
            current[image_id] = base

        contract["entries"] = current
        contract["source_manifest"] = source_signature
        contract["analysis_parameters"] = dict(DEFAULT_ANALYSIS, max_dimension=max_dimension)
        contract["analysis_status"] = "PARTIAL" if failures else "SUCCESS"
        contract["analysis_errors"] = failures
        if invalidate_selection:
            contract["threshold"] = {"mode": "none", "value": None, "per_session": {}}
            contract["limit"] = {"max_images": None, "tie_break": "score_desc_then_image_id_asc"}
            contract["selection_notice"] = "Regra anterior invalidada pela reanálise; revise e confirme uma nova proposta. Decisões manuais válidas foram preservadas."
        # New images are discovered on every reconciliation; old decisions whose input no longer exists are dropped.
        saved = _save(root, contract, expected_revision=contract.get("revision", 0))
        _invalidate_reconstruction_history(root, saved["revision"])
        return contract


def set_decision(workspace: Path, project_id: str, image_id: str, *, status: str, reason: str = "") -> dict:
    if status not in VALID_DECISIONS:
        raise ProjectError("Estado deve ser ACEITA ou REJEITADA.")
    root = project_root(workspace, project_id)
    with project_lock(root):
        ensure_reconstruction_idle(root)
        _, _, manifest = open_project(workspace, project_id, lock_held=True)
        contract = _load_contract(root, project_id)
        entry = contract["entries"].get(image_id)
        if not entry or not entry.get("current"):
            raise ProjectError("Imagem não está disponível no inventário atual; reanalise o conjunto.")
        if entry.get("score") is None:
            raise ProjectError("A análise desta imagem está pendente; analise o inventário antes de decidir.")
        if not any(x.get("path") == entry["path"] and x.get("sha256") == entry["sha256"] for x in manifest.get("inputs", {}).get("images", [])):
            raise ProjectError("A imagem foi substituída ou removida do manifest; reanalise antes de decidir.")
        expected = contract.get("revision", 0)
        entry.update(status=status, decision_source="manual", reason=reason.strip() or ("Decisão manual do usuário." if status == "ACCEPTED" else "Rejeitada manualmente."), decided_at=now_iso())
        saved = _save(root, contract, expected_revision=expected)
        _invalidate_reconstruction_history(root, saved["revision"])
        return saved


def preview_proposal(contract: dict, *, mode: str, value: float | int) -> dict:
    """Calcula uma proposta sem gravar; preserva decisões manuais."""
    if mode not in {"absolute_threshold", "relative_threshold", "max_images"}:
        raise ProjectError("Regra desconhecida.")
    if mode in {"absolute_threshold", "relative_threshold"} and (not math.isfinite(float(value)) or float(value) < 0):
        raise ProjectError("O limiar precisa ser um valor finito e não negativo.")
    if mode == "max_images" and (not math.isfinite(float(value)) or float(value) < 0 or not float(value).is_integer()):
        raise ProjectError("O limite precisa ser um número inteiro não negativo.")
    entries = list(contract.get("entries", {}).values())
    valid = [e for e in entries if e.get("current") and e.get("score") is not None]
    if mode in {"absolute_threshold", "relative_threshold"}:
        scores = [e["score"] for e in valid]
        threshold = float(value) if mode == "absolute_threshold" else (float(median(scores) * float(value)) if scores else 0.0)
        threshold_by_session = {session: threshold for session in sorted({e["session"] for e in valid})}
        decisions = {e["image_id"]: e["score"] >= threshold_by_session[e["session"]] for e in valid}
        parameters = {"mode": mode, "value": float(value), "per_session": threshold_by_session}
    else:
        manually_accepted = [e for e in valid if e["decision_source"] == "manual" and e["status"] == "ACCEPTED"]
        if len(manually_accepted) > int(value):
            raise ProjectError(f"O limite ({int(value)}) é menor que {len(manually_accepted)} decisões manuais aceitas; ajuste essas decisões primeiro.")
        ranked = sorted((e for e in valid if not (e["decision_source"] == "manual" and e["status"] == "REJECTED")), key=lambda e: (-e["score"], e["image_id"]))
        pinned = {e["image_id"] for e in manually_accepted}
        keep = set(pinned)
        for e in ranked:
            if len(keep) >= int(value):
                break
            keep.add(e["image_id"])
        decisions = {e["image_id"]: e["image_id"] in keep for e in valid if not (e["decision_source"] == "manual" and e["status"] == "REJECTED")}
        parameters = {"mode": mode, "max_images": int(value), "tie_break": "score_desc_then_image_id_asc"}
    proposed = {}
    for entry in entries:
        if entry.get("image_id") not in decisions:
            continue
        if entry.get("decision_source") == "manual":
            continue
        accepted = decisions[entry["image_id"]]
        rule_label = {"absolute_threshold": "limiar absoluto", "relative_threshold": "limiar relativo", "max_images": "limite de imagens"}[mode]
        proposed[entry["image_id"]] = {"status": "ACCEPTED" if accepted else "REJECTED", "reason": f"Regra: {rule_label}; parâmetro {value}.", "decision_source": "rule"}
    preview = []
    for entry in entries:
        decision = proposed.get(entry["image_id"])
        preview.append({"image_id": entry["image_id"], "path": entry["path"], "session": entry["session"], "score": entry.get("score"),
                        "current_status": entry["status"], "proposed_status": decision["status"] if decision else entry["status"],
                        "preserved_manual": entry.get("decision_source") == "manual"})
    return {"context": {"project_id": contract.get("project_id"), "revision": contract.get("revision", 0),
                         "source_manifest": contract.get("source_manifest"),
                         "analysis_parameters": contract.get("analysis_parameters", {})},
            "parameters": parameters, "decisions": proposed, "preview": preview,
            "accepted_count": sum(1 for row in preview if row["proposed_status"] == "ACCEPTED" and next((e.get("current") for e in entries if e["image_id"] == row["image_id"]), False)),
            "notice": "A regra não garante cobertura angular/geometria; nenhuma ordem de nome é interpretada como vista."}


def apply_proposal(workspace: Path, project_id: str, proposal: dict, *, expected_revision: int) -> dict:
    root = project_root(workspace, project_id)
    with project_lock(root):
        ensure_reconstruction_idle(root)
        _, _, manifest = open_project(workspace, project_id, lock_held=True)
        contract = _load_contract(root, project_id)
        context = proposal.get("context", {})
        if context.get("project_id") != project_id:
            raise ProjectError("A prévia pertence a outro projeto. Gere uma nova prévia neste projeto.")
        if context.get("revision") != expected_revision or contract.get("revision", 0) != expected_revision:
            raise ProjectError("A seleção mudou desde a prévia. Gere uma nova proposta antes de confirmar.")
        if context.get("source_manifest") != contract.get("source_manifest") or inventory_signature(manifest.get("inputs", {}).get("images", [])) != contract.get("source_manifest"):
            raise ProjectError("O inventário mudou desde a prévia. Reanalise as imagens e gere uma nova proposta.")
        if context.get("analysis_parameters") != contract.get("analysis_parameters", {}):
            raise ProjectError("Os parâmetros de análise mudaram desde a prévia. Gere uma nova proposta.")
        for image_id, decision in proposal.get("decisions", {}).items():
            entry = contract["entries"].get(image_id)
            if entry and entry.get("current") and entry.get("decision_source") != "manual":
                entry.update(decision, decided_at=now_iso())
        parameters = proposal.get("parameters", {})
        if parameters.get("mode") in {"absolute_threshold", "relative_threshold"}:
            contract["threshold"] = {"mode": parameters["mode"], "value": parameters["value"], "per_session": parameters.get("per_session", {})}
        elif parameters.get("mode") == "max_images":
            contract["limit"] = {"max_images": parameters["max_images"], "tie_break": parameters["tie_break"]}
        contract["coverage"] = {"grouping": None, "preserved": False, "notice": "Sem agrupamento confiável de vistas; a regra aplicada não garante cobertura angular."}
        contract.pop("selection_notice", None)
        saved = _save(root, contract, expected_revision=expected_revision)
        _invalidate_reconstruction_history(root, saved["revision"])
        return saved
