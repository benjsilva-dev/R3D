import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_m0_creates_and_opens_persistent_project(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)

    assert not app.exception
    assert [item.value for item in app.title] == ["Reconstrução 3D Lab"]
    assert any("SfM" in item.value and "CPU" in item.value for item in app.caption)
    from recon3d.diagnostics import environment_diagnostics

    diagnostic = environment_diagnostics()
    assert "colmap_patch_match_stereo" in diagnostic["dependencies"]
    assert "openmvs_densify_point_cloud" in diagnostic["dependencies"]
    assert diagnostic["dependencies"]["openmvs_densify_point_cloud"]["status"] == "disponível"
    assert diagnostic["dependencies"]["openmvs_densify_point_cloud"]["diagnostic_exit_code"] == 1
    assert diagnostic["dependencies"]["colmap_patch_match_stereo"]["status"] == "indisponível"
    assert len(app.dataframe) >= 1
    assert any(item.label == "Detalhes técnicos do ambiente" for item in app.expander)
    assert any("Crie um projeto" in item.value for item in app.info)

    app.text_input[0].set_value("board_ui")
    app.text_input[1].set_value("Objeto pela interface")
    app.button[0].click().run(timeout=60)
    assert not app.exception
    project_picker = next(item for item in app.selectbox if item.label == "Abrir projeto")
    assert project_picker.value == "board_ui"
    assert any(item.value == "Objeto pela interface" for item in app.header)
    assert (workspace / "board_ui" / "config.json").is_file()
    assert (workspace / "board_ui" / "manifest.json").is_file()

    reopened = AppTest.from_file(str(app_path)).run(timeout=60)
    picker = next(item for item in reopened.selectbox if item.label == "Abrir projeto")
    picker.select("board_ui").run(timeout=60)
    assert not reopened.exception
    assert any(item.value == "Objeto pela interface" for item in reopened.header)

    assert any("Importar conjunto de imagens" in item.value for item in reopened.markdown)
    assert not reopened.get("file_uploader")


def test_streamlit_delete_requires_confirmation(tmp_path, monkeypatch):
    from recon3d.projects import create_project

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    project = create_project(workspace, "excluir", "Projeto de teste")
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    next(item for item in app.selectbox if item.label == "Abrir projeto").select("excluir").run(timeout=60)
    next(item for item in app.button if item.label == "Excluir projeto").click().run(timeout=60)
    assert project.exists()
    assert next(item for item in app.button if item.label == "Confirmar exclusão").disabled
    next(item for item in app.checkbox if "não pode ser desfeita" in item.label).check().run(timeout=60)
    next(item for item in app.button if item.label == "Confirmar exclusão").click().run(timeout=60)
    assert not app.exception
    assert not project.exists()
    assert any("excluído com sucesso" in item.value for item in app.success)
    assert not any("Projeto — criado" in item.value for item in app.success)


def test_streamlit_empty_project_overview_and_stage_navigation(tmp_path, monkeypatch):
    from recon3d.projects import create_project

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    create_project(workspace, "visual_vazio", "Projeto sem imagens")
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    next(item for item in app.selectbox if item.label == "Abrir projeto").select("visual_vazio").run(timeout=60)

    assert not app.exception
    assert any("Visão geral do fluxo" in item.value for item in app.markdown)
    assert any(item.label == "Abrir Seleção de imagens" for item in app.button)
    next(item for item in app.button if item.label == "Abrir Malha").click().run(timeout=60)

    assert not app.exception
    assert next(item for item in app.selectbox if item.label == "Etapa").value == "Malha"
    assert any("Gere uma nuvem esparsa ou densa" in item.value for item in app.info)
    assert any("Poisson usa pontos e normais" in item.value for item in app.info)
    assert not any("Exemplo visual externo" in item.value for item in app.markdown)


def test_streamlit_sparse_model_with_no_associable_registered_camera_is_safe(tmp_path, monkeypatch):
    from recon3d.selection import get_selection

    workspace, project_root, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_no_camera_options_ui")
    _, _, _, selection = get_selection(workspace, "m1_no_camera_options_ui")
    entry = next(iter(selection["entries"].values()))
    run_id = "empty-camera-map"
    run_dir = project_root / "reconstructions" / run_id
    (run_dir / "sparse_text").mkdir(parents=True)
    (run_dir / "inputs.json").write_text(json.dumps({"images": [{
        "name": entry["path"], "source_path": entry["path"], "image_id": entry["image_id"]
    }]}), encoding="utf-8")
    run = {
        "run_id": run_id,
        "selection_revision": selection["revision"],
        "stages": {"sparse": {
            "status": "SUCCESS", "registered_images": 0, "input_count": 1,
            "registration_rate": 0.0, "selected_model": "sparse_text",
            "registered_image_names": [],
            "camera_centers": [],
            "sparse_cloud": {"path": "sparse.ply", "points": 0},
            "models": [{"path": "sparse_text", "registered_images": 0, "points": 0}],
        }},
    }
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (project_root / "reconstructions" / "latest.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")

    app.run(timeout=60)
    next(item for item in app.selectbox if item.label == "Etapa").select("Reconstrução esparsa").run(timeout=60)
    assert not app.exception
    assert not any(item.label == "Inspecionar câmera estimada" for item in app.selectbox)


def test_streamlit_m1_analyzes_imported_image_and_exposes_gallery(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from recon3d.media import validate_media
    from recon3d.projects import create_project, import_image_directory

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    project_root = create_project(workspace, "m1_ui")
    source = tmp_path / "images"
    source.mkdir()
    pixels = np.random.default_rng(14).integers(0, 256, (72, 96, 3), dtype=np.uint8)
    assert cv2.imwrite(str(source / "view one.png"), pixels)
    import_image_directory(workspace, "m1_ui", session="top", source_dir=source,
                           validator=validate_media, limit_bytes=1_000_000)
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    picker = next(item for item in app.selectbox if item.label == "Abrir projeto")
    picker.select("m1_ui").run(timeout=60)
    next(item for item in app.selectbox if item.label == "Etapa").select("Seleção de imagens").run(timeout=60)
    analyze = next(item for item in app.button if item.label == "Analisar / atualizar inventário")
    analyze.click().run(timeout=60)

    assert not app.exception
    assert (project_root / "image_selection.json").is_file()
    assert len(app.get("plotly_chart")) == 1
    persisted = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert len(persisted["accepted_output"]["images"]) == 1
    assert len(app.image) >= 3  # prévia do M0, miniatura da galeria e inspeção detalhada


def _app_with_one_analyzed_image(tmp_path, monkeypatch, project_id):
    import cv2
    import numpy as np

    from recon3d.media import validate_media
    from recon3d.projects import create_project, import_image_directory
    from recon3d.selection import analyze_project

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    project_root = create_project(workspace, project_id)
    source = tmp_path / "images"
    source.mkdir()
    assert cv2.imwrite(str(source / "view.png"), np.random.default_rng(55).integers(0, 256, (72, 96, 3), dtype=np.uint8))
    import_image_directory(workspace, project_id, session="top", source_dir=source,
                           validator=validate_media, limit_bytes=1_000_000)
    analyze_project(workspace, project_id)
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    picker = next(item for item in app.selectbox if item.label == "Abrir projeto")
    picker.select(project_id).run(timeout=60)
    next(item for item in app.selectbox if item.label == "Etapa").select("Seleção de imagens").run(timeout=60)
    return workspace, project_root, app


def test_streamlit_zero_acceptance_keeps_gallery_and_manual_reactivation(tmp_path, monkeypatch):
    workspace, project_root, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_zero_ui")
    reject = next(item for item in app.button if item.label == "Rejeitar")
    reject.click().run(timeout=60)
    persisted = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert persisted["accepted_output"]["images"] == []
    assert any("A seleção está vazia" in item.value for item in app.warning)
    assert any(item.label == "Aceitar / reativar" for item in app.button)
    assert len(app.image) == 2  # duas imagens reais; o antigo SVG esquemático foi removido

    accept = next(item for item in app.button if item.label == "Aceitar / reativar")
    accept.click().run(timeout=60)
    restored = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert len(restored["accepted_output"]["images"]) == 1
    assert not app.exception


def test_streamlit_zero_rule_keeps_gallery_and_allows_reactivation(tmp_path, monkeypatch):
    _, project_root, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_zero_rule_ui")
    rule = next(item for item in app.selectbox if item.label == "Regra")
    rule.select("max_images").run(timeout=60)
    parameter = next(item for item in app.number_input if item.label == "Parâmetro")
    parameter.set_value(0).run(timeout=60)
    preview = next(item for item in app.button if item.label == "Gerar prévia")
    preview.click().run(timeout=60)
    confirm = next(item for item in app.button if item.label == "Confirmar e aplicar proposta")
    confirm.click().run(timeout=60)

    persisted = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert persisted["accepted_output"]["images"] == []
    assert any(item["status"] == "REJECTED" for item in persisted["entries"].values())
    next(item for item in app.button if item.label == "Analisar / atualizar inventário").click().run(timeout=60)
    invalidated = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert invalidated["accepted_output"]["images"] == []
    assert invalidated["limit"]["max_images"] is None
    assert all(item["status"] == "UNANALYZED" for item in invalidated["entries"].values())
    assert next(item for item in app.metric if item.label == "Sem decisão").value == "1"
    assert next(item for item in app.metric if item.label == "Não analisadas").value == "0"
    assert any(item.label == "Aceitar / reativar" for item in app.button)
    accept = next(item for item in app.button if item.label == "Aceitar / reativar")
    accept.click().run(timeout=60)
    restored = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    assert len(restored["accepted_output"]["images"]) == 1


def test_streamlit_counts_failed_entries_and_keeps_them_filterable(tmp_path, monkeypatch):
    workspace, project_root, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_stale_ui")
    persisted = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    relative = next(iter(persisted["entries"].values()))["path"]
    (project_root / relative).unlink()
    app.run(timeout=60)
    analyze = next(item for item in app.button if item.label == "Analisar / atualizar inventário")
    analyze.click().run(timeout=60)

    assert not app.exception
    assert next(item for item in app.metric if item.label == "Desatualizadas").value == "1"
    state_filter = next(item for item in app.selectbox if item.label == "Estado")
    state_filter.select("STALE").run(timeout=60)
    assert any("Arquivo importado ausente" in item.value for item in app.caption) or any("Arquivo importado ausente" in item.value for item in app.warning)
    assert any(item.label == "Aceitar / reativar" for item in app.button)
    assert next(item for item in app.button if item.label == "Aceitar / reativar").proto.disabled


def test_streamlit_counts_analysis_errors_in_gallery(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from recon3d.media import validate_media
    from recon3d.projects import create_project, import_image_directory

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("RECON3D_WORKSPACE", str(workspace))
    project_root = create_project(workspace, "m1_error_ui")
    source = tmp_path / "tiny"
    source.mkdir()
    assert cv2.imwrite(str(source / "tiny.png"), np.full((2, 2), 20, dtype=np.uint8))
    import_image_directory(workspace, "m1_error_ui", session="top", source_dir=source,
                           validator=validate_media, limit_bytes=1_000_000)
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=60)
    next(item for item in app.selectbox if item.label == "Abrir projeto").select("m1_error_ui").run(timeout=60)
    next(item for item in app.selectbox if item.label == "Etapa").select("Seleção de imagens").run(timeout=60)
    next(item for item in app.button if item.label == "Analisar / atualizar inventário").click().run(timeout=60)

    assert not app.exception
    assert next(item for item in app.metric if item.label == "Erros").value == "1"
    assert any("3×3" in item.value for item in app.markdown)
    next(item for item in app.selectbox if item.label == "Estado").select("ERROR").run(timeout=60)
    assert any("Falha ao analisar" in item.value for item in app.caption)


def test_streamlit_invalidates_pending_preview_after_project_switch(tmp_path, monkeypatch):
    from recon3d.projects import create_project

    workspace, _, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_preview_a")
    create_project(workspace, "m1_preview_b")
    next(item for item in app.selectbox if item.label == "Regra").select("max_images").run(timeout=60)
    next(item for item in app.button if item.label == "Gerar prévia").click().run(timeout=60)
    assert any(item.label == "Confirmar e aplicar proposta" for item in app.button)

    next(item for item in app.selectbox if item.label == "Abrir projeto").select("m1_preview_b").run(timeout=60)
    next(item for item in app.selectbox if item.label == "Etapa").select("Seleção de imagens").run(timeout=60)
    assert any("A prévia foi invalidada" in item.value for item in app.warning)
    assert not any(item.label == "Confirmar e aplicar proposta" for item in app.button)


def test_streamlit_draws_relative_threshold_after_preview(tmp_path, monkeypatch):
    import json
    import statistics

    _, project_root, app = _app_with_one_analyzed_image(tmp_path, monkeypatch, "m1_threshold_line_ui")
    # A single-score fixture has an exact, nonzero median and keeps this
    # regression independent from OpenCV's random score values.
    next(item for item in app.button if item.label == "Gerar prévia").click().run(timeout=60)
    assert not app.exception

    chart = app.get("plotly_chart")[0]
    figure = json.loads(chart.proto.spec)
    persisted = json.loads((project_root / "image_selection.json").read_text(encoding="utf-8"))
    scores = [entry["score"] for entry in persisted["entries"].values()
              if entry.get("current") and entry.get("score") is not None]
    expected = statistics.median(scores)
    lines = figure["layout"].get("shapes", [])
    assert any(line["type"] == "line" and line["x0"] == expected and line["x1"] == expected
               for line in lines)
