from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import streamlit as st
import plotly.express as px

from recon3d.diagnostics import environment_diagnostics
from recon3d.jobs import ImportJobManager, get_job_manager
from recon3d.media import MediaError
from recon3d.projects import ProjectBusyError, ProjectError, create_project, delete_project, list_projects, open_project
from recon3d.selection import analyze_project, apply_proposal, get_selection, inventory_signature, preview_proposal, set_decision
from recon3d.reconstruction import get_reconstruction_manager
from recon3d.reconstruction import preview_point_cloud_crop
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

st.set_page_config(page_title="Reconstrução 3D Lab", page_icon="🔬", layout="wide")
st.title("Reconstrução 3D Lab")
st.caption("Selecione imagens, execute SfM e densificação em CPU, trate a nuvem e exporte uma malha.")

WORKSPACE = Path(os.getenv("RECON3D_WORKSPACE", "/workspace/workspace")).resolve()
MAX_IMPORT_GIB = max(0.1, float(os.getenv("RECON3D_MAX_IMPORT_GIB", "2")))
MAX_IMPORT_BYTES = int(MAX_IMPORT_GIB * 1024**3)

STATUS_LABELS = {
    "READY": "Pronto", "ACCEPTED": "Aceita", "REJECTED": "Rejeitada",
    "UNANALYZED": "Pendente", "ERROR": "Erro", "STALE": "Desatualizada",
    "SUCCESS": "Concluída", "PARTIAL": "Concluída parcialmente", "FAILED": "Falhou",
    "CANCELLED": "Cancelada", "INTERRUPTED": "Interrompida", "RUNNING": "Em andamento",
    "QUEUED": "Na fila", "FINALIZING": "Finalizando", "CANCEL_REQUESTED": "Cancelamento solicitado",
    "UNKNOWN": "Não informado", "Todos": "Todos", "PENDING": "Na fila",
}
SOURCE_LABELS = {"default": "padrão", "manual": "manual", "rule": "regra", "system": "sistema"}


def status_label(value: str | None) -> str:
    return STATUS_LABELS.get(value, "Não informado")


def reason_label(value: str | None) -> str:
    text = value or "Sem motivo registrado."
    for code, label in (("relative_threshold", "limiar relativo"), ("absolute_threshold", "limiar absoluto"), ("max_images", "limite de imagens")):
        text = text.replace(code, label)
    return text


def host_path(value: str, *, must_be_dir: bool = False) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path("/workspace") / path
    path = path.resolve()
    try:
        path.relative_to(Path("/workspace").resolve())
    except ValueError as exc:
        raise ProjectError("Caminho do host não montado. Informe um caminho dentro de /workspace; no host, coloque os arquivos no repositório.") from exc
    if must_be_dir and not path.is_dir():
        raise ProjectError(f"Diretório não encontrado no contêiner: {path}")
    if not must_be_dir and not path.is_file():
        raise ProjectError(f"Arquivo não encontrado no contêiner: {path}")
    return path


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_download(path: str, modified_ns: int, size: int) -> bytes:
    return Path(path).read_bytes()


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_cloud_preview(path: str, modified_ns: int, size: int, seed: int = 42, maximum: int = 5000) -> dict:
    import numpy as np
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(path)
    points = np.asarray(cloud.points)
    if not len(points): return {"points": [], "colors": None, "normals": None, "total": 0}
    indices = np.sort(np.random.default_rng(seed).choice(len(points), min(maximum, len(points)), replace=False))
    colors = np.asarray(cloud.colors)
    color_values = ([f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})" for c in colors[indices]]
                    if len(colors) == len(points) else None)
    normals = np.asarray(cloud.normals)
    normal_values = normals[indices].tolist() if len(normals) == len(points) else None
    return {"points": points[indices].tolist(), "colors": color_values, "normals": normal_values, "total": len(points)}


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_mesh_preview(path: str, modified_ns: int, size: int, maximum: int = 10000) -> dict:
    # File identity and decimation limit participate in the cache key. The PLY
    # itself is never modified and no disconnected random face subset is used.
    return simplify_mesh_preview(path, maximum_faces=maximum)


STAGE_EXPLANATIONS = {
    "nitidez": "Nitidez indica a clareza das bordas e detalhes. Imagens desfocadas podem dificultar a identificação de pontos em comum, mas uma pontuação baixa não significa necessariamente que a imagem seja inútil.",
    "correspondencias": "A reconstrução procura detalhes correspondentes em diferentes imagens. Essas associações ajudam a estimar as posições das câmeras e dos pontos no espaço.",
    "cameras_esparsas": "A nuvem esparsa reúne os primeiros pontos estimados; as câmeras mostram de onde cada imagem foi observada. A escala absoluta permanece desconhecida sem uma referência física.",
    "esparsa_densa": "A densificação usa imagens e câmeras calibradas para estimar mais pontos na superfície. Uma nuvem mais densa não garante, por si só, maior precisão.",
    "caixa_recorte": "O recorte mantém os pontos dentro de uma região escolhida. A prévia permite inspecionar o que será removido antes de salvar outra versão.",
    "normais_superficie": "As normais indicam a orientação local da superfície. Poisson usa pontos e normais para estimar uma malha e pode preencher regiões que não foram observadas.",
    "malha_simplificacao": "A simplificação reduz o número de faces; a suavização reduz irregularidades. Ambas podem apagar detalhes e não recuperam partes ausentes.",
    "aparencia": "A cor pode ser armazenada em cada vértice da malha. Isso é diferente de uma textura UV; áreas sem amostra próxima não têm cor observada conhecida.",
}


def show_stage_explanation(name: str) -> None:
    st.info(STAGE_EXPLANATIONS[name])


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_point_errors(path: str, modified_ns: int, size: int) -> dict:
    values = read_colmap_point_reprojection_errors(path)
    return {"values": values, "summary": summarize_reprojection_errors(values)}


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_verified_pairs(path: str, modified_ns: int, size: int) -> list[dict]:
    return list_verified_match_pairs(path)


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_model_observation_counts(path: str, modified_ns: int, size: int) -> dict | None:
    return read_colmap_model_observation_counts(path)


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_verified_pair_image(database: str, database_mtime: int, database_size: int,
                                image_directory: str, image_1: str, image_2: str) -> tuple[bytes, dict]:
    import io
    image, metadata = render_verified_match_pair(database, image_directory, image_1, image_2)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue(), metadata


with st.sidebar:
    st.header("Projeto")
    projects = list_projects(WORKSPACE)
    preferred = st.session_state.pop("created_project_preselect", None)
    if preferred:
        st.session_state["project_selector"] = preferred
    active = st.selectbox("Abrir projeto", ["—"] + projects, key="project_selector")
    if preferred and preferred != "—":
        st.success(f"Projeto {preferred} criado e aberto.")
    with st.form("create_project_form", clear_on_submit=True):
        new_id = st.text_input("Novo identificador", placeholder="objeto_001", max_chars=64)
        new_title = st.text_input("Nome do projeto", placeholder="Objeto de exemplo")
        create_clicked = st.form_submit_button("Criar projeto", type="primary")
    if create_clicked:
        try:
            created = create_project(WORKSPACE, new_id.strip(), new_title.strip() or None)
            st.session_state.created_project_preselect = created.name
            st.rerun()
        except (ProjectError, OSError) as exc:
            st.error(str(exc))
    st.divider()
    st.caption(f"Limite por importação: {MAX_IMPORT_GIB:g} GiB. Os projetos são salvos no computador.")

st.subheader("Diagnóstico do ambiente")
with st.spinner("Consultando ferramentas e capacidades do contêiner…"):
    diagnostics = environment_diagnostics()
dependencies = diagnostics["dependencies"]
tool_summary = [
    {"Ferramenta": "COLMAP · SfM CPU", "Estado": dependencies["colmap"].get("status"), "Versão": dependencies["colmap"].get("version", "—")},
    {"Ferramenta": "COLMAP · denso", "Estado": dependencies["colmap_patch_match_stereo"].get("status"), "Limitação": dependencies["colmap_patch_match_stereo"].get("reason", "—")},
    {"Ferramenta": "OpenMVS · importador", "Estado": dependencies["openmvs_interface_colmap"].get("status"), "Versão": dependencies["openmvs_interface_colmap"].get("version", "—")},
    {"Ferramenta": "OpenMVS · densificação CPU", "Estado": dependencies["openmvs_densify_point_cloud"].get("status"), "Versão": dependencies["openmvs_densify_point_cloud"].get("version", "—")},
    {"Ferramenta": "OpenCV", "Estado": dependencies["opencv_python"].get("status"), "Versão": dependencies["opencv_python"].get("version", "—")},
]
st.dataframe(tool_summary, width="stretch", hide_index=True)
st.caption(f"Ambiente: Python {diagnostics['runtime']['python']} · GPU {diagnostics['runtime']['gpu']['status']}. {diagnostics['interpretation']}")
with st.expander("Detalhes técnicos do ambiente", expanded=False):
    st.json(diagnostics)
    st.caption(diagnostics["interpretation"])

if active == "—":
    if st.session_state.pop("project_deleted", False):
        st.success("Projeto excluído com sucesso.")
    st.info("Crie um projeto ou selecione um existente na barra lateral para importar mídias.")
    st.stop()

jobs: ImportJobManager = get_job_manager(WORKSPACE)
latest_job = jobs.latest(active)
if latest_job and latest_job.get("status") in jobs.ACTIVE:
    @st.fragment(run_every="1s")
    def render_active_job():
        current = jobs.latest(active)
        if not current or current.get("status") not in jobs.ACTIVE:
            st.rerun()
        st.subheader("Importação em andamento")
        st.caption(f"Importação `{current['job_id']}` · {current.get('stage')}")
        progress_data = current.get("progress", {})
        if progress_data.get("bytes_total"):
            st.progress(float(progress_data.get("fraction", 0.0)), text=f"{progress_data.get('bytes_done', 0):,} / {progress_data['bytes_total']:,} bytes")
        else:
            st.progress(float(progress_data.get("fraction", 0.0)), text=current.get("message", "Preparando importação"))
        st.write(current.get("message", ""))
        if current.get("status") == "CANCEL_REQUESTED":
            st.info("Cancelamento solicitado. Arquivos em staging serão removidos antes de finalizar.")
        elif jobs.can_cancel(current["job_id"]) and current.get("status") != "FINALIZING" and st.button("Cancelar importação", key=f"cancel-{current['job_id']}"):
            jobs.cancel(active, current["job_id"])
        elif not jobs.can_cancel(current["job_id"]):
            st.info("A operação está sendo executada por outro processo; o lock impede importações duplicadas, mas o cancelamento remoto não está disponível.")

    render_active_job()
    st.stop()

if latest_job and latest_job.get("status") == "INTERRUPTED":
    st.warning(latest_job.get("message", "A importação foi interrompida; a recuperação removeu os arquivos não publicados."))
    if latest_job.get("retry_available") and latest_job.get("type") == "image_directory" and st.button("Reexecutar importação interrompida", key=f"retry-{latest_job['job_id']}"):
        try:
            jobs.retry(active, latest_job, limit_bytes=MAX_IMPORT_BYTES)
            st.rerun()
        except ProjectError as exc:
            st.error(str(exc))
if latest_job and latest_job.get("status") in {"FAILED", "CANCELLED"}:
    st.error(f"Última importação: {status_label(latest_job.get('status'))} · {latest_job.get('error') or latest_job.get('message')}")
elif latest_job and latest_job.get("status") in {"SUCCESS", "PARTIAL"}:
    st.success(f"Última importação: {status_label(latest_job['status'])} · {latest_job.get('message', '')}")

try:
    root, config, manifest = open_project(WORKSPACE, active)
except (ProjectBusyError, ProjectError) as exc:
    st.error(str(exc))
    st.stop()

st.header(manifest.get("title", active))
st.caption(f"ID `{active}` · criado em {manifest.get('created_at')} · atualizado em {manifest.get('updated_at')}")


@st.dialog("Excluir projeto")
def confirm_delete_project(project_id: str, title: str):
    st.warning(f"Excluir ‘{title}’ apagará permanentemente o projeto, as imagens importadas e seus resultados. As imagens originais fora do projeto serão preservadas.")
    confirmed = st.checkbox("Entendo que essa ação não pode ser desfeita.")
    if st.button("Confirmar exclusão", type="primary", disabled=not confirmed):
        try:
            delete_project(WORKSPACE, project_id)
            st.session_state.created_project_preselect = "—"
            st.session_state.project_deleted = True
            st.session_state.pop("selection_proposal", None)
            st.session_state.pop("selection_proposal_choice", None)
            st.rerun()
        except (ProjectError, OSError) as exc:
            st.error(str(exc))


if st.button("Excluir projeto", key="delete-project"):
    confirm_delete_project(active, manifest.get("title", active))
project_images = manifest.get("inputs", {}).get("images", [])
project_metrics = st.columns(2)
project_metrics[0].metric("Imagens importadas", len(project_images))
project_metrics[1].metric("Estado do projeto", status_label(manifest.get("status")))

overview_selection = {}
try:
    overview_selection = json.loads((root / "image_selection.json").read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    pass
overview_run = {}
try:
    pointer = json.loads((root / "reconstructions" / "latest.json").read_text(encoding="utf-8"))
    overview_run = json.loads((root / "reconstructions" / pointer["run_id"] / "run.json").read_text(encoding="utf-8"))
except (OSError, KeyError, json.JSONDecodeError):
    pass
overview_stages = overview_run.get("stages", {})
overview_images = len(project_images)
overview_accepted = overview_selection.get("accepted_output", {}).get("images", [])
overview_selection_stale = bool(overview_selection) and overview_selection.get("source_manifest") != inventory_signature(project_images)
overview_run_stale = bool(overview_run) and overview_run.get("selection_revision") != overview_selection.get("revision")
st.markdown("### Visão geral do fluxo")
st.caption("Use os botões para abrir uma etapa. Contagens e estados vêm do projeto e da última execução persistida; diagramas conceituais estão identificados nas etapas.")
nav_sections = ["Projeto e conjuntos", "Seleção de imagens", "Diagnóstico de imagens", "Arquivos persistidos", "Reconstrução esparsa", "Nuvem densa", "Tratamento da nuvem", "Malha", "Resultados"]
nav_key = f"recon-nav-{active}"
pending_nav = st.session_state.pop("recon-pending-nav", None)
if pending_nav in nav_sections:
    st.session_state[nav_key] = pending_nav
overview_cards = [
    ("Imagens", "Seleção de imagens", (f"{len(overview_accepted)} aceitas / {overview_images} importadas" if overview_selection else f"{overview_images} importadas · seleção não analisada") + (" · desatualizada" if overview_selection_stale else ""), "selection"),
    ("Câmeras e pontos", "Reconstrução esparsa", f"{overview_stages.get('sparse', {}).get('registered_images', 0)} registradas · {overview_stages.get('sparse', {}).get('sparse_cloud', {}).get('points', 0):,} pontos" if overview_stages.get("sparse", {}).get("status") == "SUCCESS" else status_label(overview_stages.get("sparse", {}).get("status")), "sparse"),
    ("Nuvem densa", "Nuvem densa", f"{overview_stages.get('dense', {}).get('dense_cloud', {}).get('points', 0):,} pontos" if overview_stages.get("dense", {}).get("status") == "SUCCESS" else status_label(overview_stages.get("dense", {}).get("status")), "dense"),
    ("Tratamento", "Tratamento da nuvem", f"{overview_stages.get('process', {}).get('output_points', 0):,} pontos · versão {overview_stages.get('process', {}).get('version', '—')}" if overview_stages.get("process", {}).get("status") == "SUCCESS" else status_label(overview_stages.get("process", {}).get("status")), "process"),
    ("Malha", "Malha", f"{overview_stages.get('mesh', {}).get('faces', 0):,} faces" if overview_stages.get("mesh", {}).get("status") == "SUCCESS" else status_label(overview_stages.get("mesh", {}).get("status")), "mesh"),
    ("Resultados", "Resultados", "Versões e downloads preservados" if overview_run else "Nenhuma reconstrução persistida", "results"),
]
for start in (0, 3):
    columns = st.columns(3)
    for col, (title, destination, summary, key) in zip(columns, overview_cards[start:start + 3]):
        with col:
            st.markdown(f"**{title}**")
            st.caption(summary)
            if st.button(f"Abrir {destination}", key=f"overview-{key}-{active}", use_container_width=True):
                st.session_state["recon-pending-nav"] = destination
                st.rerun()
if overview_run:
    overview_run_dir = root / "reconstructions" / overview_run.get("run_id", "")
    overview_artifacts = []
    sparse_preview_info = overview_stages.get("sparse", {}).get("sparse_cloud", {})
    dense_preview_info = overview_stages.get("dense", {}).get("dense_cloud", {})
    process_preview_info = overview_stages.get("process", {})
    mesh_preview_info = overview_stages.get("mesh", {})
    for title, relative in (
        ("Esparsa", sparse_preview_info.get("path")),
        ("Densa", dense_preview_info.get("path")),
        ("Tratada", f"processed/v{int(process_preview_info.get('version', 0)):03d}/{process_preview_info.get('output', '')}" if process_preview_info.get("output") else None),
        ("Malha", f"mesh/{mesh_preview_info.get('output', '')}" if mesh_preview_info.get("output") else None),
    ):
        if not relative:
            continue
        artifact = (overview_run_dir / relative).resolve()
        if overview_run_dir.resolve() in artifact.parents and artifact.is_file():
            overview_artifacts.append((title, artifact, title == "Malha" and bool(mesh_preview_info.get("stale"))))
    show_overview_previews = st.checkbox("Carregar miniaturas 3D reais", value=False, key=f"overview-previews-{active}",
                                         help="As prévias interativas de nuvens e malha carregam quando você pede; os artefatos completos não são alterados.")
    if overview_artifacts and show_overview_previews:
        with st.expander("Miniaturas dos artefatos reais da execução", expanded=True):
            import numpy as np
            import plotly.graph_objects as go
            for batch_start in range(0, len(overview_artifacts), 3):
                thumb_columns = st.columns(min(3, len(overview_artifacts) - batch_start))
                for col, (title, artifact, stale) in zip(thumb_columns, overview_artifacts[batch_start:batch_start + 3]):
                    stat = artifact.stat()
                    with col:
                        st.caption(f"Resultado real · {title}" + (" · desatualizado" if stale else ""))
                        try:
                            if title == "Malha":
                                preview = _cached_mesh_preview(str(artifact), stat.st_mtime_ns, stat.st_size, maximum=2000)
                                vertices = np.asarray(preview["vertices"], dtype=float)
                                faces = np.asarray(preview["triangles"], dtype=int)
                                trace = go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], color="#9eb9c6", opacity=1)
                                total = preview["total_faces"]
                                caption = f"QEM · {len(faces):,}/{total:,} faces · amostra visual simplificada"
                            else:
                                preview = _cached_cloud_preview(str(artifact), stat.st_mtime_ns, stat.st_size, maximum=700)
                                points = np.asarray(preview["points"], dtype=float)
                                trace = go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", marker={"size": 2, "color": preview["colors"] or "#3d8498"})
                                caption = f"{len(points):,}/{preview['total']:,} pontos · amostra determinística"
                            chart = go.Figure(data=[trace])
                            chart.update_layout(height=230, margin={"l": 0, "r": 0, "t": 4, "b": 0}, scene={"aspectmode": "data"})
                            st.plotly_chart(chart, width="stretch", key=f"overview-artifact-{active}-{title}")
                            st.caption(caption)
                        except (MeshPreviewError, OSError, ValueError) as exc:
                            st.info(f"Miniatura indisponível: {exc}. O arquivo integral continua disponível na etapa Resultados.")
if "dog" in (active + " " + manifest.get("title", "")).casefold() and overview_images == 60:
    registered = overview_stages.get("sparse", {}).get("registered_images")
    selection_entries = overview_selection.get("entries", {}).values()
    manual_rejected = sum(item.get("status") == "REJECTED" and item.get("decision_source") == "manual" for item in selection_entries)
    default_accepted = sum(item.get("status") == "ACCEPTED" and item.get("decision_source") == "default" for item in overview_selection.get("entries", {}).values())
    st.info(f"Neste experimento THU-MVS Dog, {manual_rejected} de 60 imagens foram rejeitadas manualmente e {default_accepted} permaneceram aceitas por padrão. {registered if registered is not None else 'Ainda sem SfM'} registradas não comprova cobertura integral nem observação de 360° do objeto.")
if overview_run_stale:
    st.warning("A última reconstrução foi feita com outra revisão da seleção. Seus artefatos permanecem disponíveis, mas não representam a seleção atual.")
with st.expander("Prévia de uma imagem real deste projeto", expanded=False):
    accepted_paths = [item.get("path") if isinstance(item, dict) else item for item in overview_accepted]
    first_image = next((root / value for value in accepted_paths if isinstance(value, str) and (root / value).is_file()), None)
    if first_image:
        st.image(str(first_image), caption="Imagem original persistida do conjunto selecionado; não é uma reconstrução 3D.", width=360)
    else:
        st.caption("Nenhuma imagem aceita disponível para miniatura. Importe imagens e/ou atualize a seleção.")
active_section = st.selectbox("Etapa", nav_sections, key=nav_key)

if active_section == "Projeto e conjuntos":
    st.markdown("#### Importar conjunto de imagens")
    st.write("Informe a pasta que contém as imagens JPG ou PNG. Os arquivos originais serão preservados.")
    datasets_root = WORKSPACE / "datasets"
    image_folders = sorted(path for path in datasets_root.glob("*/imagens/*") if path.is_dir()) if datasets_root.is_dir() else []
    folder_choices = ["Informar caminho manualmente"] + [str(path.relative_to(datasets_root)) for path in image_folders]
    selected_folder = st.selectbox("Escolher pasta de imagens", folder_choices, index=1 if image_folders else 0, help="Escolha um dos conjuntos encontrados ou informe outro caminho manualmente.")
    if selected_folder == "Informar caminho manualmente":
        image_path = st.text_input("Caminho da pasta", placeholder="/workspace/workspace/datasets/thu_mvs_dog/imagens/dog_images", help="O caminho precisa estar disponível dentro da pasta do projeto no aplicativo.")
    else:
        image_path = str(datasets_root / selected_folder)
    if st.button("Importar imagens da pasta", disabled=not image_path.strip()):
        try:
            directory = host_path(image_path, must_be_dir=True)
            jobs.enqueue_images(active, session="top", source_dir=directory, limit_bytes=MAX_IMPORT_BYTES)
            st.rerun()
        except (ProjectError, OSError) as exc:
            st.error(str(exc))
    st.info("As imagens devem representar uma mesma cena rígida.")

if active_section == "Seleção de imagens":
    st.subheader("Avaliação e seleção persistente")
    st.markdown("### Explicação e exemplo")
    show_stage_explanation("nitidez")
    st.write("A variância do Laplaciano é um indicador de nitidez; ela não confirma correspondências, poses nem sucesso da reconstrução. Imagens permanecem aceitas por padrão até uma regra ou decisão explícita.")
    try:
        root, _, current_manifest, selection = get_selection(WORKSPACE, active)
        imported = current_manifest.get("inputs", {}).get("images", [])
        if not imported:
            st.info("Este projeto ainda não tem imagens importadas. A seleção vazia é válida; a reconstrução exige imagens aceitas.")
        st.markdown("### Configurações e ações")
        control_a, control_b = st.columns([1, 3])
        with control_a:
            max_dimension = st.number_input("Maior dimensão de análise (px)", min_value=64, max_value=4096,
                                            value=int(selection.get("analysis_parameters", {}).get("max_dimension", 1024)), step=64)
        with control_b:
            st.caption("Imagens maiores são reduzidas proporcionalmente com INTER_AREA; escala e dimensões resultantes são registradas. Escala de cinza e coloridas são aceitas.")
        if st.button("Analisar / atualizar inventário", key="selection-analyze", disabled=not imported):
            try:
                with st.spinner("Validando arquivos e calculando nitidez…"):
                    analyze_project(WORKSPACE, active, max_dimension=int(max_dimension))
                st.rerun()
            except (ProjectError, OSError) as exc:
                st.error(str(exc))

        entries = list(selection.get("entries", {}).values())
        analysis_parameters = selection.get("analysis_parameters", {})
        inventory_changed = selection.get("source_manifest") is not None and selection.get("source_manifest") != inventory_signature(imported)
        parameters_changed = selection.get("source_manifest") is not None and int(analysis_parameters.get("max_dimension", 1024)) != int(max_dimension)
        requested_parameters = dict(analysis_parameters, max_dimension=int(max_dimension))
        pending_proposal = st.session_state.get("selection_proposal")
        if pending_proposal:
            context = pending_proposal.get("context", {})
            prior_choice = st.session_state.get("selection_proposal_choice", {})
            current_choice = {"mode": st.session_state.get("sel-proposal-mode", "relative_threshold"),
                              "value": st.session_state.get("sel-proposal-value")}
            context_changed = (context.get("project_id") != active
                               or context.get("revision") != selection.get("revision", 0)
                               or context.get("source_manifest") != inventory_signature(imported)
                               or context.get("analysis_parameters") != requested_parameters
                               or prior_choice != current_choice)
            if context_changed:
                st.session_state.pop("selection_proposal", None)
                st.session_state.pop("selection_proposal_choice", None)
                pending_proposal = None
                st.warning("A prévia foi invalidada por mudança de projeto, inventário, parâmetros ou seleção. Gere outra antes de confirmar.")
        pending_scores = any(item.get("score") is None and item.get("status") not in {"ERROR", "STALE"} for item in entries)
        analysis_stale = inventory_changed or parameters_changed or pending_scores
        if analysis_stale:
            reasons = []
            if inventory_changed or pending_scores:
                reasons.append("inventário de imagens alterado ou ainda sem análise")
            if parameters_changed:
                reasons.append("parâmetros de análise diferentes dos escores persistidos")
            st.warning("Análise desatualizada: " + "; ".join(reasons) + ". Reanalise antes de confiar nos escores ou propor uma filtragem.")
        st.markdown("### Resultados da análise e faixa de nitidez")
        counts = {state: sum(1 for item in entries if item.get("status") == state)
                  for state in ("ACCEPTED", "REJECTED", "ERROR", "STALE")}
        counts["NOT_ANALYZED"] = sum(1 for item in entries if item.get("score") is None and item.get("status") not in {"ERROR", "STALE"})
        counts["UNDECIDED"] = sum(1 for item in entries if item.get("status") == "UNANALYZED" and item.get("score") is not None)
        metrics = st.columns(6)
        for col, label, key in zip(metrics, ("Aceitas", "Rejeitadas", "Sem decisão", "Não analisadas", "Erros", "Desatualizadas"),
                                   ("ACCEPTED", "REJECTED", "UNDECIDED", "NOT_ANALYZED", "ERROR", "STALE")):
            col.metric(label, counts[key])
        if not entries and imported:
            st.info("O inventário ainda não foi analisado. Inicie a análise para gerar pontuações e miniaturas.")
        if not selection.get("accepted_output", {}).get("images"):
            st.warning("A seleção está vazia; isso é válido durante a edição, mas a reconstrução exige imagens aceitas.")
        if entries:
            scores = [float(item["score"]) for item in entries if item.get("current") and item.get("score") is not None]
            if scores:
                import plotly.graph_objects as go
                import numpy as np
                histogram = go.Figure()
                for state, label, color in (("ACCEPTED", "Aceitas", "#168c74"), ("REJECTED", "Rejeitadas", "#c95c54"), ("UNANALYZED", "Sem decisão", "#536b96")):
                    values = [float(item["score"]) for item in entries if item.get("current") and item.get("score") is not None and item.get("status") == state]
                    if values:
                        histogram.add_trace(go.Histogram(x=values, name=label, marker_color=color,
                                                         nbinsx=min(30, max(5, int(len(scores) ** 0.5))), opacity=0.72))
                histogram.update_layout(barmode="overlay", title="Escores atuais por decisão · variância do Laplaciano (unidades relativas)",
                                        xaxis_title="Pontuação calculada na escala de análise", yaxis_title="Quantidade de imagens", legend_title="Estado")
                threshold = selection.get("threshold") or {}
                resolved_lines = threshold_display_lines(selection, entries, pending_proposal)
                for item in resolved_lines["confirmed"]:
                    histogram.add_vline(x=item["value"], line_dash="dash", line_color="#1b4d89",
                                        annotation_text=f"Confirmado · {item['value']:.3f}")
                for item in resolved_lines["proposed"]:
                    histogram.add_vline(x=item["value"], line_dash="dot", line_color="#d97732",
                                        annotation_text=f"Proposto · {item['value']:.3f}")
                st.plotly_chart(histogram, width="stretch")
                if resolved_lines["confirmed"]:
                    per_session_values = threshold.get("per_session") or {}
                    distinct_session_cutoffs = {float(value) for value in per_session_values.values()
                                                if isinstance(value, (int, float)) and math.isfinite(value)}
                    rule = ("relativo por sessão" if threshold.get("mode") == "relative_threshold" and len(distinct_session_cutoffs) > 1
                            else {"relative_threshold": "relativo à mediana global (legado)", "absolute_threshold": "absoluto"}.get(threshold.get("mode"), "confirmado"))
                    value_label = threshold.get("value")
                    st.caption(f"Limiar confirmado {rule} · parâmetro {value_label}. Linhas usam valores por sessão persistidos; contratos legados relativos sem esses valores reconstroem a mediana global atual.")
                elif resolved_lines["confirmed_incomplete"]:
                    st.caption("Não foi possível reconstruir todos os limiares confirmados por grupo. As linhas ausentes não são presumidas.")
                elif not pending_proposal:
                    st.caption("Não há limiar de nitidez confirmado. A pontuação depende do conteúdo, escala e resolução da análise; não mede correspondências nem qualidade 3D.")
                if resolved_lines["proposed"] and pending_proposal:
                    proposal_parameters = pending_proposal.get("parameters", {})
                    proposal_rule = {"relative_threshold": "relativo à mediana global", "absolute_threshold": "absoluto"}.get(proposal_parameters.get("mode"), "proposto")
                    st.caption(f"Limiar proposto {proposal_rule} · parâmetro {proposal_parameters.get('value', '—')}. Linhas na posição dos escores efetivos.")
                if resolved_lines["proposed_incomplete"]:
                    st.caption("A proposta não contém limiares suficientes para todos os grupos e não foi desenhada como uma linha única.")
            else:
                st.info("Ainda não há escores para exibir no gráfico.")

            filter_cols = st.columns([1, 2, 2])
            st.markdown("### Galeria e inspeção")
            status_filter = filter_cols[0].selectbox("Estado", ["Todos", "ACCEPTED", "REJECTED", "UNANALYZED", "ERROR", "STALE"], format_func=status_label, key="sel-status-filter")
            name_filter = filter_cols[1].text_input("Nome/caminho contém", key="sel-name-filter")
            reason_filter = filter_cols[2].text_input("Motivo contém", key="sel-reason-filter")
            score_filter = st.checkbox("Filtrar por intervalo de escore", key="sel-score-enabled", value=False)
            filtered = [item for item in entries
                        if (status_filter == "Todos" or item.get("status") == status_filter)
                        and name_filter.casefold() in item.get("path", "").casefold()
                        and reason_filter.casefold() in item.get("reason", "").casefold()]
            if score_filter and scores:
                lower = min(scores); upper = max(scores)
                score_range = st.slider("Intervalo de escore", min_value=float(lower), max_value=float(upper),
                                         value=(float(lower), float(upper)), key="sel-score-range") if lower < upper else (lower, upper)
                filtered = [item for item in filtered if item.get("score") is not None and score_range[0] <= item["score"] <= score_range[1]]
                st.caption("Este intervalo filtra a galeria; não altera aceitação nem rejeição.")
            page_size = 12
            page_count = max(1, (len(filtered) + page_size - 1) // page_size)
            page = st.number_input("Página da galeria", min_value=1, max_value=page_count, value=1, step=1, key="sel-page")
            st.caption(f"Exibindo {min(len(filtered), page_size)} de {len(filtered)} imagens filtradas · revisão {selection.get('revision', 0)}")
            page_items = filtered[(int(page) - 1) * page_size:int(page) * page_size]
            for row_start in range(0, len(page_items), 3):
                cols = st.columns(3)
                for col, item in zip(cols, page_items[row_start:row_start + 3]):
                    with col:
                        image_path = root / item["path"]
                        if image_path.is_file():
                            st.image(str(image_path), caption=item['path'], width="stretch")
                        else:
                            st.warning(f"Prévia indisponível · {item['path']}")
                        score_label = f"{item['score']:.3f}" if item.get("score") is not None else (item.get("error") or "sem escore")
                        validation = item.get("validation", {})
                        analysis = item.get("analysis") or {}
                        dimensions = analysis.get("input_size") or ([validation.get("width"), validation.get("height")] if validation else None)
                        size_text = f"{item['size_bytes'] / 1024:.1f} KiB" if item.get("size_bytes") is not None else "tamanho indisponível"
                        dimensions_text = f"{dimensions[0]} × {dimensions[1]} px" if dimensions and all(dimensions) else "dimensões indisponíveis"
                        st.markdown(f"**{status_label(item['status'])}** · escore {score_label} · {dimensions_text} · {size_text} · decisão: {SOURCE_LABELS.get(item.get('decision_source'), 'não informada')}")
                        st.caption(reason_label(item.get("reason")))
            available = filtered
            if available:
                option_by_id = {item["image_id"]: item for item in available}
                chosen_id = st.selectbox("Inspecionar / decidir imagem", list(option_by_id),
                                         format_func=lambda key: option_by_id[key]['path'], key="sel-selected-image")
                chosen = option_by_id[chosen_id]
                if chosen.get("status") in {"ERROR", "STALE"}:
                    st.warning(f"{chosen.get('reason', 'Imagem indisponível.')} {chosen.get('error', '')}")
                    st.info("Restaure a cópia importada ou importe uma cópia válida e reanalise o inventário.")
                if (root / chosen["path"]).is_file():
                    if len(available) > 1:
                        comparison = [item for item in available if item["image_id"] != chosen_id]
                        comparison_by_id = {item["image_id"]: item for item in comparison}
                        comparison_id = st.selectbox("Comparar com outra imagem", list(comparison_by_id),
                                                     format_func=lambda key: comparison_by_id[key]["path"], key="sel-comparison-image")
                        compared = comparison_by_id[comparison_id]
                        image_cols = st.columns(2)
                        for col, candidate in zip(image_cols, (chosen, compared)):
                            candidate_path = root / candidate["path"]
                            if candidate_path.is_file():
                                candidate_score = f"{candidate['score']:.3f}" if candidate.get("score") is not None else "sem escore"
                                with col:
                                    st.image(str(candidate_path), caption=f"{candidate['path']} · {status_label(candidate['status'])} · escore {candidate_score}", width="stretch")
                            else:
                                col.warning(f"Imagem ausente: {candidate['path']}")
                    else:
                        st.image(str(root / chosen["path"]), caption=chosen["path"], width=520)
                with st.expander("Detalhes técnicos da imagem", expanded=False):
                    st.write(f"SHA-256: `{chosen.get('sha256', '—')}`")
                    st.write(f"Parâmetros da análise: {chosen.get('analysis') or 'não analisada'}")
                reason = st.text_input("Motivo da decisão manual (opcional)", key=f"sel-reason-{chosen_id}")
                accept_col, reject_col = st.columns(2)
                for col, label, decision in ((accept_col, "Aceitar / reativar", "ACCEPTED"), (reject_col, "Rejeitar", "REJECTED")):
                    if col.button(label, key=f"sel-{decision}-{chosen_id}", disabled=analysis_stale or not chosen.get("current") or chosen.get("score") is None):
                        try:
                            set_decision(WORKSPACE, active, chosen_id, status=decision, reason=reason)
                            st.rerun()
                        except (ProjectError, OSError) as exc:
                            st.error(str(exc))

            st.markdown("#### Proposta de filtragem ou limite")
            st.caption("A prévia não grava alterações. Confirme explicitamente para aplicar; decisões manuais são preservadas. Sem grupos de vista confiáveis, limite por escore não promete cobertura angular.")
            proposal_col, value_col, action_col = st.columns([2, 1, 1])
            st.markdown("### Propostas e exportação")
            proposal_mode = proposal_col.selectbox("Regra", ["relative_threshold", "absolute_threshold", "max_images"],
                                                  format_func=lambda x: {"relative_threshold": "Limiar relativo à mediana", "absolute_threshold": "Limiar absoluto", "max_images": "Limite total de imagens"}[x], key="sel-proposal-mode")
            proposal_value = value_col.number_input("Parâmetro", min_value=0.0, value=1.0 if proposal_mode == "relative_threshold" else (100.0 if proposal_mode == "absolute_threshold" else float(len(scores))), step=0.1 if proposal_mode != "max_images" else 1.0, key="sel-proposal-value")
            if action_col.button("Gerar prévia", key="sel-proposal-preview", disabled=analysis_stale):
                try:
                    effective_value = int(proposal_value) if proposal_mode == "max_images" else float(proposal_value)
                    st.session_state.selection_proposal = preview_proposal(selection, mode=proposal_mode, value=effective_value)
                    st.session_state.selection_proposal_choice = {"mode": proposal_mode, "value": proposal_value}
                    # The histogram is rendered above this control. Rerun once so
                    # its dashed proposal line uses the newly computed parameters.
                    st.rerun()
                except ProjectError as exc:
                    st.error(str(exc))
            proposal = st.session_state.get("selection_proposal")
            if proposal:
                st.info(proposal["notice"])
                st.write(f"Prévia: {proposal['accepted_count']} aceitas · {len(proposal['decisions'])} decisões de regra; decisões manuais preservadas.")
                preview_rows = [{"Imagem": row["path"], "Nitidez": row.get("score"),
                                 "Estado atual": status_label(row["current_status"]),
                                 "Estado proposto": status_label(row["proposed_status"]),
                                 "Decisão manual preservada": "Sim" if row["preserved_manual"] else "Não"}
                                for row in proposal["preview"]]
                st.dataframe(preview_rows, width="stretch", hide_index=True)
                if st.button("Confirmar e aplicar proposta", type="primary", key="sel-proposal-apply", disabled=analysis_stale):
                    try:
                        apply_proposal(WORKSPACE, active, proposal, expected_revision=proposal["context"]["revision"])
                        st.session_state.pop("selection_proposal", None)
                        st.session_state.pop("selection_proposal_choice", None)
                        st.rerun()
                    except (ProjectError, OSError) as exc:
                        st.session_state.pop("selection_proposal", None)
                        st.session_state.pop("selection_proposal_choice", None)
                        st.error(str(exc))
                        st.info("Gere uma nova prévia após atualizar o projeto.")
            _, _, _, latest_selection = get_selection(WORKSPACE, active)
            st.markdown("#### Saída aceita para consumo futuro")
            accepted_output = latest_selection["accepted_output"]
            output_stale = bool(imported) and latest_selection.get("source_manifest") != inventory_signature(imported)
            if latest_selection.get("selection_notice"):
                st.warning(latest_selection["selection_notice"])
            if output_stale:
                st.warning("A saída aceita pertence ao inventário anterior. Reanalise antes de exportar ou usar a seleção.")
            st.metric("Imagens aceitas", len(accepted_output.get("images", [])))
            st.caption("A exportação contém caminhos relativos e SHA-256 exatos; a reconstrução valida essa lista antes de iniciar.")
            st.download_button("Baixar seleção JSON", data=json.dumps(accepted_output, ensure_ascii=False, indent=2),
                               file_name=f"{active}-imagens-aceitas.json", mime="application/json", key="selection-download",
                               disabled=output_stale)
            with st.expander("Detalhes técnicos da saída", expanded=False):
                st.json(accepted_output)
    except (ProjectBusyError, ProjectError, OSError) as exc:
        st.error(str(exc))

if active_section == "Diagnóstico de imagens":
    _, _, current_manifest = open_project(WORKSPACE, active)
    records = current_manifest.get("import_diagnostics", [])
    if not records:
        st.info("Ainda não há diagnósticos de mídia neste projeto.")
    else:
        for index, item in enumerate(reversed(records)):
            status = item.get("status", "UNKNOWN")
            title = item.get("original_name", item.get("source_name", "entrada"))
            with st.expander(f"{status_label(status)} · {title}", expanded=index == 0):
                if status == "REJECTED":
                    st.error(item.get("reason", "Entrada rejeitada."))
                    st.info("Confira o formato e o acesso ao arquivo e importe novamente após corrigir a causa.")
                else:
                    validation = item.get("validation", {})
                    st.write(f"Tipo: {item.get('kind', '—')}")
                    if validation:
                        st.write(f"Dimensões: {validation.get('width', '—')} × {validation.get('height', '—')} px · Canais: {validation.get('channels', '—')}")
                    if item.get("size_bytes") is not None:
                        st.write(f"Tamanho: {item['size_bytes'] / 1024:.1f} KiB")
                    if item.get("path"):
                        st.caption(f"Caminho do projeto: {item['path']}")
                    with st.expander("Detalhes técnicos da importação", expanded=False):
                        st.json(item)
                    if item.get("kind") == "image" and validation.get("decodable"):
                        try:
                            import cv2

                            image = cv2.imread(str(root / item["path"]))
                            if image is not None:
                                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Prévia da imagem persistida", width="stretch")
                        except ImportError:
                            pass

if active_section == "Arquivos persistidos":
    _, current_config, current_manifest = open_project(WORKSPACE, active)
    persisted_images = current_manifest.get("inputs", {}).get("images", [])
    imported_times = [item.get("imported_at") for item in persisted_images if item.get("imported_at")]
    rejected = [item for item in current_manifest.get("import_diagnostics", []) if item.get("status") == "REJECTED"]
    summary = st.columns(3)
    summary[0].metric("Projeto", current_manifest.get("title", active))
    summary[1].metric("Imagens importadas", len(persisted_images))
    summary[2].metric("Problemas de importação", len(rejected))
    st.write(f"Última importação registrada: {max(imported_times) if imported_times else 'nenhuma'}")
    if rejected:
        st.dataframe([{"Arquivo": item.get("source_name", item.get("original_name", "entrada")),
                       "Causa": item.get("reason", "—")}
                      for item in rejected], width="stretch", hide_index=True)
    else:
        st.success("Nenhum problema de importação registrado.")
    with st.expander("Configuração técnica (JSON)", expanded=False):
        st.json(current_config)
    with st.expander("Manifest técnico (JSON)", expanded=False):
        st.json(current_manifest)
    st.caption(f"Arquivos do projeto em `{root}`. A configuração e o manifest são JSON UTF-8 gravados atomicamente.")

manager = get_reconstruction_manager(WORKSPACE)
run_pointer = root / "reconstructions" / "latest.json"
current_run = None
run_dir = None
run_records = []
for candidate in sorted((root / "reconstructions").glob("*/run.json"), reverse=True):
    try:
        run_records.append(json.loads(candidate.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        continue
latest_id = None
if run_pointer.is_file():
    try:
        latest_id = json.loads(run_pointer.read_text(encoding="utf-8"))["run_id"]
    except (OSError, KeyError, json.JSONDecodeError):
        st.warning("O índice da última reconstrução está inválido. As execuções anteriores continuam preservadas.")
if run_records:
    run_ids = [record["run_id"] for record in run_records]
    default_index = run_ids.index(latest_id) if latest_id in run_ids else 0
    selected_run = st.selectbox("Execução para consultar ou continuar", run_ids, index=default_index, key=f"reconstruction-run-{active}")
    run_dir = root / "reconstructions" / selected_run
    current_run = next((record for record in run_records if record.get("run_id") == selected_run), None)

job = manager.latest(active)
if job and job.get("status") in {"PENDING", "RUNNING", "CANCEL_REQUESTED"}:
    @st.fragment(run_every="1s")
    def render_reconstruction_job():
        current_job = manager.latest(active)
        if not current_job:
            return
        st.info(f"{status_label(current_job.get('status'))} · {current_job.get('message', '')}")
        st.progress(float(current_job.get("progress", 0.0)))
        if current_job.get("status") in {"PENDING", "RUNNING", "CANCEL_REQUESTED"} and st.button("Cancelar reconstrução", key=f"cancel-reconstruction-{current_job['job_id']}"):
            manager.cancel(active, current_job["job_id"])
    render_reconstruction_job()

if active_section == "Reconstrução esparsa":
    st.subheader("Câmeras e nuvem esparsa")
    st.markdown("### Sobre esta etapa")
    show_stage_explanation("correspondencias")
    show_stage_explanation("cameras_esparsas")
    st.write("SfM identifica características, associa vistas e estima poses e pontos 3D. O processamento usa COLMAP em CPU; a taxa de registro não garante geometria completa.")
    st.markdown("### Configurações e ações")
    try:
        _, _, current_manifest, current_selection = get_selection(WORKSPACE, active)
        accepted_images = current_selection.get("accepted_output", {}).get("images", [])
        stale_selection = current_selection.get("source_manifest") != inventory_signature(current_manifest.get("inputs", {}).get("images", []))
        st.metric("Imagens aceitas", len(accepted_images))
        if stale_selection:
            st.warning("A seleção mudou desde a análise. Atualize a análise antes de executar.")
        with st.form("sparse-options"):
            threads = st.number_input("Limite de threads de CPU", min_value=1, max_value=min(16, os.cpu_count() or 1), value=min(4, os.cpu_count() or 1))
            matcher = st.selectbox("Comparação de imagens", ["exhaustive", "sequential"], format_func=lambda value: "Exaustiva — todos os pares (conjunto moderado)" if value == "exhaustive" else "Sequencial — imagens em ordem conhecida")
            max_image_size = st.select_slider("Maior dimensão para SfM", options=[800, 1200, 1600, 2000, 2400], value=1600)
            max_features = st.select_slider("Máximo de características por imagem", options=[2048, 4096, 8192, 12000], value=8192)
            run_sparse = st.form_submit_button("Iniciar nova reconstrução esparsa", type="primary", disabled=stale_selection or len(accepted_images) < 3)
        if run_sparse:
            try:
                manager.enqueue(active, "sparse", {"threads": int(threads), "matcher": matcher, "max_image_size": int(max_image_size), "max_features": int(max_features), "camera_model": "SIMPLE_RADIAL"})
                st.rerun()
            except (ProjectError, ProjectBusyError, OSError) as exc:
                st.error(str(exc))
        if current_run:
            sparse = current_run.get("stages", {}).get("sparse", {})
            if sparse.get("status") == "SUCCESS":
                st.markdown("### Resultados e qualidade do modelo")
                import numpy as np
                import plotly.graph_objects as go
                if current_run.get("selection_revision") != current_selection.get("revision"):
                    st.warning("Este SfM pertence a outra revisão da seleção; a galeria e as câmeras descrevem a execução antiga.")
                cols = st.columns(4)
                cols[0].metric("Registradas", f"{sparse['registered_images']} / {sparse['input_count']}")
                cols[1].metric("Taxa de registro", f"{sparse['registration_rate']:.1%}")
                cols[2].metric("Pontos esparsos", sparse["sparse_cloud"]["points"])
                reproj = next((model.get("mean_reprojection_error_px") for model in sparse.get("models", []) if model.get("path") == sparse.get("selected_model")), None)
                cols[3].metric("Erro médio de reprojeção", f"{reproj:.3f} px" if reproj is not None else "não fornecido")
                if sparse.get("warnings"):
                    for warning in sparse["warnings"]: st.warning(warning)
                if sparse["registration_rate"] < 0.7:
                    st.warning("Menos de 70% das imagens foram registradas. Inspecione cobertura e conectividade antes de avançar.")
                st.dataframe([{"Modelo": item["path"], "Imagens registradas": item["registered_images"], "Pontos": item["points"] or "não informado"} for item in sparse.get("models", [])], hide_index=True, width="stretch")
                sparse_artifact = (run_dir / sparse.get("sparse_cloud", {}).get("path", "")).resolve()
                try:
                    input_index = {item["name"]: item for item in json.loads((run_dir / "inputs.json").read_text(encoding="utf-8")).get("images", [])}
                except (OSError, json.JSONDecodeError):
                    input_index = {}
                cameras = sparse.get("camera_centers", [])
                registered_names = sparse.get("registered_image_names")
                if registered_names is None:
                    registered_names = read_colmap_registered_image_names(run_dir / "sparse_text" / "images.txt")
                image_camera_map = map_registered_cameras(list(input_index.values()), cameras, registered_names)
                rows = []
                for image in image_camera_map:
                    registered_label = {True: "Registrada no modelo escolhido", False: "Não registrada no modelo escolhido", None: "Estado desconhecido (modelo legado)"}[image["registered"]]
                    rows.append({"Imagem original": image.get("source_path") or f"Origem desconhecida · {image['name']}",
                                 "No modelo escolhido": registered_label,
                                 "Centro de câmera": "Disponível" if image.get("camera_xyz") is not None else "Ausente ou não calculável",
                                 "Observação": "" if image["registered"] is True else ("Não aparece em images.txt deste modelo." if image["registered"] is False else "Sem nomes do modelo no registro legado; a ausência de centro não prova falha de registro.")})
                if rows:
                    with st.expander("Imagens e estados de registro", expanded=True):
                        st.dataframe(rows, width="stretch", hide_index=True)
                    if any(image.get("camera_xyz") is not None and image.get("source_path") for image in image_camera_map):
                        camera_by_name = {image["name"]: image for image in image_camera_map if image["registered"] is True and image.get("camera_xyz") is not None and image.get("source_path")}
                        if not camera_by_name:
                            st.info("O modelo tem estados de registro, mas nenhuma câmera com centro válido pôde ser vinculada a uma imagem.")
                        else:
                            camera_options = list(camera_by_name)
                            selected_camera = st.selectbox("Inspecionar câmera estimada", camera_options,
                                                           format_func=lambda name: input_index[name].get("source_path", name),
                                                           key=f"camera-inspect-{current_run.get('run_id')}")
                            camera = camera_by_name[selected_camera]
                            xyz = camera.get("camera_xyz", [])
                            st.caption(f"Centro estimado em escala arbitrária: X {xyz[0]:.4g}, Y {xyz[1]:.4g}, Z {xyz[2]:.4g}.")
                            original_image = input_index[selected_camera].get("source_path")
                            if original_image and (root / original_image).is_file():
                                st.image(str(root / original_image), caption=f"Imagem vinculada à câmera · {original_image}", width=520)
                            cloud_path = run_dir / "sparse.ply"
                            if cloud_path.is_file():
                                stat = cloud_path.stat()
                                sample = _cached_cloud_preview(str(cloud_path), stat.st_mtime_ns, stat.st_size, maximum=5000)
                                points = np.asarray(sample["points"], dtype=float)
                                camera_positions = np.asarray([item["xyz"] for item in cameras if len(item.get("xyz", [])) == 3 and np.isfinite(item.get("xyz", [])).all()], dtype=float)
                                fig = go.Figure()
                                if len(points):
                                    fig.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=f"Pontos esparsos · {len(points):,}/{sample['total']:,}", marker={"size": 2, "color": sample["colors"] or "#3b8297"}))
                                if len(camera_positions):
                                    fig.add_trace(go.Scatter3d(x=camera_positions[:, 0], y=camera_positions[:, 1], z=camera_positions[:, 2], mode="markers", name="Centros de câmera estimados", marker={"size": 5, "color": "#778899", "symbol": "diamond"}))
                                fig.add_trace(go.Scatter3d(x=[xyz[0]], y=[xyz[1]], z=[xyz[2]], mode="markers", name="Câmera selecionada", marker={"size": 9, "color": "#e08c36", "symbol": "diamond"}))
                                fig.update_layout(title="Resultado real COLMAP · pontos e centros estimados", scene={"aspectmode": "data", "xaxis_title": "X · unidade arbitrária", "yaxis_title": "Y · unidade arbitrária", "zaxis_title": "Z · unidade arbitrária"})
                                st.plotly_chart(fig, width="stretch")
                                st.caption("A amostra limita somente a prévia; pontos esparsos e poses não comprovam cobertura nem precisão.")
                    else:
                        st.info("Nenhum centro de câmera pôde ser associado às imagens. O estado de registro é exibido separadamente; projeto legado sem lista de nomes preserva estado desconhecido.")
                else:
                    st.info("Não foi possível associar nomes internos do COLMAP às imagens de entrada deste projeto legado.")

                error_path = (run_dir / "sparse_text/points3D.txt").resolve()
                if run_dir.resolve() in error_path.parents and error_path.is_file():
                    error_stat = error_path.stat()
                    errors = _cached_point_errors(str(error_path), error_stat.st_mtime_ns, error_stat.st_size)
                    if errors["values"]:
                        st.markdown("### Erro de reprojeção por ponto 3D")
                        st.caption("Resultado real reportado pelo COLMAP em `points3D.txt`, em pixels: um valor por ponto 3D triangulado. Não é erro por observação nem média por imagem.")
                        error_cols = st.columns(4)
                        summary = errors["summary"]
                        error_cols[0].metric("Pontos com erro", f"{summary['count']:,}")
                        error_cols[1].metric("Média por ponto (px)", f"{summary['mean']:.3f}")
                        error_cols[2].metric("Mediana (px)", f"{summary['median']:.3f}")
                        error_cols[3].metric("Percentil 95 (px)", f"{summary['p95']:.3f}")
                        error_fig = px.histogram(x=errors["values"], nbins=32,
                                                 labels={"x": "Erro reportado pelo COLMAP por ponto 3D (px)", "y": "Quantidade de pontos"},
                                                 title="Distribuição do erro de reprojeção por ponto 3D")
                        error_fig.update_layout(showlegend=False, yaxis_title="Quantidade de pontos")
                        st.plotly_chart(error_fig, width="stretch")
                else:
                    st.info("Esta execução não contém points3D.txt para distribuir erros de reprojeção por ponto.")

                database_path = run_dir / "database.db"
                if database_path.is_file():
                    db_stat = database_path.stat()
                    try:
                        verified_pairs = _cached_verified_pairs(str(database_path), db_stat.st_mtime_ns, db_stat.st_size)
                    except sqlite3.Error as exc:
                        verified_pairs = []
                        st.info(f"Não foi possível ler os pares da base COLMAP: {exc}")
                    if verified_pairs:
                        st.markdown("### Correspondências verificadas entre imagens")
                        def pair_label(index):
                            pair = verified_pairs[index]
                            source1 = input_index.get(pair["image_1"], {}).get("source_path", pair["image_1"])
                            source2 = input_index.get(pair["image_2"], {}).get("source_path", pair["image_2"])
                            return f"{source1} ↔ {source2} · {pair['verified_matches']:,} verificadas"
                        selected_pair_index = st.selectbox("Par de imagens", list(range(len(verified_pairs))),
                                                           format_func=pair_label,
                                                           key=f"verified-pair-{current_run.get('run_id')}")
                        selected_pair = verified_pairs[selected_pair_index]
                        try:
                            match_image, match_meta = _cached_verified_pair_image(
                                str(database_path), db_stat.st_mtime_ns, db_stat.st_size,
                                str(run_dir / "inputs"), selected_pair["image_1"], selected_pair["image_2"])
                            st.image(match_image, caption=f"Correspondências verificadas pelo COLMAP · {match_meta['displayed_matches']:,} mostradas de {match_meta['verified_matches']:,} · amostra determinística", width="stretch")
                            st.caption("As linhas conectam uma amostra determinística dos pares mantidos pela verificação geométrica COLMAP. É uma referência visual das duas imagens desta execução, não um novo cálculo de correspondências.")
                            with st.expander("Detalhes técnicos das correspondências", expanded=False):
                                st.write(f"Base COLMAP local: {match_meta['raw_matches'] if match_meta['raw_matches'] is not None else '—'} correspondências brutas; {match_meta['verified_matches']:,} pares após verificação geométrica (configuração {match_meta['config']}).")
                                st.caption(f"Índices zero-based; keypoints armazenados em {match_meta['keypoint_columns']} colunas float32 por imagem. Exibidos {match_meta['displayed_matches']:,} de {match_meta['verified_matches']:,} pares. Referência de formato: COLMAP Database Format.")
                                model_images_path = run_dir / "sparse_text" / "images.txt"
                                if model_images_path.is_file():
                                    model_stat = model_images_path.stat()
                                    model_observations = _cached_model_observation_counts(
                                        str(model_images_path), model_stat.st_mtime_ns, model_stat.st_size)
                                    if model_observations is not None:
                                        obs_1 = model_observations.get(selected_pair["image_1"])
                                        obs_2 = model_observations.get(selected_pair["image_2"])
                                        if obs_1 is not None and obs_2 is not None:
                                            st.write("Observações 2D no modelo esparso (imagens ligadas a POINT3D_ID):")
                                            st.write(f"{selected_pair['image_1']}: {obs_1['observations_2d']:,} medições, {obs_1['observations_linked_to_3d']:,} associadas a pontos 3D; {selected_pair['image_2']}: {obs_2['observations_2d']:,} medições, {obs_2['observations_linked_to_3d']:,} associadas a pontos 3D.")
                                            st.caption("Essas observações vêm de points2D em images.txt e representam ligações do modelo esparso. São distintas dos matches brutos do banco e dos pares aceitos após verificação geométrica.")
                                        else:
                                            st.caption("O modelo textual existe, mas não associa as duas imagens escolhidas às observações points2D. A UI não infere contagens a partir dos matches.")
                                    else:
                                        st.caption("O formato de images.txt não permitiu contar observações points2D/POINT3D_ID; matches brutos e geometricamente verificados continuam separados acima.")
                                else:
                                    st.caption("Esta execução não tem images.txt legível para observações do modelo esparso (points2D/POINT3D_ID); os pares brutos e verificados acima não são apresentados como observações do modelo.")
                        except (OSError, ValueError, sqlite3.Error) as exc:
                            st.info(f"Não foi possível desenhar este par com os dados disponíveis: {exc}")
                    else:
                        st.info("A base COLMAP não contém pares com verificação geométrica para visualizar.")
                else:
                    st.info("Esta execução não preservou database.db; as correspondências não podem ser reconstituídas.")
            elif sparse:
                st.warning(f"Reconstrução esparsa: {status_label(sparse.get('status'))} · {sparse.get('error', '')}")
    except (ProjectError, OSError) as exc:
        st.error(str(exc))

if active_section == "Nuvem densa":
    st.subheader("Nuvem densa em CPU")
    st.markdown("### Explicação e exemplo")
    show_stage_explanation("esparsa_densa")
    st.write("OpenMVS estima profundidade nas imagens calibradas e funde as vistas. Não usa o PatchMatch do COLMAP, que nesta imagem exige CUDA.")
    sparse_ok = bool(current_run and current_run.get("stages", {}).get("sparse", {}).get("status") == "SUCCESS")
    if not sparse_ok:
        st.info("Conclua uma reconstrução esparsa atual para habilitar a densificação.")
    st.markdown("### Configurações e ações")
    with st.form("dense-options"):
        dense_threads = st.number_input("Limite de threads de CPU para OpenMVS", min_value=1, max_value=min(16, os.cpu_count() or 1), value=min(4, os.cpu_count() or 1), key="dense-threads")
        dense_resolution = st.select_slider("Resolução máxima de trabalho", options=[640, 800, 1000, 1200, 1600], value=1200)
        dense_views = st.select_slider("Vistas por estimativa", options=[2, 3, 4, 5], value=3)
        run_dense = st.form_submit_button("Gerar nuvem densa", type="primary", disabled=not sparse_ok)
    if run_dense:
        try:
            manager.enqueue(active, "dense", {"run_id": current_run.get("run_id"), "threads": int(dense_threads), "max_resolution": int(dense_resolution), "number_views": int(dense_views), "resolution_level": 2})
            st.rerun()
        except (ProjectError, ProjectBusyError, OSError) as exc:
            st.error(str(exc))
    st.markdown("### Prévia e resultados")
    if current_run:
        dense = current_run.get("stages", {}).get("dense", {})
        if dense.get("status") == "SUCCESS":
            info = dense["dense_cloud"]
            a, b, c = st.columns(3)
            a.metric("Pontos densos", info["points"])
            b.metric("Cor observada", "Sim" if info["has_colors"] else "Não disponível")
            c.metric("Resolução máxima", f"{dense['resolution']} px")
            st.caption("A escala absoluta não foi informada; coordenadas em unidades arbitrárias. A contagem não mede precisão.")
            sparse_info = current_run.get("stages", {}).get("sparse", {}).get("sparse_cloud", {})
            sparse_path = run_dir / "sparse.ply" if run_dir else None
            dense_path = run_dir / info["path"] if run_dir else None
            previews = []
            for cloud_path in (sparse_path, dense_path):
                if cloud_path and cloud_path.is_file():
                    stat = cloud_path.stat()
                    previews.append(_cached_cloud_preview(str(cloud_path), stat.st_mtime_ns, stat.st_size))
                else:
                    previews.append(None)
            if all(previews):
                import numpy as np
                import plotly.graph_objects as go
                sparse_preview, dense_preview = previews
                point_sets = [np.asarray(value["points"], dtype=float) for value in previews]
                all_bounds = [np.asarray(sparse_info.get("bounds"), dtype=float), np.asarray(info.get("bounds"), dtype=float)]
                lo = np.min([bounds[0] for bounds in all_bounds if bounds.shape == (2, 3)], axis=0)
                hi = np.max([bounds[1] for bounds in all_bounds if bounds.shape == (2, 3)], axis=0)
                axes = ("X", "Y", "Z")
                shared_scene = {"aspectmode": "data", "xaxis_title": "X · unidade arbitrária", "yaxis_title": "Y · unidade arbitrária", "zaxis_title": "Z · unidade arbitrária",
                                "xaxis": {"range": [float(lo[0]), float(hi[0])]}, "yaxis": {"range": [float(lo[1]), float(hi[1])]}, "zaxis": {"range": [float(lo[2]), float(hi[2])]}}
                left, right = st.columns(2)
                for col, values, sample, label in ((left, point_sets[0], sparse_preview, "Esparsa"), (right, point_sets[1], dense_preview, "Densa")):
                    if len(values):
                        figure = go.Figure(data=[go.Scatter3d(x=values[:, 0], y=values[:, 1], z=values[:, 2], mode="markers", name=f"{label}: amostra visual", marker={"size": 2, "color": sample["colors"] or "#3d8498"})])
                        col.plotly_chart(figure.update_layout(title=f"Nuvem {label.lower()} · {len(values):,}/{sample['total']:,} pontos", scene=shared_scene), width="stretch")
                    else:
                        col.info(f"A prévia da nuvem {label.lower()} está vazia.")
                dense_normals = dense_preview.get("normals")
                if dense_normals:
                    show_normals = st.checkbox("Sobrepor normais locais estimadas/armazenadas", value=False)
                    if show_normals:
                        points = point_sets[1]
                        normals = np.asarray(dense_normals, dtype=float)
                        count = min(150, len(points), len(normals))
                        ids = np.linspace(0, len(points) - 1, count, dtype=int)
                        diagonal = float(np.linalg.norm(hi - lo))
                        length = diagonal * 0.012
                        xs, ys, zs = [], [], []
                        for idx in ids:
                            end = points[idx] + normals[idx] * length
                            xs.extend((points[idx, 0], end[0], None)); ys.extend((points[idx, 1], end[1], None)); zs.extend((points[idx, 2], end[2], None))
                        normal_fig = go.Figure(data=[go.Scatter3d(x=points[ids, 0], y=points[ids, 1], z=points[ids, 2], mode="markers", name="Pontos", marker={"size": 2, "color": "#397f91"}), go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="Normais", line={"color": "#d97732", "width": 3})])
                        normal_fig.update_layout(title=f"Normais em {count} de {len(points):,} pontos amostrados · comprimento visual 1,2% da diagonal", scene=shared_scene)
                        st.plotly_chart(normal_fig, width="stretch")
                        st.caption("Amostra de orientação local, não medida de cor ou confiança. A direção e a escala visual dependem da estimativa; o artefato exportado não é alterado.")
                elif st.checkbox("Exibir normais", value=False):
                    st.info("Este PLY não contém normais armazenadas. Para preservar o artefato original, a interface não estima normais automaticamente para esta prévia.")
                st.caption("As duas prévias usam o mesmo enquadramento e escala nos eixos. Os pontos exibidos são amostras determinísticas; as contagens correspondem aos arquivos completos. Mais pontos não implica maior precisão.")
        elif dense:
            st.error(f"Densificação: {status_label(dense.get('status'))} · {dense.get('error', '')}")

if active_section == "Tratamento da nuvem":
    st.subheader("Recorte e tratamento da nuvem")
    st.markdown("### Explicação e exemplo")
    show_stage_explanation("caixa_recorte")
    st.write("A prévia e a operação preservam a nuvem de origem. Limites usam as coordenadas do SfM; a unidade absoluta é desconhecida.")
    st.markdown("### Configurações e ações")
    available_sources = []
    source_stages = {}
    if current_run:
        dense_stage = current_run.get("stages", {}).get("dense", {})
        sparse_stage = current_run.get("stages", {}).get("sparse", {})
        if dense_stage.get("status") == "SUCCESS":
            available_sources.append("dense"); source_stages["dense"] = dense_stage.get("dense_cloud", {})
        if sparse_stage.get("status") == "SUCCESS":
            available_sources.append("sparse"); source_stages["sparse"] = sparse_stage.get("sparse_cloud", {})
    if not available_sources:
        st.info("Conclua SfM ou densificação para liberar o tratamento.")
    else:
        source_choice = st.radio("Nuvem de origem", available_sources, format_func=lambda value: "Densa" if value == "dense" else "Esparsa", horizontal=True)
        source_info = source_stages[source_choice]
        bounds = source_info.get("bounds")
        source_rel = source_info.get("path")
        crop = st.checkbox("Aplicar recorte espacial por caixa", value=False)
        bound_values = {}
        if bounds:
            low, high = bounds
            names = ("x", "y", "z")
            cols = st.columns(3)
            for i, axis in enumerate(names):
                with cols[i]:
                    bound_values[axis] = (st.number_input(f"{axis.upper()} mínimo", value=float(low[i]), key=f"crop-{source_choice}-{axis}-min"), st.number_input(f"{axis.upper()} máximo", value=float(high[i]), key=f"crop-{source_choice}-{axis}-max"))
        else:
            st.warning("Limites da nuvem indisponíveis; execute uma nova inspeção na tela Resultados.")
        with st.form("process-options"):
            voxel = st.number_input("Tamanho opcional do voxel (0 desativa)", min_value=0.0, value=0.0, step=0.001, format="%.5f")
            neighbors = st.number_input("Vizinhos para filtro estatístico (0 desativa)", min_value=0, max_value=100, value=0)
            std_ratio = st.number_input("Desvio estatístico", min_value=0.1, max_value=5.0, value=2.0, step=0.1)
            preview_process = st.form_submit_button("Pré-visualizar recorte")
            run_process = st.form_submit_button("Salvar nova versão tratada", type="primary")
        preview_key = json.dumps({"run": current_run.get("run_id"), "source": source_choice, "bounds": bound_values if crop else None}, sort_keys=True)
        if preview_process:
            try:
                if not source_rel:
                    raise ProjectError("O caminho da nuvem de origem não está registrado.")
                st.session_state["recon3d_crop_preview"] = {"key": preview_key,
                    "data": preview_point_cloud_crop(run_dir / source_rel, bound_values if crop else None)}
            except (ProjectError, OSError) as exc:
                st.error(str(exc))
        st.markdown("### Prévia e resultados")
        saved_preview = st.session_state.get("recon3d_crop_preview")
        if saved_preview and saved_preview.get("key") == preview_key:
            preview_data = saved_preview["data"]
            st.metric("Pontos após recorte", f"{preview_data['cropped_points']:,} / {preview_data['input_points']:,}")
            import plotly.graph_objects as go
            import numpy as np
            preview_points = np.asarray(preview_data["points"], dtype=float).reshape((-1, 3))
            removed_points = np.asarray(preview_data.get("removed_sample", []), dtype=float).reshape((-1, 3))
            traces = []
            if len(preview_points):
                traces.append(go.Scatter3d(x=preview_points[:, 0], y=preview_points[:, 1], z=preview_points[:, 2], mode="markers", name="Mantidos na caixa", marker={"size": 2, "color": "#168c74"}))
            if len(removed_points):
                traces.append(go.Scatter3d(x=removed_points[:, 0], y=removed_points[:, 1], z=removed_points[:, 2], mode="markers", name="Removidos", marker={"size": 2, "color": "#c95c54"}))
            if crop and all(axis in bound_values for axis in ("x", "y", "z")):
                low = [bound_values[axis][0] for axis in ("x", "y", "z")]
                high = [bound_values[axis][1] for axis in ("x", "y", "z")]
                corners = [(low[0], low[1], low[2]), (high[0], low[1], low[2]), (high[0], high[1], low[2]), (low[0], high[1], low[2]), (low[0], low[1], high[2]), (high[0], low[1], high[2]), (high[0], high[1], high[2]), (low[0], high[1], high[2])]
                edges = ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
                bx, by, bz = [], [], []
                for a, b in edges:
                    bx.extend((corners[a][0], corners[b][0], None)); by.extend((corners[a][1], corners[b][1], None)); bz.extend((corners[a][2], corners[b][2], None))
                traces.append(go.Scatter3d(x=bx, y=by, z=bz, mode="lines", name="Limites da caixa", line={"color": "#25384e", "width": 4}))
            if traces:
                fig = go.Figure(data=traces)
                fig.update_layout(title="Prévia amostrada; contagens exatas calculadas no PLY", scene={"aspectmode": "data", "xaxis_title": "X · unidade arbitrária", "yaxis_title": "Y · unidade arbitrária", "zaxis_title": "Z · unidade arbitrária"})
                st.plotly_chart(fig, width="stretch")
            if preview_data["empty"]:
                st.warning("O recorte fica vazio; ajuste os limites antes de salvar.")
            elif preview_data["cropped_points"] < preview_data["input_points"] * 0.1:
                st.warning("O recorte remove mais de 90% dos pontos. Confira os limites antes de salvar.")
            if preview_data["sampled_points"] < preview_data["cropped_points"] or preview_data["removed_points"] > len(removed_points):
                st.caption(f"Prévia determinística: {preview_data['sampled_points']:,} mantidos e {len(removed_points):,} removidos exibidos; contagens do recorte são exatas. Cores indicam a decisão do recorte, não a cor observada.")
        if run_process:
            try:
                manager.enqueue(active, "process", {"run_id": current_run.get("run_id"), "source": source_choice, "crop_enabled": crop, "bounds": bound_values if crop else None,
                                                      "voxel_size": voxel, "statistical_neighbors": neighbors, "std_ratio": std_ratio})
                st.rerun()
            except (ProjectError, ProjectBusyError, OSError) as exc:
                st.error(str(exc))

if active_section == "Malha":
    st.subheader("Malha PLY com cor por vértice")
    st.markdown("### Sobre esta etapa")
    show_stage_explanation("normais_superficie")
    show_stage_explanation("malha_simplificacao")
    show_stage_explanation("aparencia")
    st.write("Poisson reconstrói uma superfície aproximada a partir dos pontos e normais. Pode fechar regiões não observadas; não é uma textura UV.")
    st.markdown("### Configurações e ações")
    mesh_source_choices = []
    if current_run:
        if current_run.get("stages", {}).get("dense", {}).get("status") == "SUCCESS": mesh_source_choices.append("dense")
        if current_run.get("stages", {}).get("sparse", {}).get("status") == "SUCCESS": mesh_source_choices.append("sparse")
        if list((run_dir / "processed").glob("v*/treated.ply")) if run_dir else False: mesh_source_choices.append("processed")
    mesh_source_available = bool(mesh_source_choices)
    if not mesh_source_available:
        st.info("Gere uma nuvem esparsa ou densa antes de criar a malha.")
    mesh_source = st.radio("Nuvem que será usada na malha", mesh_source_choices or ["sparse"],
                           format_func=lambda value: {"dense": "Nuvem densa", "sparse": "Nuvem esparsa", "processed": "Última versão tratada"}[value],
                           horizontal=True, disabled=not mesh_source_available)
    processed_versions = sorted((run_dir / "processed").glob("v*/treated.ply"), key=lambda p: p.parent.name) if run_dir else []
    processed_version = None
    if mesh_source == "processed" and processed_versions:
        processed_labels = {path.parent.name: f"{path.parent.name} · {path.name}" for path in processed_versions}
        processed_version = st.selectbox("Versão tratada de origem", list(processed_labels), format_func=lambda value: processed_labels[value])
    clean_components = st.checkbox("Remover faces degeneradas/duplicadas e componentes pequenas", value=False, key="mesh-clean-components")
    minimum_component_faces = st.number_input("Mínimo de faces por componente (0 desativa remoção)", min_value=0, max_value=100000, value=0,
                                               disabled=not clean_components, key="mesh-minimum-component-faces")
    with st.form("mesh-options"):
        depth = st.slider("Profundidade Poisson", min_value=5, max_value=11, value=8)
        smoothing = st.slider("Suavização Taubin opcional (iterações)", min_value=0, max_value=20, value=0)
        limit_color = st.checkbox("Limitar transferência de cor por distância", value=False)
        color_distance = st.number_input("Distância máxima (unidades arbitrárias)", min_value=0.0, value=0.02, step=0.01, disabled=not limit_color)
        target_faces = st.number_input("Simplificar para número de faces (0 mantém a malha completa)", min_value=0, max_value=2000000, value=0)
        run_mesh = st.form_submit_button("Gerar nova versão da malha", type="primary", disabled=not mesh_source_available)
    if run_mesh:
        try:
            manager.enqueue(active, "mesh", {"run_id": current_run.get("run_id"), "source": mesh_source, "processed_version": int(processed_version[1:]) if processed_version else None, "depth": int(depth), "smoothing_iterations": int(smoothing), "color_distance": float(color_distance) if limit_color else None,
                                               "clean_components": clean_components, "minimum_component_faces": int(minimum_component_faces), "target_faces": int(target_faces)})
            st.rerun()
        except (ProjectError, ProjectBusyError, OSError) as exc:
            st.error(str(exc))
    if current_run:
        mesh_result = current_run.get("stages", {}).get("mesh", {})
        if mesh_result.get("status") == "SUCCESS":
            c1, c2, c3 = st.columns(3)
            c1.metric("Vértices", mesh_result["vertices"])
            c2.metric("Faces", mesh_result["faces"])
            c3.metric("Com cor por vértice", "Sim" if mesh_result["has_vertex_colors"] else "Não")
            if mesh_result.get("stale"):
                st.warning(f"Esta malha está desatualizada: {mesh_result.get('stale_reason', 'a origem mudou')}")
            if mesh_result.get("without_color_support"):
                unsupported_regions = mesh_result.get("without_color_support_regions")
                st.warning(f"{mesh_result['without_color_support']} vértices em {unsupported_regions if unsupported_regions is not None else 'regiões não contadas'} não têm amostra de cor próxima; versões novas usam magenta como marcador, não como cor observada.")
            if mesh_result.get("removed_degenerate_or_duplicate_faces"):
                st.caption(f"A limpeza removeu {mesh_result['removed_degenerate_or_duplicate_faces']} faces degeneradas ou duplicadas.")
            st.caption(f"{mesh_result.get('low_density_vertices', 0)} vértices estão na faixa de menor densidade estimada; áreas ausentes podem ter sido interpoladas.")
        st.markdown("### Prévia e comparação")
        mesh_versions = [item for item in mesh_result.get("history", []) if item.get("status") == "SUCCESS"] + ([mesh_result] if mesh_result.get("status") == "SUCCESS" else [])
        mesh_versions = [item for item in mesh_versions if (run_dir / "mesh" / item.get("output", "")).is_file()]
        mesh_mode_col, mesh_color_col, mesh_view_col = st.columns(3)
        mesh_mode_col.selectbox("Modo da prévia", ["Superfície", "Arestas", "Pontos"], key="mesh-preview-mode")
        mesh_color_col.selectbox("Aparência", ["Cor por vértice", "Material neutro"], key="mesh-preview-color")
        mesh_view_col.selectbox("Vista compartilhada", ["Ângulo", "Frente", "Lado", "Cima"], key="mesh-preview-view")
        if len(mesh_versions) >= 2:
            labels = [f"{item.get('output')} · {'desatualizada' if item.get('stale') else 'vigente'} · {item.get('vertices')} vértices / {item.get('faces')} faces" for item in mesh_versions]
            left_choice, right_choice = st.columns(2)
            with left_choice:
                left_idx = st.selectbox("Malha A", range(len(mesh_versions)), format_func=lambda idx: labels[idx], key="mesh-compare-a")
            with right_choice:
                right_idx = st.selectbox("Malha B", range(len(mesh_versions)), index=len(mesh_versions)-1, format_func=lambda idx: labels[idx], key="mesh-compare-b")
            import plotly.graph_objects as go
            import numpy as np
            size_scatter = go.Figure(data=[go.Scatter(x=[item.get("faces", 0) for item in mesh_versions],
                                                       y=[(run_dir / "mesh" / item["output"]).stat().st_size for item in mesh_versions],
                                                       mode="markers+text", text=[item.get("output", "versão") for item in mesh_versions],
                                                       textposition="top center", name="Malhas exportadas")])
            size_scatter.update_layout(title="Faces e tamanho do arquivo das versões reais", xaxis_title="Faces no PLY", yaxis_title="Tamanho do PLY · bytes")
            st.plotly_chart(size_scatter, width="stretch")
            views = st.columns(2)
            chosen_versions = []
            for index, title in ((left_idx, "A"), (right_idx, "B")):
                item = mesh_versions[index]
                artifact = run_dir / "mesh" / item["output"]
                stat = artifact.stat()
                try:
                    preview = _cached_mesh_preview(str(artifact), stat.st_mtime_ns, stat.st_size)
                except (MeshPreviewError, OSError) as exc:
                    st.warning(f"Prévia da versão {title} indisponível: {exc}. O PLY integral continua disponível.")
                    continue
                chosen_versions.append((item, artifact, stat, preview, title))
            valid_vertices = [np.asarray(record[3]["vertices"], dtype=float) for record in chosen_versions if record[3]["vertices"]]
            if valid_vertices:
                all_vertices = np.concatenate(valid_vertices, axis=0)
                bounds = np.stack((all_vertices.min(axis=0), all_vertices.max(axis=0)))
                margin = np.maximum((bounds[1] - bounds[0]) * 0.02, 1e-6)
                bounds[0] -= margin; bounds[1] += margin
                shared_scene = {"aspectmode": "data", "xaxis": {"range": bounds[:, 0].tolist(), "title": "X · unidade arbitrária"}, "yaxis": {"range": bounds[:, 1].tolist(), "title": "Y · unidade arbitrária"}, "zaxis": {"range": bounds[:, 2].tolist(), "title": "Z · unidade arbitrária"}}
            else:
                shared_scene = {"aspectmode": "data"}
            eye_by_view = {"Frente": {"x": 0, "y": 0, "z": 2.3}, "Lado": {"x": 2.3, "y": 0, "z": 0}, "Cima": {"x": 0, "y": 2.3, "z": 0}, "Ângulo": {"x": 1.7, "y": 1.7, "z": 1.7}}
            view = st.session_state.get("mesh-preview-view", "Ângulo")
            for column, (item, artifact, stat, preview, title) in zip(views, chosen_versions):
                with column:
                    st.caption(f"{title}: {item.get('output')} · origem {item.get('source_path', 'não informada')} · {int(item.get('vertices') or 0):,} vértices / {int(item.get('faces') or 0):,} faces · {stat.st_size:,} bytes · Poisson {item.get('poisson_depth', '—')} · suavização {item.get('smoothing_iterations', 0)} iterações · {float(item.get('duration_seconds') or 0):.2f} s")
                    if preview["triangles"]:
                        vertices, triangles = np.asarray(preview["vertices"]), np.asarray(preview["triangles"])
                        opts = {"x": vertices[:, 0], "y": vertices[:, 1], "z": vertices[:, 2], "i": triangles[:, 0], "j": triangles[:, 1], "k": triangles[:, 2], "opacity": 1.0}
                        if preview["colors"] and st.session_state.get("mesh-preview-color", "Cor por vértice") == "Cor por vértice": opts["vertexcolor"] = preview["colors"]
                        else: opts["color"] = "#b8b8b8"
                        if st.session_state.get("mesh-preview-mode", "Superfície") == "Pontos":
                            point_colors = preview["colors"] if preview["colors"] and st.session_state.get("mesh-preview-color", "Cor por vértice") == "Cor por vértice" else "#b8b8b8"
                            trace = go.Scatter3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], mode="markers", marker={"size": 2, "color": point_colors})
                        elif st.session_state.get("mesh-preview-mode") == "Arestas":
                            edge_array = np.unique(np.sort(np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1), axis=0)
                            edge_points = vertices[edge_array]
                            ex = np.column_stack((edge_points[:, 0, 0], edge_points[:, 1, 0], np.full(len(edge_points), np.nan))).ravel()
                            ey = np.column_stack((edge_points[:, 0, 1], edge_points[:, 1, 1], np.full(len(edge_points), np.nan))).ravel()
                            ez = np.column_stack((edge_points[:, 0, 2], edge_points[:, 1, 2], np.full(len(edge_points), np.nan))).ravel()
                            trace = go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line={"color": "#3b7184", "width": 1}, name="Arestas da malha")
                        else:
                            trace = go.Mesh3d(**opts, flatshading=True)
                        figure = go.Figure(data=[trace])
                        scene = dict(shared_scene, camera={"eye": eye_by_view[view]})
                        figure.update_layout(title=f"{title}: prévia {preview['displayed_faces']:,}/{preview['total_faces']:,} faces", scene=scene)
                        st.plotly_chart(figure, width="stretch")
                        st.caption(f"{preview['method']}; {len(vertices):,} vértices exibidos. { 'Cor por vértice disponível.' if preview['has_vertex_colors'] else 'Cor ausente na prévia; material neutro.' }")
                    else:
                        st.warning("Prévia simplificada indisponível; PLY integral permanece disponível.")
            st.caption("Vista inicial compartilhada entre as versões; rotação e zoom são independentes. A suavização altera a superfície existente e não recupera partes ausentes. Simplificação QEM pode suavizar ou eliminar regiões pequenas e não garante preservar detalhes ou topologia; não há medida numérica de diferença geométrica.")
            if mesh_versions[left_idx].get("source_path") != mesh_versions[right_idx].get("source_path"):
                st.warning("As versões vêm de nuvens de origem distintas; a comparação é visual e usa os mesmos limites de coordenadas, mas não calcula alinhamento nem diferença geométrica.")
            if mesh_versions[left_idx].get("stale") or mesh_versions[right_idx].get("stale"):
                st.warning("Uma das versões comparadas está desatualizada em relação à origem ou seleção registrada.")

if active_section == "Resultados":
    st.subheader("Resultados e exportação")
    st.markdown("### Arquivos e estado da execução")
    if not current_run or not run_dir:
        st.info("As execuções concluídas aparecerão aqui sem substituir versões anteriores.")
    else:
        st.write(f"Execução `{current_run['run_id']}` · {status_label(current_run.get('status'))} · {current_run.get('accepted_images', 0)} imagens aceitas · escala não informada")
        stage_rows = []
        artifacts = []
        for stage_name, display_name in (("sparse", "Nuvem esparsa"), ("dense", "Nuvem densa"), ("process", "Nuvem tratada"), ("mesh", "Malha")):
            latest_result = current_run.get("stages", {}).get(stage_name, {})
            for result in latest_result.get("history", []) + ([latest_result] if latest_result else []):
                suffix = f" · versão {result.get('attempts', result.get('version', ''))}" if result.get("attempts") or result.get("version") else ""
                if result.get("stale"):
                    suffix += " · desatualizada"
                stage_rows.append({"Etapa": display_name + suffix, "Estado": "Desatualizada" if result.get("stale") else status_label(result.get("status")), "Origem": result.get("source_path", result.get("run_id", "—")), "Tempo (s)": result.get("duration_seconds"), "Avisos": " · ".join(result.get("warnings", []))})
                if result.get("last_attempt"):
                    stage_rows[-1]["Avisos"] = (stage_rows[-1]["Avisos"] + " · " if stage_rows[-1]["Avisos"] else "") + f"Última tentativa {status_label(result['last_attempt'].get('status'))}: {result['last_attempt'].get('error', '')}"
                if result.get("without_color_support") and result.get("color_unavailable_policy") is None:
                    stage_rows[-1]["Avisos"] = (stage_rows[-1]["Avisos"] + " · " if stage_rows[-1]["Avisos"] else "") + "Versão legada: cores sem suporte foram gravadas como preto; não indicam cor observada."
                candidates = []
                if stage_name == "sparse" and result.get("sparse_cloud"): candidates.append(("Nuvem esparsa PLY", result["sparse_cloud"]["path"]))
                if stage_name == "dense" and result.get("dense_cloud"): candidates.append(("Nuvem densa PLY", result["dense_cloud"]["path"]))
                if stage_name == "process" and result.get("output"): candidates.append(("Nuvem tratada PLY", str(Path("processed") / f"v{result['version']:03d}" / result["output"])))
                if stage_name == "mesh" and result.get("output"): candidates.append(("Malha PLY", str(Path("mesh") / result["output"])))
                for label, relative in candidates:
                    artifact = (run_dir / relative).resolve()
                    if run_dir.resolve() in artifact.parents and artifact.is_file(): artifacts.append((label + suffix, artifact))
        st.dataframe(stage_rows, hide_index=True, width="stretch")
        for label, artifact in artifacts:
            stat = artifact.stat()
            st.download_button(f"Baixar {label}", data=_cached_download(str(artifact), stat.st_mtime_ns, stat.st_size), file_name=artifact.name, mime="application/octet-stream", key=f"download-{artifact.relative_to(run_dir)}")
        if artifacts:
            st.markdown("### Visualização 3D")
            st.caption("Arraste para girar, use a roda do mouse para aproximar e clique duas vezes para voltar ao enquadramento inicial.")
            cloud_options = [(label, path) for label, path in reversed(artifacts) if "nuvem" in label.casefold()]
            mesh_options = [(label, path) for label, path in reversed(artifacts) if "malha" in label.casefold()]
            controls = st.columns(3)
            view_choice = controls[0].selectbox("Vista inicial", ["Ângulo", "Frente", "Lado", "Cima"], key="result-view")
            point_size = controls[1].slider("Tamanho dos pontos", min_value=1, max_value=6, value=2, key="result-point-size")
            show_cameras = controls[2].checkbox("Mostrar câmeras", value=False, key="result-show-cameras", help="As câmeras podem ficar afastadas e reduzir o tamanho aparente do objeto.")
            eyes = {"Ângulo": {"x": 1.4, "y": 1.4, "z": 1.4}, "Frente": {"x": 0, "y": -1.8, "z": 0}, "Lado": {"x": 1.8, "y": 0, "z": 0}, "Cima": {"x": 0, "y": 0, "z": 1.8}}
            scene_settings = {"aspectmode": "data", "camera": {"eye": eyes[view_choice]}, "xaxis_title": "X · unidade arbitrária", "yaxis_title": "Y · unidade arbitrária", "zaxis_title": "Z · unidade arbitrária"}
            chart_config = {"scrollZoom": True, "displaylogo": False, "responsive": True}
            cloud_choice = st.selectbox("Nuvem exibida", range(len(cloud_options)), format_func=lambda index: cloud_options[index][0], key="result-cloud") if cloud_options else None
            cloud_artifact = cloud_options[cloud_choice][1] if cloud_choice is not None else None
            if cloud_artifact:
                try:
                    import numpy as np
                    import plotly.graph_objects as go
                    cloud_stat = cloud_artifact.stat()
                    cloud_preview = _cached_cloud_preview(str(cloud_artifact), cloud_stat.st_mtime_ns, cloud_stat.st_size)
                    sampled_points = np.asarray(cloud_preview["points"])
                    if len(sampled_points):
                        color_values = cloud_preview["colors"] or "#2878b5"
                        traces = [go.Scatter3d(x=sampled_points[:, 0], y=sampled_points[:, 1], z=sampled_points[:, 2],
                                               mode="markers", name="Pontos amostrados", marker={"size": point_size, "color": color_values})]
                        camera_positions = current_run.get("stages", {}).get("sparse", {}).get("camera_centers", [])
                        if show_cameras and camera_positions:
                            camera_xyz = np.asarray([item["xyz"] for item in camera_positions], dtype=float)
                            traces.append(go.Scatter3d(x=camera_xyz[:, 0], y=camera_xyz[:, 1], z=camera_xyz[:, 2],
                                                       mode="markers", name="Centros das câmeras", marker={"size": 5, "color": "#ff4b4b", "symbol": "diamond"}))
                        chart = go.Figure(data=traces)
                        chart.update_layout(title=f"Nuvem · {len(sampled_points):,} de {cloud_preview['total']:,} pontos", height=650, margin={"l": 0, "r": 0, "t": 45, "b": 0}, scene=scene_settings)
                        st.plotly_chart(chart, width="stretch", config=chart_config, key=f"result-cloud-chart-{active}-{view_choice}-{cloud_choice}")
                        if len(sampled_points) < cloud_preview["total"]: st.caption("A visualização usa amostra determinística; o download contém a nuvem integral.")
                    mesh_choice = st.selectbox("Malha exibida", range(len(mesh_options)), format_func=lambda index: mesh_options[index][0], key="result-mesh") if mesh_options else None
                    mesh_artifact = mesh_options[mesh_choice][1] if mesh_choice is not None else None
                    if mesh_artifact:
                        mesh_controls = st.columns(2)
                        result_mesh_mode = mesh_controls[0].selectbox("Exibição da malha", ["Superfície", "Arestas", "Pontos"], key="result-mesh-mode")
                        result_mesh_color = mesh_controls[1].selectbox("Cor da malha", ["Cor por vértice", "Material neutro"], key="result-mesh-color")
                        mesh_stat = mesh_artifact.stat()
                        mesh_preview = _cached_mesh_preview(str(mesh_artifact), mesh_stat.st_mtime_ns, mesh_stat.st_size)
                        if mesh_preview["vertices"] and mesh_preview["triangles"]:
                            vertices = np.asarray(mesh_preview["vertices"])
                            triangles = np.asarray(mesh_preview["triangles"])
                            mesh_trace_options = {"x": vertices[:, 0], "y": vertices[:, 1], "z": vertices[:, 2],
                                                  "i": triangles[:, 0], "j": triangles[:, 1], "k": triangles[:, 2],
                                                  "name": "Faces da prévia QEM", "opacity": 1.0}
                            use_colors = mesh_preview["colors"] and result_mesh_color == "Cor por vértice"
                            if use_colors:
                                mesh_trace_options["vertexcolor"] = mesh_preview["colors"]
                            else:
                                mesh_trace_options["color"] = "#b8b8b8"
                            if result_mesh_mode == "Pontos":
                                mesh_trace = go.Scatter3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], mode="markers", marker={"size": 2, "color": mesh_preview["colors"] if use_colors else "#b8b8b8"}, name="Vértices da prévia")
                            elif result_mesh_mode == "Arestas":
                                edge_array = np.unique(np.sort(np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1), axis=0)
                                edge_points = vertices[edge_array]
                                ex = np.column_stack((edge_points[:, 0, 0], edge_points[:, 1, 0], np.full(len(edge_points), np.nan))).ravel()
                                ey = np.column_stack((edge_points[:, 0, 1], edge_points[:, 1, 1], np.full(len(edge_points), np.nan))).ravel()
                                ez = np.column_stack((edge_points[:, 0, 2], edge_points[:, 1, 2], np.full(len(edge_points), np.nan))).ravel()
                                mesh_trace = go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line={"color": "#3b7184", "width": 1}, name="Arestas da malha")
                            else:
                                mesh_trace = go.Mesh3d(**mesh_trace_options)
                            mesh_chart = go.Figure(data=[mesh_trace])
                            if "desatualizada" in next((label for label, path in artifacts if path == mesh_artifact), ""):
                                st.warning("A malha exibida está desatualizada. Confira a origem e a revisão no histórico.")
                            mesh_chart.update_layout(title=f"Malha · prévia {mesh_preview['displayed_faces']:,} / {mesh_preview['total_faces']:,} faces", height=650, margin={"l": 0, "r": 0, "t": 45, "b": 0}, scene=scene_settings)
                            st.plotly_chart(mesh_chart, width="stretch", config=chart_config, key=f"result-mesh-chart-{active}-{view_choice}-{mesh_choice}-{result_mesh_mode}")
                            st.caption(f"{mesh_preview['method']}; o download permanece integral e não é alterado. { 'Cores por vértice preservadas.' if mesh_preview['has_vertex_colors'] else 'Exibição neutra: sem cores por vértice disponíveis.' }")
                except Exception as exc:
                    st.warning(f"Prévia 3D indisponível: {exc}. Os arquivos válidos continuam disponíveis para download.")
        log_dir = run_dir / "logs"
        if log_dir.is_dir():
            with st.expander("Logs da execução", expanded=False):
                for log in sorted(log_dir.glob("*.log")):
                    log_stat = log.stat()
                    st.download_button(f"Baixar log {log.name}", data=_cached_download(str(log), log_stat.st_mtime_ns, log_stat.st_size), file_name=log.name, mime="text/plain", key=f"log-{log.name}")
        if current_run.get("units"):
            st.caption(current_run["units"])

st.divider()
st.caption("Os resultados são versões locais do projeto. A contagem de câmeras, pontos ou faces e a aparência da prévia não comprovam precisão ou cobertura geométrica.")
