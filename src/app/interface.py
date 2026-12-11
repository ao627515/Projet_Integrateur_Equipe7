"""Interface web Streamlit sobre et responsive (API FastAPI ou mode local)."""

from __future__ import annotations

import html

import streamlit as st

from src.app.client import (
    ApiAssistantClient,
    BackendClientError,
    resolve_api_base_url,
)
from src.app.design_system import (
    build_app_css,
    format_search_spinner_message,
    partition_articles_by_relevance,
    render_confidence_chip,
    render_disclaimer_box,
    render_header,
    render_status_badge,
)
from src.app.schemas import (
    LEGAL_DISCLAIMER,
    AskResponseDTO,
    HealthResponseDTO,
    ServiceMode,
)
from src.app.service import AssistantService
from src.common.constants import (
    DEFAULT_TOP_K,
    MAX_QUESTION_LENGTH,
    MIN_QUESTION_LENGTH,
)
from src.generation.safety import validate_question_text

_QUICK_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "Période d'essai",
        "Combien de fois peut-on renouveler une période d'essai et sous quelle forme ?",
    ),
    (
        "Préavis licenciement",
        "Quel est le délai de préavis en cas de licenciement d'un salarié ?",
    ),
    (
        "Congés payés",
        "Quelle est la durée annuelle des congés payés et comment est calculée l'allocation ?",
    ),
)


@st.cache_resource(show_spinner=False)
def _load_cached_service() -> AssistantService:
    return AssistantService.from_artifacts()


def _resolve_backend() -> tuple[ApiAssistantClient | AssistantService, str]:
    """Connecte l'interface à l'API FastAPI si active, sinon au service local."""
    cached = st.session_state.get("_resolved_backend")
    if cached is not None:
        return cached
    api_url = resolve_api_base_url()
    resolved = (
        (ApiAssistantClient(api_url), f"API ({api_url})")
        if api_url
        else (_load_cached_service(), "Local embarqué")
    )
    st.session_state["_resolved_backend"] = resolved
    return resolved


def _set_example_question(text: str) -> None:
    st.session_state["question_input"] = text


def _render_sidebar_health(health: HealthResponseDTO, backend_label: str) -> None:
    meta = health.model_metadata
    profile = html.escape(health.profile_name)
    emb = html.escape(str(meta.get("embedding_model") or "BM25 uniquement"))
    licence = html.escape(str(meta.get("licence") or "Non spécifiée"))
    articles_n = health.articles_count
    llm_state = (
        "Synthèse IA active"
        if health.llm_ready
        else "Mode articles seuls (sans clé API)"
    )
    with st.sidebar:
        st.markdown("### Paramètres système")
        st.markdown(
            '<div class="app-meta-bar">'
            f"<strong>Profil :</strong> {profile}<br>"
            f"<strong>Modèle :</strong> {emb} ({licence})<br>"
            f"<strong>Corpus :</strong> {articles_n} articles<br>"
            f"<strong>Backend :</strong> {html.escape(backend_label)}<br>"
            f"<strong>État :</strong> {html.escape(llm_state)}"
            "</div>",
            unsafe_allow_html=True,
        )


def _render_inline_status(health: HealthResponseDTO, backend_label: str) -> None:
    meta = health.model_metadata
    emb = html.escape(str(meta.get("embedding_model") or "BM25"))
    llm_state = "Synthèse IA active" if health.llm_ready else "Articles seuls (hors ligne)"
    st.markdown(
        '<div class="app-meta-inline">'
        f"<strong>Profil :</strong> {html.escape(health.profile_name)} · "
        f"<strong>Modèle :</strong> {emb} · "
        f"<strong>Corpus :</strong> {health.articles_count} articles · "
        f"<strong>Backend :</strong> {html.escape(backend_label)} · "
        f"<strong>État :</strong> {html.escape(llm_state)}"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_article_card(art, is_cited: bool, *, is_low_relevance: bool = False) -> None:
    pages = ", ".join(art.pages_pdf) if art.pages_pdf else "n.c."
    cited_badge = " · <strong>[cité]</strong>" if is_cited else ""
    low_rel_badge = " · <em>[peu pertinent]</em>" if is_low_relevance else ""
    hierarchy = " / ".join(part for part in (art.titre, art.chapitre, art.section) if part)
    safe_hierarchy = html.escape(hierarchy or "Code du travail")
    safe_text = html.escape(art.texte)
    st.markdown(
        '<div class="app-article-card">'
        f'<div class="app-article-meta"><strong>Article {art.numero}</strong>{cited_badge}{low_rel_badge}'
        f" · score {art.score:.3f} · {html.escape(pages)}<br>{safe_hierarchy}</div>"
        f'<div class="app-article-text">{safe_text}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_answer_block(resp: AskResponseDTO) -> None:
    """Affiche les badges, l'avertissement légal en tête puis la réponse."""
    badges = (
        '<div class="app-badges-row">'
        f"{render_status_badge(resp.action)}"
        f"{render_confidence_chip(resp.confiance_documentaire, resp.prob_hors_champ)}"
        f'<span class="app-latency">Temps : {resp.latency_ms:.0f} ms</span>'
        "</div>"
    )
    st.markdown(badges, unsafe_allow_html=True)
    for warn in resp.avertissements:
        st.warning(warn)
    st.markdown(render_disclaimer_box(resp.mention_legale), unsafe_allow_html=True)
    safe_answer = html.escape(resp.reponse).replace("\n", "<br>")
    st.markdown(f'<div class="app-answer-box">{safe_answer}</div>', unsafe_allow_html=True)


def _render_response(resp: AskResponseDTO) -> None:
    if not resp.articles:
        _render_answer_block(resp)
        return

    col_ans, col_arts = st.columns([1.15, 1.0], gap="large")
    with col_ans:
        _render_answer_block(resp)

    with col_arts:
        relevant, low_relevance = partition_articles_by_relevance(
            resp.articles, resp.articles_cites
        )
        st.markdown(
            f'<div class="app-section-title">Extraits officiels pertinents ({len(relevant)})</div>',
            unsafe_allow_html=True,
        )
        if relevant:
            tab_labels = [
                (
                    f"Art. {art.numero} [cité]"
                    if art.numero in resp.articles_cites
                    else f"Art. {art.numero}"
                )
                for art in relevant
            ]
            tabs = st.tabs(tab_labels)
            for tab, art in zip(tabs, relevant):
                with tab:
                    _render_article_card(art, art.numero in resp.articles_cites)
        else:
            st.caption("Aucun extrait au-dessus du seuil de pertinence.")

        if low_relevance:
            with st.expander(
                f"Autres extraits peu pertinents ({len(low_relevance)})",
                expanded=False,
            ):
                for art in low_relevance:
                    _render_article_card(art, False, is_low_relevance=True)


def main() -> None:
    """Point d'entrée principal de l'interface Streamlit."""
    st.set_page_config(
        page_title="Code du travail 2026 | Assistant documentaire",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(build_app_css(), unsafe_allow_html=True)
    st.markdown(
        render_header(
            "Code du travail 2026",
            "Assistant documentaire sur la loi n° 013-2026/ALP (Burkina Faso)",
        ),
        unsafe_allow_html=True,
    )

    try:
        backend, backend_label = _resolve_backend()
        health = st.session_state.get("_cached_health")
        if health is None:
            health = backend.health()
            st.session_state["_cached_health"] = health
    except (FileNotFoundError, ValueError, RuntimeError, BackendClientError) as exc:
        st.session_state.pop("_resolved_backend", None)
        st.session_state.pop("_cached_health", None)
        st.error(
            f"Impossible de démarrer le service : {exc}\n\n"
            "Vérifiez les artefacts (`python -m src.app.build_index`) ou l'API (`uvicorn src.app.api:app`)."
        )
        st.stop()
        return

    _render_sidebar_health(health, backend_label)
    _render_inline_status(health, backend_label)

    mode_labels = {
        "Complet (avec synthèse IA)": "complet",
        "Hors connexion (articles seuls)": "articles_seulement",
    }
    q_col, mode_col, btn_col = st.columns([5.2, 2.2, 1.1], vertical_alignment="bottom")
    with q_col:
        question = st.text_input(
            "Votre question juridique",
            key="question_input",
            placeholder="Exemple : Combien de fois peut-on renouveler une période d'essai ?",
            max_chars=MAX_QUESTION_LENGTH,
            help=f"Entre {MIN_QUESTION_LENGTH} et {MAX_QUESTION_LENGTH} caractères, sans données personnelles.",
        )
    with mode_col:
        selected_label = st.selectbox(
            "Mode de consultation",
            options=list(mode_labels.keys()),
            index=0 if health.llm_ready else 1,
        )
    with btn_col:
        submitted = st.button("Rechercher", type="primary", width="stretch")

    ex_cols = st.columns([1.2, 1.35, 1.15, 4.3])
    for col, (label, sample_q) in zip(ex_cols, _QUICK_EXAMPLES):
        with col:
            st.button(
                label,
                key=f"ex_{label}",
                width="stretch",
                on_click=_set_example_question,
                args=(sample_q,),
            )

    mode_value: ServiceMode = mode_labels[selected_label]  # type: ignore[assignment]

    if submitted:
        check = validate_question_text(question)
        if not check.allowed:
            st.warning(check.user_message)
        else:
            spinner_msg = format_search_spinner_message(
                health.articles_count,
                mode_value,
                health.model_metadata,
            )
            with st.spinner(spinner_msg):
                try:
                    response = backend.ask(question, mode=mode_value, top_k=DEFAULT_TOP_K)
                except ValueError as exc:
                    st.warning(str(exc))
                except BackendClientError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(
                        f"Une erreur inattendue est survenue ({type(exc).__name__}). "
                        "Réessayez ou basculez vers le mode Hors connexion."
                    )
                else:
                    st.session_state["last_response"] = response

    last_response: AskResponseDTO | None = st.session_state.get("last_response")
    if last_response is not None:
        _render_response(last_response)
    else:
        st.markdown(render_disclaimer_box(LEGAL_DISCLAIMER), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
