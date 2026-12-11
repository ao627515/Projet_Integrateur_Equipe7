"""Design system sobre et pragmatique pour l'interface documentaire."""

from __future__ import annotations

import html
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from src.app.schemas import ArticleSnippetDTO, ServiceMode
from src.common.constants import (
    DEFAULT_LATENCY_ALERT_MS,
    DEFAULT_UI_MIN_RELATIVE_SCORE_RATIO,
    DEFAULT_UI_MIN_RELEVANCE_SCORE,
)

PALETTE: dict[str, str] = {
    "bg_page": "#F8FAFC",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "border": "#CBD5E1",
    "border_subtle": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_placeholder": "#64748B",
    "accent": "#1E4E79",
    "accent_hover": "#163B5C",
}

LAYOUT: dict[str, int] = {
    "max_width_px": 1360,
    "mobile_breakpoint_px": 640,
    "radius_px": 6,
}

ACTION_STYLES: dict[str, dict[str, str]] = {
    "repondre": {
        "label": "Réponse documentaire",
        "bg": "#ECFDF5",
        "text": "#065F46",
        "border": "#A7F3D0",
    },
    "demander_clarification": {
        "label": "Précision demandée",
        "bg": "#FFFBEB",
        "text": "#92400E",
        "border": "#FDE68A",
    },
    "refuser_hors_champ": {
        "label": "Hors champ / Refus",
        "bg": "#FEF2F2",
        "text": "#991B1B",
        "border": "#FECACA",
    },
}

CONFIDENCE_STYLES: dict[str, dict[str, str]] = {
    "Elevee": {
        "label": "Confiance élevée",
        "bg": "#EFF6FF",
        "text": "#1E40AF",
        "border": "#BFDBFE",
    },
    "Moderee": {
        "label": "Confiance modérée",
        "bg": "#FFFBEB",
        "text": "#92400E",
        "border": "#FDE68A",
    },
    "Faible": {
        "label": "Confiance faible",
        "bg": "#F1F5F9",
        "text": "#475569",
        "border": "#CBD5E1",
    },
}


def _render_badge(text: str, style: Mapping[str, str]) -> str:
    safe_text = html.escape(text)
    return (
        '<span class="app-badge" style="'
        f"background:{style['bg']};"
        f"color:{style['text']};"
        f"border:1px solid {style['border']};"
        f'">{safe_text}</span>'
    )


def render_header(title: str, subtitle: str) -> str:
    """Retourne un en-tête documentaire sobre avec filet de séparation."""
    return (
        '<div class="app-header">'
        f'<h1 class="app-title">{html.escape(title)}</h1>'
        f'<p class="app-subtitle">{html.escape(subtitle)}</p>'
        "</div>"
    )


def render_status_badge(action: str) -> str:
    """Retourne un badge HTML sobre et échappé pour la décision du service."""
    style = ACTION_STYLES.get(action, ACTION_STYLES["demander_clarification"])
    return _render_badge(style["label"], style)


def render_confidence_chip(confidence: str, prob_hc: float) -> str:
    """Retourne un indicateur de confiance documentaire et P(hors_champ)."""
    style = CONFIDENCE_STYLES.get(confidence, CONFIDENCE_STYLES["Moderee"])
    text = f"{style['label']} (P hors champ : {prob_hc:.2f})"
    return _render_badge(text, style)


def render_disclaimer_box(disclaimer_text: str) -> str:
    """Retourne le bandeau discret de mention légale permanente."""
    safe = html.escape(disclaimer_text)
    return f'<div class="app-disclaimer">{safe}</div>'


def build_app_css() -> str:
    """Feuille de style minimaliste responsive PC et mobile à contraste garanti."""
    max_w = LAYOUT["max_width_px"]
    bp = LAYOUT["mobile_breakpoint_px"]
    rad = LAYOUT["radius_px"]
    return f"""
<style>
header[data-testid="stHeader"] {{
    background-color: {PALETTE['bg_page']};
    border-bottom: 1px solid {PALETTE['border_subtle']};
}}
[data-testid="stAppDeployButton"],
.stAppDeployButton {{
    display: none !important;
}}
.stApp {{
    background-color: {PALETTE['bg_page']};
    color: {PALETTE['text_primary']};
}}
.block-container {{
    max-width: {max_w}px;
    padding-top: 1.05rem;
    padding-bottom: 1.15rem;
}}
.app-header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem 1.25rem;
    border-bottom: 2px solid {PALETTE['border_subtle']};
    padding-bottom: 0.45rem;
    margin-bottom: 0.55rem;
}}
.app-title {{
    margin: 0;
    font-size: 1.45rem;
    font-weight: 700;
    color: {PALETTE['text_primary']};
    line-height: 1.2;
}}
.app-subtitle {{
    margin: 0;
    font-size: 0.88rem;
    color: {PALETTE['text_secondary']};
}}
.app-meta-inline {{
    font-size: 0.79rem;
    color: {PALETTE['text_secondary']};
    margin-bottom: 0.5rem;
}}
.app-meta-bar {{
    background: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
    padding: 0.55rem 0.8rem;
    font-size: 0.82rem;
    color: {PALETTE['text_secondary']};
    margin-bottom: 0.65rem;
}}
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p,
[data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['text_primary']};
}}
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {{
    background-color: {PALETTE['bg_surface']} !important;
    color: {PALETTE['text_primary']} !important;
    border: 1px solid {PALETTE['border']} !important;
    border-radius: {rad}px !important;
}}
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stTextInput"] input::placeholder {{
    color: {PALETTE['text_placeholder']} !important;
}}
[data-testid="stTextArea"] textarea:focus,
[data-testid="stTextInput"] input:focus {{
    border-color: {PALETTE['accent']} !important;
    box-shadow: 0 0 0 1px {PALETTE['accent']} !important;
}}
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {{
    background-color: {PALETTE['accent']} !important;
    border-color: {PALETTE['accent']} !important;
    color: {PALETTE['bg_surface']} !important;
    font-weight: 600 !important;
    border-radius: {rad}px !important;
}}
button[kind="primary"] p,
button[kind="primary"] span,
button[kind="primary"] [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span,
button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['bg_surface']} !important;
}}
button[kind="primary"]:hover,
button[kind="primary"]:focus,
button[kind="primary"]:active,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primary"]:focus,
button[data-testid="stBaseButton-primary"]:active {{
    background-color: {PALETTE['accent_hover']} !important;
    border-color: {PALETTE['accent_hover']} !important;
    color: {PALETTE['bg_surface']} !important;
}}
button[kind="primary"]:hover p,
button[kind="primary"]:hover span,
button[kind="primary"]:hover [data-testid="stMarkdownContainer"] p,
button[kind="primary"]:focus p,
button[kind="primary"]:focus span,
button[kind="primary"]:focus [data-testid="stMarkdownContainer"] p,
button[kind="primary"]:active p,
button[kind="primary"]:active span,
button[kind="primary"]:active [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-primary"]:hover p,
button[data-testid="stBaseButton-primary"]:hover span,
button[data-testid="stBaseButton-primary"]:hover [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-primary"]:focus p,
button[data-testid="stBaseButton-primary"]:focus span,
button[data-testid="stBaseButton-primary"]:focus [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-primary"]:active p,
button[data-testid="stBaseButton-primary"]:active span,
button[data-testid="stBaseButton-primary"]:active [data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['bg_surface']} !important;
}}
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {{
    background-color: {PALETTE['bg_surface']} !important;
    border: 1px solid {PALETTE['border']} !important;
    color: {PALETTE['text_primary']} !important;
    font-size: 0.84rem !important;
    border-radius: {rad}px !important;
}}
button[kind="secondary"] p,
button[kind="secondary"] span,
button[kind="secondary"] [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-secondary"] p,
button[data-testid="stBaseButton-secondary"] span,
button[data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['text_primary']} !important;
}}
button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {{
    border-color: {PALETTE['accent']} !important;
    color: {PALETTE['accent']} !important;
}}
button[kind="secondary"]:hover p,
button[kind="secondary"]:hover span,
button[kind="secondary"]:hover [data-testid="stMarkdownContainer"] p,
button[data-testid="stBaseButton-secondary"]:hover p,
button[data-testid="stBaseButton-secondary"]:hover span,
button[data-testid="stBaseButton-secondary"]:hover [data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['accent']} !important;
}}
[data-testid="stExpander"] {{
    background-color: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
}}
.app-badges-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
    margin: 0.25rem 0 0.55rem 0;
}}
.app-badge {{
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 4px;
    font-size: 0.81rem;
    font-weight: 600;
}}
.app-latency {{
    color: {PALETTE['text_secondary']};
    font-size: 0.81rem;
}}
.app-answer-box {{
    background: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-left: 4px solid {PALETTE['accent']};
    border-radius: {rad}px;
    padding: 0.8rem 1rem;
    color: {PALETTE['text_primary']};
    line-height: 1.5;
    font-size: 0.94rem;
    max-height: 390px;
    overflow-y: auto;
    margin-bottom: 0.65rem;
}}
.app-section-title {{
    font-size: 1.02rem;
    font-weight: 700;
    color: {PALETTE['text_primary']};
    margin: 0.25rem 0 0.45rem 0;
}}
.app-article-card {{
    background: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
    padding: 0.8rem 0.95rem;
    max-height: 365px;
    overflow-y: auto;
}}
.app-article-meta {{
    font-size: 0.79rem;
    color: {PALETTE['text_secondary']};
    border-bottom: 1px solid {PALETTE['border_subtle']};
    padding-bottom: 0.4rem;
    margin-bottom: 0.55rem;
}}
.app-article-text {{
    font-size: 0.90rem;
    line-height: 1.52;
    color: {PALETTE['text_primary']};
    white-space: pre-wrap;
}}
.app-disclaimer {{
    background: {PALETTE['bg_subtle']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
    padding: 0.5rem 0.75rem;
    font-size: 0.79rem;
    color: {PALETTE['text_secondary']};
    margin: 0 0 0.55rem 0;
}}
@media (max-width: {bp}px) {{
    .block-container {{
        padding-left: 0.8rem;
        padding-right: 0.8rem;
        padding-top: 1.2rem;
    }}
    .app-title {{
        font-size: 1.45rem;
    }}
    .app-answer-box {{
        padding: 0.85rem 0.9rem;
    }}
}}
</style>
"""


def partition_articles_by_relevance(
    articles: Sequence[ArticleSnippetDTO],
    cited_numbers: Collection[int],
    *,
    min_score: float = DEFAULT_UI_MIN_RELEVANCE_SCORE,
    min_relative_ratio: float = DEFAULT_UI_MIN_RELATIVE_SCORE_RATIO,
) -> tuple[list[ArticleSnippetDTO], list[ArticleSnippetDTO]]:
    """Sépare les articles pertinents des extraits hors sujet ou sous le seuil de score."""
    article_list = list(articles)
    cited_set = set(cited_numbers)
    top_score = max((float(art.score) for art in article_list), default=0.0)
    relevant: list[ArticleSnippetDTO] = []
    low_relevance: list[ArticleSnippetDTO] = []
    for art in article_list:
        score = float(art.score)
        is_relevant = art.numero in cited_set or (
            score >= min_score
            and (top_score <= 0.0 or score >= top_score * min_relative_ratio)
        )
        if is_relevant:
            relevant.append(art)
        else:
            low_relevance.append(art)
    return relevant, low_relevance


def format_search_spinner_message(
    articles_count: int,
    mode: ServiceMode,
    model_metadata: Mapping[str, Any] | None = None,
    *,
    latency_alert_ms: float = DEFAULT_LATENCY_ALERT_MS,
) -> str:
    """Construit le message d'attente en réutilisant le seuil de latence et la fiche modèle."""
    if mode == "articles_seulement":
        return f"Recherche locale dans les {articles_count} articles officiels..."

    latency_s = int(round(latency_alert_ms / 1000.0))
    raw_pct = model_metadata.get("part_latence_sup_10s_pct") if model_metadata else None
    if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool):
        return (
            f"Recherche et synthèse dans les {articles_count} articles officiels... "
            f"(peut dépasser {latency_s} s sur environ {float(raw_pct):.1f} % des questions)"
        )
    return (
        f"Recherche et synthèse dans les {articles_count} articles officiels... "
        f"(peut dépasser {latency_s} s selon la charge de l'API)"
    )


__all__ = [
    "ACTION_STYLES",
    "CONFIDENCE_STYLES",
    "LAYOUT",
    "PALETTE",
    "build_app_css",
    "format_search_spinner_message",
    "partition_articles_by_relevance",
    "render_confidence_chip",
    "render_disclaimer_box",
    "render_header",
    "render_status_badge",
]
