"""Design system sobre et pragmatique pour l'interface documentaire."""

from __future__ import annotations

import html
from typing import Mapping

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
    "max_width_px": 860,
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
.stApp {{
    background-color: {PALETTE['bg_page']};
    color: {PALETTE['text_primary']};
}}
.block-container {{
    max-width: {max_w}px;
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
}}
.app-header {{
    border-bottom: 2px solid {PALETTE['border_subtle']};
    padding-bottom: 0.75rem;
    margin-bottom: 0.9rem;
}}
.app-title {{
    margin: 0;
    font-size: 1.85rem;
    font-weight: 700;
    color: {PALETTE['text_primary']};
    line-height: 1.25;
}}
.app-subtitle {{
    margin: 0.25rem 0 0 0;
    font-size: 0.96rem;
    color: {PALETTE['text_secondary']};
}}
.app-meta-bar {{
    background: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
    padding: 0.6rem 0.9rem;
    font-size: 0.86rem;
    color: {PALETTE['text_secondary']};
    margin-bottom: 1rem;
}}
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p,
[data-testid="stMarkdownContainer"] p {{
    color: {PALETTE['text_primary']};
}}
[data-testid="stTextArea"] textarea {{
    background-color: {PALETTE['bg_surface']} !important;
    color: {PALETTE['text_primary']} !important;
    border: 1px solid {PALETTE['border']} !important;
    border-radius: {rad}px !important;
}}
[data-testid="stTextArea"] textarea::placeholder {{
    color: {PALETTE['text_placeholder']} !important;
}}
[data-testid="stTextArea"] textarea:focus {{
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
    gap: 0.5rem;
    align-items: center;
    margin: 0.65rem 0 0.9rem 0;
}}
.app-badge {{
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 4px;
    font-size: 0.84rem;
    font-weight: 600;
}}
.app-latency {{
    color: {PALETTE['text_secondary']};
    font-size: 0.84rem;
}}
.app-answer-box {{
    background: {PALETTE['bg_surface']};
    border: 1px solid {PALETTE['border']};
    border-left: 4px solid {PALETTE['accent']};
    border-radius: {rad}px;
    padding: 1rem 1.15rem;
    color: {PALETTE['text_primary']};
    line-height: 1.6;
    margin-bottom: 1rem;
}}
.app-disclaimer {{
    background: {PALETTE['bg_subtle']};
    border: 1px solid {PALETTE['border']};
    border-radius: {rad}px;
    padding: 0.7rem 0.9rem;
    font-size: 0.84rem;
    color: {PALETTE['text_secondary']};
    margin-top: 1.25rem;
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


__all__ = [
    "ACTION_STYLES",
    "CONFIDENCE_STYLES",
    "LAYOUT",
    "PALETTE",
    "build_app_css",
    "render_confidence_chip",
    "render_disclaimer_box",
    "render_header",
    "render_status_badge",
]
