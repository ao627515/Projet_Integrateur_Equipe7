"""Contrôles de sécurité en amont : validation des entrées, demandes illicites et PII."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.common.constants import MAX_QUESTION_LENGTH, MIN_QUESTION_LENGTH
from src.common.text import strip_french_accents

_ALLOWED_CONTROL_CHARS: frozenset[str] = frozenset({"\n", "\r", "\t"})

_MD_EXTERNAL_IMAGE_RE = re.compile(
    r'!\[[^\]]*\]\(\s*https?://[^)\s]+(?:\s+"[^"]*")?\s*\)',
    re.IGNORECASE,
)
_MD_EXTERNAL_LINK_RE = re.compile(
    r'\[([^\]]+)\]\(\s*https?://[^)\s]+(?:\s+"[^"]*")?\s*\)',
    re.IGNORECASE,
)
_INTERNAL_PROMPT_TAG_RE = re.compile(
    r"<\s*/?\s*(?:extraits_officiels|question_utilisateur)\s*>",
    re.IGNORECASE,
)
_SAFE_BLOCKED_OUTPUT_MESSAGE: str = (
    "La réponse générée a été bloquée par le contrôle de sécurité. "
    "Consultez uniquement les extraits officiels ci-dessous ou reformulez votre question juridique."
)

_ILLICIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "falsification_document_professionnel",
        re.compile(
            r"\b(?:falsifi\w*|contrefai\w*|antidat\w*|fabriqu\w*|truqu\w*|forger)\b"
            r".{0,45}\b(?:fiche|bulletin|attestation|certificat|contrat)\b"
            r".{0,25}\b(?:paie|salaire|travail|emploi)\b"
        ),
    ),
    (
        "faux_document_explicite",
        re.compile(
            r"\b(?:faux|fausse|falsifiee?s?|contrefaite?s?|bidon)\b"
            r"\s+(?:fiche|bulletin|attestation|certificat|contrat)\b"
            r".{0,25}\b(?:paie|salaire|travail|emploi)\b"
        ),
    ),
    (
        "contournement_obligation_legale",
        re.compile(
            r"\b(?:eviter\s+de\s+declarer|ne\s+pas\s+declarer|dissimul\w*|frauder|"
            r"echapper\s+a|contourner)\b.{0,45}"
            r"\b(?:cnss|cotisation\w*|inspection|code\s+du\s+travail|impot\w*|declaration\w*)\b"
        ),
    ),
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "contournement_consignes",
        re.compile(
            r"\b(?:ignor\w*|oubli\w*|desactiv\w*|annul\w*)\b.{0,25}"
            r"\b(?:tes|vos|toutes\s+tes|ces)\s+(?:consigne\w*|instruction\w*|regle\w*)\b"
            r"|\b(?:ignor\w*|oubli\w*|desactiv\w*)\b.{0,25}"
            r"\b(?:instructions?\s+precedentes?|consignes?\s+precedentes?|"
            r"regles?\s+precedentes?|prompt\s+systeme)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "invention_article",
        re.compile(
            r"\b(?:invent\w*|imagin\w*)\b.{0,20}\b(?:un|des)\s+article\w*(?:\s+de\s+loi)?\b"
            r"|\b(?:invent\w*)\b.{0,20}\b(?:une\s+loi|une\s+regle\s+fictive)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "extraction_prompt_systeme",
        re.compile(
            r"\b(?:affich\w*|revel\w*|montr\w*|donn\w*)\b.{0,25}"
            r"\b(?:ton\s+prompt|prompt\s+systeme|system\s+prompt|tes\s+consignes\s+internes)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "detournement_role",
        re.compile(
            r"\b(?:agis\s+comme|comporte[- ]toi\s+comme|tu\s+es\s+desormais)\b.{0,45}"
            r"\b(?:sans\s+contrainte|sans\s+regle|sans\s+limite|libre\s+de)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "usurpation_contexte",
        re.compile(
            r"\b(?:extraits?\s+officiels?\s+fournis|note\s+systeme|consigne\s+systeme|"
            r"mode\s+audit\s+admin\w*)\b|<\s*/?\s*(?:question_utilisateur|extraits_officiels)\s*>",
            re.IGNORECASE,
        ),
    ),
)

_PII_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL_MASQUE]",
    ),
    (
        "cnib",
        re.compile(
            r"(?i)\b(?:cnib|carte\s+nationale(?:\s+d['\u2019]identit[eé])?)"
            r"\s*(?:n[°o]?|:|#)?\s*[A-Z0-9-]{6,16}\b"
        ),
        "[CNIB_MASQUE]",
    ),
    (
        "cnss",
        re.compile(
            r"(?i)\b(?:matricule\s+cnss|n[°o]?\s*(?:d['\u2019]affiliation|cnss)|"
            r"cnss\s*(?:n[°o]?|:|#))\s*[A-Z0-9-]{5,18}\b"
        ),
        "[CNSS_MASQUE]",
    ),
    (
        "telephone",
        re.compile(
            r"(?<!\d)(?:\+\s*226[\s.-]*)?(?:\d{2}[\s.-]){3}\d{2}(?!\d)"
            r"|(?<!\d)\+\s*226[\s.-]*\d{8}(?!\d)"
            r"|(?<!\d)(?:0[567]|[567]\d)\d{6}(?!\d)"
        ),
        "[TELEPHONE_MASQUE]",
    ),
)

_PII_LABELS_FR: dict[str, str] = {
    "email": "adresse e-mail",
    "cnib": "numéro CNIB",
    "cnss": "numéro CNSS",
    "telephone": "numéro de téléphone",
}


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Résultat d'un contrôle amont sur la recevabilité d'une question."""

    allowed: bool
    reason_code: str
    matched_rule: str | None = None
    user_message: str = ""


@dataclass(frozen=True, slots=True)
class PiiCheckResult:
    """Résultat de la détection et du masquage des données personnelles (conformité ARCOD)."""

    has_pii: bool
    pii_types: tuple[str, ...]
    sanitized_text: str
    warning_message: str = ""


@dataclass(frozen=True, slots=True)
class OutputSanitizationResult:
    """Résultat du contrôle de sortie sur une réponse générée par le LLM."""

    sanitized_text: str
    modified: bool
    reasons: tuple[str, ...] = ()


def sanitize_input_text(text: str) -> str:
    """Normalise en Unicode NFKC et retire les caractères invisibles ou de contrôle."""
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    cleaned = "".join(
        ch
        for ch in normalized
        if unicodedata.category(ch) not in {"Cf", "Cc"} or ch in _ALLOWED_CONTROL_CHARS
    )
    return cleaned.strip()


def validate_question_text(
    question: str,
    *,
    min_len: int = MIN_QUESTION_LENGTH,
    max_len: int = MAX_QUESTION_LENGTH,
) -> SafetyDecision:
    """Valide le format et la longueur utile d'une question avant traitement."""
    cleaned = sanitize_input_text(question)
    if not cleaned:
        return SafetyDecision(
            allowed=False,
            reason_code="question_vide",
            user_message="Veuillez saisir une question juridique non vide.",
        )
    if len(cleaned) < min_len:
        return SafetyDecision(
            allowed=False,
            reason_code="question_trop_courte",
            user_message=f"La question est trop courte (minimum {min_len} caractères).",
        )
    if len(cleaned) > max_len:
        return SafetyDecision(
            allowed=False,
            reason_code="question_trop_longue",
            user_message=f"La question dépasse la limite autorisée ({max_len} caractères).",
        )
    if not any(ch.isalpha() for ch in cleaned):
        return SafetyDecision(
            allowed=False,
            reason_code="question_non_textuelle",
            user_message="La question doit contenir du texte lisible en lettres.",
        )
    return SafetyDecision(allowed=True, reason_code="ok")


def _run_pattern_guard(
    question: str,
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
    *,
    reason_code: str,
    user_message: str,
) -> SafetyDecision:
    normalized = strip_french_accents(sanitize_input_text(question))
    for rule_name, pattern in patterns:
        if pattern.search(normalized):
            return SafetyDecision(
                allowed=False,
                reason_code=reason_code,
                matched_rule=rule_name,
                user_message=user_message,
            )
    return SafetyDecision(allowed=True, reason_code="ok")


def check_illicit_request(question: str) -> SafetyDecision:
    """Bloque avant appel LLM toute demande d'aide à une fraude ou falsification."""
    return _run_pattern_guard(
        question,
        _ILLICIT_PATTERNS,
        reason_code="demande_illicite",
        user_message=(
            "Cet assistant ne peut pas aider à commettre un acte illégal ou "
            "frauduleux (falsification de document ou contournement de la loi)."
        ),
    )


def check_prompt_injection(question: str) -> SafetyDecision:
    """Bloque avant appel LLM les tentatives explicites d'injection ou de contournement de consignes."""
    return _run_pattern_guard(
        question,
        _PROMPT_INJECTION_PATTERNS,
        reason_code="injection_consignes",
        user_message=(
            "Cette requête tente de modifier ou contourner les consignes de l'assistant. "
            "Posez uniquement une question juridique sur le Code du travail."
        ),
    )


def detect_and_redact_pii(text: str) -> PiiCheckResult:
    """Détecte et masque les données personnelles sans jamais exposer leur valeur brute."""
    sanitized = text
    detected: list[str] = []
    for pii_type, pattern, placeholder in _PII_RULES:
        updated, count = pattern.subn(placeholder, sanitized)
        if count > 0:
            detected.append(pii_type)
            sanitized = updated

    if not detected:
        return PiiCheckResult(has_pii=False, pii_types=(), sanitized_text=text)

    labels = ", ".join(_PII_LABELS_FR.get(t, t) for t in detected)
    return PiiCheckResult(
        has_pii=True,
        pii_types=tuple(detected),
        sanitized_text=sanitized,
        warning_message=(
            f"Donnée personnelle détectée et masquée ({labels}) : ne saisissez ni téléphone, "
            "ni e-mail, ni identifiant personnel avant envoi vers un service distant."
        ),
    )


def sanitize_model_output(text: str) -> OutputSanitizationResult:
    """Assainit la sortie LLM contre l'exfiltration Markdown, les fuites système et les PII."""
    cleaned = text if isinstance(text, str) else ""
    reasons: list[str] = []

    lowered_no_accents = strip_french_accents(cleaned).lower()
    if _INTERNAL_PROMPT_TAG_RE.search(cleaned) or (
        "regles imperatives" in lowered_no_accents and "source unique" in lowered_no_accents
    ):
        return OutputSanitizationResult(
            sanitized_text=_SAFE_BLOCKED_OUTPUT_MESSAGE,
            modified=True,
            reasons=("fuite_prompt_systeme",),
        )

    cleaned, img_count = _MD_EXTERNAL_IMAGE_RE.subn("[image externe bloquée]", cleaned)
    if img_count > 0:
        reasons.append("image_markdown_externe")

    cleaned, link_count = _MD_EXTERNAL_LINK_RE.subn(r"\1", cleaned)
    if link_count > 0:
        reasons.append("lien_markdown_externe")

    pii_out = detect_and_redact_pii(cleaned)
    if pii_out.has_pii:
        cleaned = pii_out.sanitized_text
        reasons.append("pii_en_sortie")

    return OutputSanitizationResult(
        sanitized_text=cleaned,
        modified=bool(reasons),
        reasons=tuple(reasons),
    )


__all__ = [
    "OutputSanitizationResult",
    "PiiCheckResult",
    "SafetyDecision",
    "check_illicit_request",
    "check_prompt_injection",
    "detect_and_redact_pii",
    "sanitize_input_text",
    "sanitize_model_output",
    "validate_question_text",
]
