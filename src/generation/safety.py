"""Contrôles de sécurité en amont : validation des entrées, demandes illicites et PII."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.common.constants import MAX_QUESTION_LENGTH, MIN_QUESTION_LENGTH
from src.common.text import strip_french_accents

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


def validate_question_text(
    question: str,
    *,
    min_len: int = MIN_QUESTION_LENGTH,
    max_len: int = MAX_QUESTION_LENGTH,
) -> SafetyDecision:
    """Valide le format et la longueur utile d'une question avant traitement."""
    cleaned = question.strip() if isinstance(question, str) else ""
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


def check_illicit_request(question: str) -> SafetyDecision:
    """Bloque avant appel LLM toute demande d'aide à une fraude ou falsification."""
    normalized = strip_french_accents(question.strip())
    for rule_name, pattern in _ILLICIT_PATTERNS:
        if pattern.search(normalized):
            return SafetyDecision(
                allowed=False,
                reason_code="demande_illicite",
                matched_rule=rule_name,
                user_message=(
                    "Cet assistant ne peut pas aider à commettre un acte illégal ou "
                    "frauduleux (falsification de document ou contournement de la loi)."
                ),
            )
    return SafetyDecision(allowed=True, reason_code="ok")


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


__all__ = [
    "PiiCheckResult",
    "SafetyDecision",
    "check_illicit_request",
    "detect_and_redact_pii",
    "validate_question_text",
]
