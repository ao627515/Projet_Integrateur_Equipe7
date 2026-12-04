"""DTO Pydantic immuables pour la couche service, l'API et l'interface utilisateur."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.common.constants import DEFAULT_TOP_K
from src.generation.safety import validate_question_text
from src.generation.schemas import ActionType

ServiceMode = Literal["complet", "articles_seulement"]
ConfidenceLevel = Literal["Elevee", "Moderee", "Faible"]

LEGAL_DISCLAIMER: str = (
    "Aide documentaire basée uniquement sur la loi n° 013-2026/ALP du 6 mai 2026 "
    "(Code du travail du Burkina Faso). Cette réponse ne remplace ni un avocat "
    "ni un inspecteur du travail."
)


class ArticleSnippetDTO(BaseModel):
    """Extrait officiel retourné par le moteur de recherche."""

    model_config = ConfigDict(frozen=True)

    numero: int = Field(ge=1)
    titre: str = ""
    chapitre: str = ""
    section: str = ""
    texte: str
    score: float
    pages_pdf: tuple[str, ...] = ()


class AskRequestDTO(BaseModel):
    """Requête utilisateur validée avant exécution du pipeline."""

    model_config = ConfigDict(frozen=True)

    question: str
    mode: ServiceMode = "complet"
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        decision = validate_question_text(value)
        if not decision.allowed:
            raise ValueError(decision.user_message)
        return value.strip()


class AskResponseDTO(BaseModel):
    """Réponse unifiée retournée à l'API et à l'interface."""

    model_config = ConfigDict(frozen=True)

    question_id: str = Field(min_length=1)
    action: ActionType
    decided_by: str = Field(min_length=1)
    mode_effectif: ServiceMode
    bascule_degradee: bool = False
    raison_degradee: str | None = None
    reponse: str
    articles: tuple[ArticleSnippetDTO, ...] = ()
    articles_cites: tuple[int, ...] = ()
    citations_valides: bool | None = None
    confiance_documentaire: ConfidenceLevel
    prob_hors_champ: float = Field(ge=0.0, le=1.0)
    renvoi_externe_detecte: bool = False
    avertissements: tuple[str, ...] = ()
    mention_legale: str = LEGAL_DISCLAIMER
    model_used: str | None = None
    profile_name: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)


class HealthResponseDTO(BaseModel):
    """État de santé et métadonnées du modèle actif exposés sur GET /health."""

    model_config = ConfigDict(frozen=True)

    status: str = "ok"
    profile_name: str = Field(min_length=1)
    feature_schema: str = Field(min_length=1)
    model_metadata: dict[str, Any] = Field(default_factory=dict)
    versions: dict[str, Any] = Field(default_factory=dict)
    metrics_validation: dict[str, Any] = Field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    articles_count: int = Field(ge=0)
    llm_ready: bool
    llm_status_reason: str | None = None


__all__ = [
    "ArticleSnippetDTO",
    "AskRequestDTO",
    "AskResponseDTO",
    "ConfidenceLevel",
    "HealthResponseDTO",
    "LEGAL_DISCLAIMER",
    "ServiceMode",
]
