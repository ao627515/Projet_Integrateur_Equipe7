"""DTO Pydantic immuables pour la configuration, la vérification et la cascade LLM."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from src.retrieval.base import QueryInput
from src.retrieval.schemas import ArticleDTO

ActionType = Literal["repondre", "demander_clarification", "refuser_hors_champ"]
RoutingStrategyType = Literal["single", "fallback", "round_robin"]
DecisionSourceType = Literal["stage1_retrieval", "stage2_llm", "fallback_degraded"]
ReasoningEffortType = Literal["none", "minimal", "low", "medium", "high"]


class LLMConfigDTO(BaseModel):
    """Configuration immuable du fournisseur et du routage multi-modèles chargée depuis .env."""

    model_config = ConfigDict(frozen=True)

    models: tuple[str, ...] = Field(min_length=1)
    routing_strategy: RoutingStrategyType = "fallback"
    temperature: float = Field(default=0.0, ge=0.0, le=0.2)
    timeout_s: float = Field(default=15.0, gt=0.0)
    max_tokens: int = Field(default=600, ge=64, le=4096)
    call_delay_s: float = Field(default=0.0, ge=0.0, le=60.0)
    max_retries_429: int = Field(default=0, ge=0, le=5)
    retry_backoff_s: float = Field(default=2.0, ge=0.0, le=30.0)
    reasoning_effort: ReasoningEffortType | None = None
    api_key: SecretStr | None = None
    api_base: str | None = None

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value if item and item.strip())
        if not cleaned:
            raise ValueError("La liste des modèles LLM ne peut pas être vide.")
        return cleaned

    @field_validator("api_base")
    @classmethod
    def _clean_api_base(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class GenerationRequestDTO(BaseModel):
    """Entrée stricte transmise à l'étage LLM sans aucune annotation d'évaluation."""

    model_config = ConfigDict(frozen=True)

    query: QueryInput
    articles: tuple[ArticleDTO, ...] = ()
    stage1_action: ActionType = "repondre"
    stage1_prob_hc: float | None = Field(default=None, ge=0.0, le=1.0)


class LLMAttemptDTO(BaseModel):
    """Trace d'une tentative d'appel sur un modèle LLM."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    success: bool
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_type: str | None = None
    status_code: int | None = None
    error_message: str | None = None


class LLMCompletionDTO(BaseModel):
    """Réponse brute normalisée retournée par un backend LLM."""

    model_config = ConfigDict(frozen=True)

    content: str
    model_used: str = Field(min_length=1)
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    attempts: tuple[LLMAttemptDTO, ...] = ()


class GroundedVerificationDTO(BaseModel):
    """Verdict structuré du 2e filtre LLM accompagné du contrôle des citations."""

    model_config = ConfigDict(frozen=True)

    action: ActionType
    reponse: str = ""
    articles_cites: tuple[int, ...] = ()
    renvoi_externe_detecte: bool = False
    raison: str = ""
    citations_valides: bool = True


class CascadeDecisionDTO(BaseModel):
    """Décision finale unifiée issue de la cascade 1er filtre + 2e filtre LLM."""

    model_config = ConfigDict(frozen=True)

    question_id: str = Field(min_length=1)
    final_action: ActionType
    decided_by: DecisionSourceType
    articles_retournes: tuple[int, ...] = ()
    verification: GroundedVerificationDTO | None = None
    model_used: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    attempts: tuple[LLMAttemptDTO, ...] = ()
    error_message: str | None = None


class LLMAuditRecordDTO(BaseModel):
    """Enregistrement d'audit sérialisable en JSONL pour chaque décision."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    stage1_action: ActionType
    final_action: ActionType
    decided_by: DecisionSourceType
    model_used: str | None = None
    articles_retournes: tuple[int, ...] = ()
    articles_cites: tuple[int, ...] = ()
    citations_valides: bool | None = None
    renvoi_externe_detecte: bool | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    attempts: tuple[LLMAttemptDTO, ...] = ()
    error_message: str | None = None


__all__ = [
    "ActionType",
    "CascadeDecisionDTO",
    "DecisionSourceType",
    "GenerationRequestDTO",
    "GroundedVerificationDTO",
    "LLMAttemptDTO",
    "LLMAuditRecordDTO",
    "LLMCompletionDTO",
    "LLMConfigDTO",
    "ReasoningEffortType",
    "RoutingStrategyType",
]
