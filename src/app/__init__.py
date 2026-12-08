"""Couche applicative pilotée par configuration (profils, artefacts, indexation)."""

from __future__ import annotations

from typing import Any

from src.app.artifacts import (
    FEATURE_NAMES_BY_SCHEMA,
    ArticlesIndexArtifact,
    JsonStage1Scorer,
    explain_stage1_model,
    extract_profile_stage1_features,
    load_articles_index,
    load_model_card,
    save_articles_index,
    save_model_card,
)
from src.app.client import (
    ApiAssistantClient,
    BackendClientError,
    resolve_api_base_url,
)
from src.app.config import (
    FeatureSchema,
    ProfileConfig,
    PrototypeConfig,
    RetrievalMode,
    RetrieverBundle,
    build_retriever_from_profile,
    load_prototype_config,
    resolve_model_metadata,
)
from src.app.schemas import (
    LEGAL_DISCLAIMER,
    ArticleSnippetDTO,
    AskRequestDTO,
    AskResponseDTO,
    ConfidenceLevel,
    HealthResponseDTO,
    ServiceMode,
)
from src.app.service import AssistantService, classify_documentary_confidence
from src.app.telemetry import (
    AppInteractionLogger,
    AppTelemetryRecord,
    JsonlAppInteractionLogger,
)


def __getattr__(name: str) -> Any:
    """Import paresseux du constructeur CLI pour éviter tout avertissement runpy."""
    if name in ("BuildIndexSummary", "build_prototype_artifacts"):
        from src.app import build_index

        return getattr(build_index, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ApiAssistantClient",
    "AppInteractionLogger",
    "AppTelemetryRecord",
    "ArticleSnippetDTO",
    "ArticlesIndexArtifact",
    "AskRequestDTO",
    "AskResponseDTO",
    "AssistantService",
    "BackendClientError",
    "BuildIndexSummary",
    "ConfidenceLevel",
    "FEATURE_NAMES_BY_SCHEMA",
    "FeatureSchema",
    "HealthResponseDTO",
    "JsonStage1Scorer",
    "JsonlAppInteractionLogger",
    "LEGAL_DISCLAIMER",
    "ProfileConfig",
    "PrototypeConfig",
    "RetrievalMode",
    "RetrieverBundle",
    "ServiceMode",
    "build_prototype_artifacts",
    "build_retriever_from_profile",
    "classify_documentary_confidence",
    "explain_stage1_model",
    "extract_profile_stage1_features",
    "load_articles_index",
    "load_model_card",
    "load_prototype_config",
    "resolve_api_base_url",
    "resolve_model_metadata",
    "save_articles_index",
    "save_model_card",
]
