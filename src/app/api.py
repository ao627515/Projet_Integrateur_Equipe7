"""API REST FastAPI découplée du moteur de calcul (délégation à AssistantService)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

from fastapi import FastAPI, HTTPException

from src.app.schemas import AskRequestDTO, AskResponseDTO, HealthResponseDTO
from src.app.service import AssistantService
from src.generation.prompts import SYSTEM_PROMPT_VERSION

logger = logging.getLogger(__name__)


def create_app(
    service: AssistantService | None = None,
    *,
    startup_loader: Callable[[], AssistantService] | None = None,
) -> FastAPI:
    """Construit l'application FastAPI avec injection de service ou chargement lifespan."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.service = service
        application.state.startup_error = None
        if service is None:
            loader = startup_loader or AssistantService.from_artifacts
            try:
                application.state.service = loader()
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                application.state.startup_error = (
                    f"{exc} Vérifiez les artefacts ou exécutez 'python -m src.app.build_index'."
                )
        yield

    application = FastAPI(
        title="Assistant Code du travail du Burkina Faso (Loi n° 013-2026/ALP)",
        version=SYSTEM_PROMPT_VERSION,
        description=(
            "API documentaire fondée uniquement sur le texte officiel du Code du travail "
            "2026 avec filtre amont de hors champ et garde-fous de conformité."
        ),
        lifespan=lifespan,
    )
    application.state.service = service
    application.state.startup_error = None

    def _require_service() -> AssistantService:
        active_service: AssistantService | None = application.state.service
        if active_service is None:
            detail = (
                application.state.startup_error
                or "Service non initialisé : lancez 'python -m src.app.build_index'."
            )
            raise HTTPException(status_code=503, detail=detail)
        return active_service

    @application.get(
        "/health",
        response_model=HealthResponseDTO,
        summary="État du service et métadonnées du modèle actif",
    )
    def health() -> HealthResponseDTO:
        active_service = _require_service()
        try:
            return active_service.health()
        except Exception as exc:
            logger.exception("Erreur interne sur GET /health : %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Erreur interne lors de la lecture de l'état du service.",
            ) from exc

    @application.post(
        "/ask",
        response_model=AskResponseDTO,
        summary="Soumettre une question juridique au pipeline documentaire",
    )
    def ask(payload: AskRequestDTO) -> AskResponseDTO:
        active_service = _require_service()
        try:
            return active_service.ask(
                payload.question,
                mode=payload.mode,
                top_k=payload.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Erreur interne sur POST /ask : %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Erreur interne lors du traitement de la requête.",
            ) from exc

    return application


app = create_app()

__all__ = ["app", "create_app"]
