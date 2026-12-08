"""API REST FastAPI découplée du moteur de calcul (délégation à AssistantService)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request

from src.app.schemas import AskRequestDTO, AskResponseDTO, HealthResponseDTO
from src.app.service import AssistantService
from src.common.constants import (
    DEFAULT_API_RATE_LIMIT_PER_MINUTE,
    DEFAULT_API_RATE_LIMIT_WINDOW_S,
)
from src.generation.prompts import SYSTEM_PROMPT_VERSION

logger = logging.getLogger(__name__)


class _InMemoryRateLimiter:
    """Limiteur simple par fenêtre glissante en mémoire pour protéger POST /ask."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = DEFAULT_API_RATE_LIMIT_WINDOW_S,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds doit être strictement positif.")
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """Retourne True si le client reste sous le plafond sur la fenêtre."""
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True


def _resolve_rate_limit(explicit: int | None) -> int:
    if explicit is not None:
        return int(explicit)
    raw = os.environ.get(
        "API_RATE_LIMIT_PER_MINUTE", str(DEFAULT_API_RATE_LIMIT_PER_MINUTE)
    ).strip()
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Valeur invalide pour API_RATE_LIMIT_PER_MINUTE (%r) : repli sur %d req/min.",
            raw,
            DEFAULT_API_RATE_LIMIT_PER_MINUTE,
        )
        return DEFAULT_API_RATE_LIMIT_PER_MINUTE


def create_app(
    service: AssistantService | None = None,
    *,
    startup_loader: Callable[[], AssistantService] | None = None,
    rate_limit_max_requests: int | None = None,
    rate_limit_window_seconds: float = DEFAULT_API_RATE_LIMIT_WINDOW_S,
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
    limiter = _InMemoryRateLimiter(
        max_requests=_resolve_rate_limit(rate_limit_max_requests),
        window_seconds=rate_limit_window_seconds,
    )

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
    def ask(payload: AskRequestDTO, request: Request) -> AskResponseDTO:
        client_key = request.client.host if request.client else "unknown"
        if not limiter.allow(client_key):
            raise HTTPException(
                status_code=429,
                detail="Trop de requêtes : veuillez patienter avant de soumettre une nouvelle question.",
            )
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
