"""Client HTTP typé pour connecter l'interface à l'API FastAPI avec gestion d'erreurs."""

from __future__ import annotations

import os
from typing import Any

import httpx

from src.app.schemas import AskResponseDTO, HealthResponseDTO, ServiceMode
from src.common.constants import DEFAULT_TOP_K

DEFAULT_LOCAL_API_URL: str = "http://127.0.0.1:8000"


class BackendClientError(RuntimeError):
    """Erreur applicative lisible remontée à l'interface utilisateur."""


def _extract_http_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and first.get("msg"):
                return str(first["msg"])
    except Exception:
        pass
    return f"Réponse HTTP {response.status_code} inattendue."


class ApiAssistantClient:
    """Client HTTP synchrone vers GET /health et POST /ask."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(
            connect=connect_timeout_s,
            read=read_timeout_s,
            write=connect_timeout_s,
            pool=connect_timeout_s,
        )
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = client.request(method, url, json=json_body)
                response.raise_for_status()
                return response.json()
        except httpx.ConnectError as exc:
            raise BackendClientError(
                f"API injoignable sur {self.base_url}. "
                "Démarrez le serveur (`uvicorn src.app.api:app`) ou passez en mode local."
            ) from exc
        except httpx.TimeoutException as exc:
            raise BackendClientError(
                f"Délai d'attente dépassé lors de l'appel à l'API ({self.base_url}). "
                "Réessayez ou utilisez le mode Hors connexion."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = _extract_http_detail(exc.response)
            raise BackendClientError(
                f"Erreur API ({exc.response.status_code}) : {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendClientError(
                f"Erreur de communication avec l'API ({self.base_url}) : {exc}"
            ) from exc
        except ValueError as exc:
            raise BackendClientError(
                "Réponse JSON invalide reçue depuis l'API."
            ) from exc

    def health(self) -> HealthResponseDTO:
        """Interroge GET /health et valide HealthResponseDTO."""
        data = self._request("GET", "/health")
        try:
            return HealthResponseDTO.model_validate(data)
        except Exception as exc:
            raise BackendClientError(
                f"Structure /health incompatible : {exc}"
            ) from exc

    def ask(
        self,
        question: str,
        *,
        mode: ServiceMode = "complet",
        top_k: int = DEFAULT_TOP_K,
    ) -> AskResponseDTO:
        """Soumet une question à POST /ask et valide la réponse AskResponseDTO."""
        payload = {"question": question, "mode": mode, "top_k": top_k}
        data = self._request("POST", "/ask", json_body=payload)
        try:
            return AskResponseDTO.model_validate(data)
        except Exception as exc:
            raise BackendClientError(
                f"Structure de réponse API incompatible : {exc}"
            ) from exc


def resolve_api_base_url(
    *,
    probe_timeout_s: float = 1.0,
) -> str | None:
    """Retourne l'URL de l'API (API_BASE_URL ou sonde locale), sinon None."""
    configured = os.environ.get("API_BASE_URL", "").strip()
    if configured:
        return configured.rstrip("/")

    try:
        with httpx.Client(timeout=probe_timeout_s) as client:
            resp = client.get(f"{DEFAULT_LOCAL_API_URL}/health")
            if resp.status_code < 500:
                return DEFAULT_LOCAL_API_URL
    except httpx.HTTPError:
        return None
    return None


__all__ = [
    "ApiAssistantClient",
    "BackendClientError",
    "DEFAULT_LOCAL_API_URL",
    "resolve_api_base_url",
]
