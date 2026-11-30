"""Interface commune pour les clients LLM."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.generation.schemas import LLMAttemptDTO, LLMAuditRecordDTO, LLMCompletionDTO


class LLMBackendError(RuntimeError):
    """Erreur levée lorsqu'aucun modèle LLM configuré n'a pu produire de réponse valide."""

    def __init__(
        self,
        message: str,
        *,
        attempts: tuple[LLMAttemptDTO, ...] = (),
    ) -> None:
        super().__init__(message)
        self.attempts = attempts


@runtime_checkable
class LLMAuditLogger(Protocol):
    """Interface de persistance des traces d'appels et décisions LLM."""

    def record(self, entry: LLMAuditRecordDTO) -> None:
        ...


@runtime_checkable
class LLMBackend(Protocol):
    """Interface commune à tout client LLM (LiteLLM, fournisseur local ou factice de test)."""

    @property
    def model_name(self) -> str:
        """Identifiant du modèle principal configuré."""
        ...

    @property
    def models(self) -> tuple[str, ...]:
        """Liste ordonnée des modèles gérés par ce backend."""
        ...

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionDTO:
        """Exécute une complétion et retourne un LLMCompletionDTO."""
        ...


__all__ = ["LLMAuditLogger", "LLMBackend", "LLMBackendError"]
