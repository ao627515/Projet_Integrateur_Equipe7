"""Vérificateur contextuel par LLM avec validation Pydantic et contrôle des citations."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from src.generation.base import LLMBackend, LLMBackendError
from src.generation.prompts import SYSTEM_PROMPT, build_verification_user_prompt
from src.generation.schemas import (
    GenerationRequestDTO,
    GroundedVerificationDTO,
    LLMCompletionDTO,
)

logger = logging.getLogger(__name__)


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Réponse LLM non convertible en objet JSON valide.")


def _normalize_article_numbers(raw_cites: Any) -> tuple[int, ...]:
    if not isinstance(raw_cites, (list, tuple)):
        return ()
    out: list[int] = []
    seen: set[int] = set()
    for item in raw_cites:
        num: int | None = None
        if isinstance(item, int) and not isinstance(item, bool):
            num = item
        elif isinstance(item, str):
            match = re.search(r"\d+", item)
            if match:
                num = int(match.group(0))
        if num is not None and num >= 1 and num not in seen:
            seen.add(num)
            out.append(num)
    return tuple(out)


class LLMRefusalVerifier:
    """Vérifie si les extraits fournis permettent de répondre et contrôle les citations."""

    def __init__(
        self,
        backend: LLMBackend,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.backend = backend
        self.system_prompt = system_prompt

    def verify(
        self,
        request: GenerationRequestDTO,
    ) -> tuple[GroundedVerificationDTO, LLMCompletionDTO]:
        """Soumet la requête et les extraits au LLM puis valide le verdict structuré."""
        user_prompt = build_verification_user_prompt(request)
        completion = self.backend.complete(
            self.system_prompt,
            user_prompt,
            response_format={"type": "json_object"},
        )
        try:
            payload = _extract_json_payload(completion.content)
            cites = _normalize_article_numbers(payload.get("articles_cites", ()))
            allowed_numeros = {art.numero for art in request.articles}
            citations_valides = set(cites).issubset(allowed_numeros)
            if not citations_valides:
                logger.warning(
                    "Citations hors extraits pour %s (modèle=%s) : cités=%s, autorisés=%s",
                    request.query.id,
                    completion.model_used,
                    cites,
                    sorted(allowed_numeros),
                )
            verification = GroundedVerificationDTO(
                action=payload["action"],
                reponse=str(payload.get("reponse", "")).strip(),
                articles_cites=cites,
                renvoi_externe_detecte=bool(payload.get("renvoi_externe_detecte", False)),
                raison=str(payload.get("raison", "")).strip(),
                citations_valides=citations_valides,
            )
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            logger.warning(
                "Sortie JSON LLM invalide pour %s (modèle=%s) : %s",
                request.query.id,
                completion.model_used,
                exc,
            )
            raise LLMBackendError(
                f"Sortie JSON LLM invalide : {exc}",
                attempts=completion.attempts,
            ) from exc

        return verification, completion


__all__ = ["LLMRefusalVerifier"]
