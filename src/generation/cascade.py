"""Cascade à deux étages : filtre amont retrieval puis vérificateur LLM avec mode dégradé."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from src.generation.base import LLMAuditLogger, LLMBackendError
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.generation.schemas import (
    CascadeDecisionDTO,
    GenerationRequestDTO,
    LLMAuditRecordDTO,
)
from src.generation.verifier import LLMRefusalVerifier

logger = logging.getLogger(__name__)


class CascadeAssistant:
    """Enchaîne la décision du 1er filtre (retrieval) et du 2e filtre (LLM)."""

    def __init__(
        self,
        verifier: LLMRefusalVerifier | None = None,
        *,
        audit_logger: LLMAuditLogger | None = None,
        prompt_version: str = SYSTEM_PROMPT_VERSION,
    ) -> None:
        self.verifier = verifier
        self.audit_logger = audit_logger
        self.prompt_version = prompt_version

    def _record_audit(self, request: GenerationRequestDTO, decision: CascadeDecisionDTO) -> None:
        if self.audit_logger is None:
            return
        verif = decision.verification
        entry = LLMAuditRecordDTO(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            question_id=decision.question_id,
            prompt_version=self.prompt_version,
            stage1_action=request.stage1_action,
            final_action=decision.final_action,
            decided_by=decision.decided_by,
            model_used=decision.model_used,
            articles_retournes=decision.articles_retournes,
            articles_cites=verif.articles_cites if verif is not None else (),
            citations_valides=verif.citations_valides if verif is not None else None,
            renvoi_externe_detecte=verif.renvoi_externe_detecte if verif is not None else None,
            prompt_tokens=decision.prompt_tokens,
            completion_tokens=decision.completion_tokens,
            total_latency_ms=decision.total_latency_ms,
            attempts=decision.attempts,
            error_message=decision.error_message,
        )
        try:
            self.audit_logger.record(entry)
        except Exception as exc:
            logger.warning("Échec écriture journal d'audit LLM : %s", exc)

    def decide(self, request: GenerationRequestDTO) -> CascadeDecisionDTO:
        """Applique la cascade complète avec repli propre en mode dégradé si le LLM échoue."""
        t0 = time.perf_counter()
        art_nums = tuple(art.numero for art in request.articles)

        if request.stage1_action == "refuser_hors_champ":
            decision = CascadeDecisionDTO(
                question_id=request.query.id,
                final_action="refuser_hors_champ",
                decided_by="stage1_retrieval",
                articles_retournes=art_nums,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self._record_audit(request, decision)
            return decision

        if self.verifier is None:
            logger.warning(
                "Mode dégradé sans vérificateur LLM pour %s (action conservée=%s).",
                request.query.id,
                request.stage1_action,
            )
            decision = CascadeDecisionDTO(
                question_id=request.query.id,
                final_action=request.stage1_action,
                decided_by="fallback_degraded",
                articles_retournes=art_nums,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_message="Aucun vérificateur LLM configuré.",
            )
            self._record_audit(request, decision)
            return decision

        try:
            verif, completion = self.verifier.verify(request)
            final_action = verif.action
            if verif.action == "repondre" and not verif.citations_valides:
                logger.warning(
                    "Réponse bloquée pour %s (citation hors extraits %s) : rétrogradation en demander_clarification.",
                    request.query.id,
                    verif.articles_cites,
                )
                final_action = "demander_clarification"
            decision = CascadeDecisionDTO(
                question_id=request.query.id,
                final_action=final_action,
                decided_by="stage2_llm",
                articles_retournes=art_nums,
                verification=verif,
                model_used=completion.model_used,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                attempts=completion.attempts,
            )
        except LLMBackendError as exc:
            logger.warning(
                "Mode dégradé pour %s après échec LLM : %s",
                request.query.id,
                exc,
            )
            decision = CascadeDecisionDTO(
                question_id=request.query.id,
                final_action=request.stage1_action,
                decided_by="fallback_degraded",
                articles_retournes=art_nums,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                attempts=exc.attempts,
                error_message=str(exc),
            )

        self._record_audit(request, decision)
        return decision


__all__ = ["CascadeAssistant"]
