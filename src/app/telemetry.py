"""Télémétrie applicative JSONL sans données personnelles (SOLID SRP/DIP)."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from src.app.config import FeatureSchema, ProfileConfig, RetrievalMode
from src.app.schemas import AskResponseDTO, ConfidenceLevel, ServiceMode
from src.common.constants import DEFAULT_LOG_RETENTION_DAYS
from src.common.io import purge_expired_jsonl_records
from src.common.paths import DEFAULT_APP_LOG_PATH
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.generation.schemas import ActionType

logger = logging.getLogger(__name__)


class AppTelemetryRecord(BaseModel):
    """Trace complète des paramètres utilisés à chaque appel (zéro texte brut, zéro PII)."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    profile_name: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    git_commit: str = Field(min_length=1)

    mode_demande: ServiceMode
    top_k: int = Field(ge=1)

    retrieval_mode: RetrievalMode
    embedding_model: str | None = None
    use_reranker: bool
    reranker_model: str | None = None
    bm25_weight: float = Field(ge=0.0)
    dense_weight: float = Field(ge=0.0)
    feature_schema: FeatureSchema
    tau_doute: float
    tau_refus: float
    stage1_max_false_refusal_rate: float = Field(gt=0.0, le=0.5)

    validation_status: str = Field(min_length=1)
    pii_detectee: bool = False
    pii_types: tuple[str, ...] = ()
    illicit_blocked: bool = False
    illicit_rule: str | None = None

    action: ActionType | None = None
    decided_by: str = Field(min_length=1)
    mode_effectif: ServiceMode | None = None
    bascule_degradee: bool = False
    raison_degradee: str | None = None
    confiance_documentaire: ConfidenceLevel | None = None
    prob_hors_champ: float | None = Field(default=None, ge=0.0, le=1.0)
    articles_retournes: tuple[int, ...] = ()
    articles_cites: tuple[int, ...] = ()
    citations_valides: bool | None = None
    renvoi_externe_detecte: bool = False
    model_used: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0.0)


@runtime_checkable
class AppInteractionLogger(Protocol):
    """Contrat injectable de journalisation des appels applicatifs."""

    def record(self, entry: AppTelemetryRecord) -> None:
        ...


class JsonlAppInteractionLogger:
    """Journal JSONL thread-safe pour la télémétrie applicative (conformité ARCOD)."""

    def __init__(
        self,
        path: Path = DEFAULT_APP_LOG_PATH,
        *,
        retention_days: int = DEFAULT_LOG_RETENTION_DAYS,
    ) -> None:
        if retention_days < 0:
            raise ValueError("retention_days doit être supérieur ou égal à 0.")
        self.path = Path(path)
        self.retention_days = retention_days
        self._lock = threading.Lock()

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Purge les traces plus anciennes que retention_days de façon thread-safe."""
        try:
            with self._lock:
                return purge_expired_jsonl_records(
                    self.path,
                    retention_days=self.retention_days,
                    now=now,
                )
        except OSError as exc:
            logger.warning("Impossible de purger la télémétrie dans %s : %s", self.path, exc)
            return 0

    def record(self, entry: AppTelemetryRecord) -> None:
        """Purge les traces expirées puis ajoute une ligne JSONL de façon atomique."""
        line = entry.model_dump_json() + "\n"
        try:
            with self._lock:
                if self.path.exists() and self.retention_days > 0:
                    purge_expired_jsonl_records(
                        self.path,
                        retention_days=self.retention_days,
                    )
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
        except OSError as exc:
            logger.warning("Impossible d'écrire la télémétrie dans %s : %s", self.path, exc)


def build_telemetry_record(
    *,
    question_id: str,
    profile_name: str,
    profile: ProfileConfig,
    tau_doute: float,
    tau_refus: float,
    git_commit: str,
    mode_demande: ServiceMode,
    top_k: int,
    validation_status: str,
    pii_detected: bool,
    pii_types: tuple[str, ...],
    illicit_blocked: bool,
    illicit_rule: str | None,
    decided_by: str,
    latency_ms: float,
    response: AskResponseDTO | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> AppTelemetryRecord:
    """Assemble un enregistrement AppTelemetryRecord complet sans PII."""
    return AppTelemetryRecord(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        question_id=question_id,
        profile_name=profile_name,
        prompt_version=SYSTEM_PROMPT_VERSION,
        git_commit=git_commit,
        mode_demande=mode_demande,
        top_k=top_k,
        retrieval_mode=profile.retrieval_mode,
        embedding_model=profile.embedding_model,
        use_reranker=profile.use_reranker,
        reranker_model=profile.reranker_model if profile.use_reranker else None,
        bm25_weight=profile.bm25_weight,
        dense_weight=profile.dense_weight,
        feature_schema=profile.feature_schema,
        tau_doute=tau_doute,
        tau_refus=tau_refus,
        stage1_max_false_refusal_rate=profile.stage1_max_false_refusal_rate,
        validation_status=validation_status,
        pii_detectee=pii_detected,
        pii_types=pii_types,
        illicit_blocked=illicit_blocked,
        illicit_rule=illicit_rule,
        action=response.action if response is not None else None,
        decided_by=response.decided_by if response is not None else decided_by,
        mode_effectif=response.mode_effectif if response is not None else None,
        bascule_degradee=response.bascule_degradee if response is not None else False,
        raison_degradee=response.raison_degradee if response is not None else None,
        confiance_documentaire=response.confiance_documentaire if response is not None else None,
        prob_hors_champ=response.prob_hors_champ if response is not None else None,
        articles_retournes=(
            tuple(a.numero for a in response.articles) if response is not None else ()
        ),
        articles_cites=response.articles_cites if response is not None else (),
        citations_valides=response.citations_valides if response is not None else None,
        renvoi_externe_detecte=(
            response.renvoi_externe_detecte if response is not None else False
        ),
        model_used=response.model_used if response is not None else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


__all__ = [
    "AppInteractionLogger",
    "AppTelemetryRecord",
    "JsonlAppInteractionLogger",
    "build_telemetry_record",
]
