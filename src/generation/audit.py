"""Persistance et synthèse JSONL des décisions et erreurs LLM."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from src.common.constants import DEFAULT_LOG_RETENTION_DAYS
from src.common.io import purge_expired_jsonl_records
from src.common.paths import DEFAULT_LLM_AUDIT_PATH, DEFAULT_LLM_LOG_PATH
from src.generation.schemas import LLMAuditRecordDTO

logger = logging.getLogger(__name__)


def configure_llm_file_logging(
    log_path: Path = DEFAULT_LLM_LOG_PATH,
    *,
    level: int = logging.INFO,
) -> logging.Logger:
    """Attache un fichier de logs rotatif UTF-8 au logger src.generation."""
    pkg_logger = logging.getLogger("src.generation")
    pkg_logger.setLevel(min(pkg_logger.level or level, level))
    resolved = log_path.resolve()
    for handler in pkg_logger.handlers:
        base = getattr(handler, "baseFilename", None)
        if base and Path(base).resolve() == resolved:
            return pkg_logger

    resolved.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        resolved,
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    pkg_logger.addHandler(file_handler)
    return pkg_logger


class JsonlLLMAuditLogger:
    """Enregistre chaque décision et tentative LLM au format JSONL."""

    def __init__(
        self,
        path: Path = DEFAULT_LLM_AUDIT_PATH,
        *,
        retention_days: int = DEFAULT_LOG_RETENTION_DAYS,
    ) -> None:
        if retention_days < 0:
            raise ValueError("retention_days doit être supérieur ou égal à 0.")
        self.path = Path(path)
        self.retention_days = retention_days
        self._lock = threading.Lock()

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Purge les enregistrements LLM plus anciens que retention_days."""
        try:
            with self._lock:
                return purge_expired_jsonl_records(
                    self.path,
                    retention_days=self.retention_days,
                    now=now,
                )
        except OSError as exc:
            logger.warning("Impossible de purger le journal LLM dans %s : %s", self.path, exc)
            return 0

    def record(self, entry: LLMAuditRecordDTO) -> None:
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
            logger.warning("Impossible d'écrire le journal LLM dans %s : %s", self.path, exc)

    def read_records(self) -> list[LLMAuditRecordDTO]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [LLMAuditRecordDTO.model_validate_json(line) for line in lines if line.strip()]

    def summarize(self) -> dict[str, Any]:
        """Agrège les compteurs d'appels, erreurs modèles et citations invalides."""
        records = self.read_records()
        by_decided_by: Counter[str] = Counter()
        by_model_used: Counter[str] = Counter()
        failed_attempts_by_model: Counter[str] = Counter()
        invalid_citations_count = 0
        latencies: list[float] = []

        for rec in records:
            by_decided_by[rec.decided_by] += 1
            if rec.model_used:
                by_model_used[rec.model_used] += 1
            if rec.citations_valides is False:
                invalid_citations_count += 1
            latencies.append(rec.total_latency_ms)
            for att in rec.attempts:
                if not att.success:
                    failed_attempts_by_model[att.model] += 1

        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        return {
            "total_calls": len(records),
            "by_decided_by": dict(by_decided_by),
            "by_model_used": dict(by_model_used),
            "failed_attempts_by_model": dict(failed_attempts_by_model),
            "invalid_citations_count": invalid_citations_count,
            "avg_latency_ms": avg_latency,
        }


__all__ = ["JsonlLLMAuditLogger", "configure_llm_file_logging"]
