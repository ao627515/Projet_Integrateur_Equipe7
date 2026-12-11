"""Tests unitaires pour la purge par TTL des journaux et la pertinence UI."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.app.design_system import (
    format_search_spinner_message,
    partition_articles_by_relevance,
)
from src.app.schemas import ArticleSnippetDTO
from src.app.telemetry import AppTelemetryRecord, JsonlAppInteractionLogger
from src.common.constants import DEFAULT_LOG_RETENTION_DAYS
from src.common.io import purge_expired_jsonl_records
from src.generation.audit import JsonlLLMAuditLogger
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.generation.schemas import LLMAuditRecordDTO


def _make_telemetry_record(timestamp_utc: str, question_id: str) -> AppTelemetryRecord:
    return AppTelemetryRecord(
        timestamp_utc=timestamp_utc,
        question_id=question_id,
        profile_name="standard",
        prompt_version=SYSTEM_PROMPT_VERSION,
        git_commit="abc1234",
        mode_demande="articles_seulement",
        top_k=5,
        retrieval_mode="hybrid_dense",
        embedding_model="intfloat/multilingual-e5-large",
        use_reranker=False,
        reranker_model=None,
        bm25_weight=0.1,
        dense_weight=0.9,
        feature_schema="3_signals_hybrid_only",
        tau_doute=0.779,
        tau_refus=0.800,
        stage1_max_false_refusal_rate=0.04,
        validation_status="ok",
        decided_by="articles_seulement",
        latency_ms=120.0,
    )


def _make_audit_record(timestamp_utc: str, question_id: str) -> LLMAuditRecordDTO:
    return LLMAuditRecordDTO(
        timestamp_utc=timestamp_utc,
        question_id=question_id,
        prompt_version=SYSTEM_PROMPT_VERSION,
        stage1_action="repondre",
        final_action="repondre",
        decided_by="stage2_llm",
        model_used="test-model",
        articles_retournes=(49, 50),
        articles_cites=(49,),
        citations_valides=True,
        total_latency_ms=250.0,
    )


def _make_snippet(numero: int, score: float) -> ArticleSnippetDTO:
    return ArticleSnippetDTO(
        numero=numero,
        titre="Titre test",
        chapitre="Chapitre test",
        section="",
        texte=f"Contenu officiel de l'article {numero}.",
        score=score,
        pages_pdf=("10",),
    )


class TestLogRetentionAndUiRelevance(unittest.TestCase):
    def test_purge_expired_jsonl_records_removes_only_expired(self) -> None:
        now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=DEFAULT_LOG_RETENTION_DAYS + 1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        fresh_ts = (now - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps({"timestamp_utc": old_ts, "id": "old"}),
                        json.dumps({"timestamp_utc": fresh_ts, "id": "fresh"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            removed = purge_expired_jsonl_records(
                path, retention_days=DEFAULT_LOG_RETENTION_DAYS, now=now
            )
            self.assertEqual(removed, 1)
            lines = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual([item["id"] for item in lines], ["fresh"])

    def test_negative_retention_days_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            with self.assertRaises(ValueError):
                purge_expired_jsonl_records(path, retention_days=-1)
            with self.assertRaises(ValueError):
                JsonlAppInteractionLogger(path=path, retention_days=-1)
            with self.assertRaises(ValueError):
                JsonlLLMAuditLogger(path=path, retention_days=-1)

    def test_telemetry_logger_purges_expired_records_on_write(self) -> None:
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(days=DEFAULT_LOG_RETENTION_DAYS + 15)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        fresh_ts = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "app.jsonl"
            telemetry_logger = JsonlAppInteractionLogger(
                path=log_path, retention_days=DEFAULT_LOG_RETENTION_DAYS
            )
            old_rec = _make_telemetry_record(old_ts, "q_old")
            fresh_rec = _make_telemetry_record(fresh_ts, "q_fresh")
            log_path.write_text(old_rec.model_dump_json() + "\n", encoding="utf-8")
            telemetry_logger.record(fresh_rec)
            lines = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual([item["question_id"] for item in lines], ["q_fresh"])

    def test_audit_logger_purges_expired_records_on_write(self) -> None:
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(days=DEFAULT_LOG_RETENTION_DAYS + 10)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        fresh_ts = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "llm_audit.jsonl"
            audit_logger = JsonlLLMAuditLogger(
                path=audit_path, retention_days=DEFAULT_LOG_RETENTION_DAYS
            )
            old_rec = _make_audit_record(old_ts, "q_old")
            fresh_rec = _make_audit_record(fresh_ts, "q_fresh")
            audit_path.write_text(old_rec.model_dump_json() + "\n", encoding="utf-8")
            audit_logger.record(fresh_rec)
            records = audit_logger.read_records()
            self.assertEqual([r.question_id for r in records], ["q_fresh"])

    def test_partition_articles_by_relevance_filters_low_scores_and_keeps_cited(self) -> None:
        articles = [
            _make_snippet(49, 0.85),
            _make_snippet(50, 0.55),
            _make_snippet(51, 0.12),
            _make_snippet(59, 0.20),
            _make_snippet(352, 0.30),
        ]
        relevant, low_relevance = partition_articles_by_relevance(
            articles, cited_numbers=(49, 50, 51)
        )
        self.assertEqual([a.numero for a in relevant], [49, 50, 51])
        self.assertEqual([a.numero for a in low_relevance], [59, 352])

    def test_partition_articles_keeps_uncited_high_score_article(self) -> None:
        articles = [
            _make_snippet(49, 0.80),
            _make_snippet(48, 0.60),
            _make_snippet(59, 0.15),
        ]
        relevant, low_relevance = partition_articles_by_relevance(
            articles, cited_numbers=(49,)
        )
        self.assertEqual([a.numero for a in relevant], [49, 48])
        self.assertEqual([a.numero for a in low_relevance], [59])

    def test_format_search_spinner_message_uses_metadata_and_mode(self) -> None:
        msg_with_pct = format_search_spinner_message(
            441, "complet", {"part_latence_sup_10s_pct": 12.3}
        )
        self.assertIn("441 articles", msg_with_pct)
        self.assertIn("10 s", msg_with_pct)
        self.assertIn("12.3 %", msg_with_pct)

        msg_without_pct = format_search_spinner_message(441, "complet", {})
        self.assertIn("10 s", msg_without_pct)
        self.assertNotIn("%", msg_without_pct)

        msg_local = format_search_spinner_message(441, "articles_seulement", {})
        self.assertIn("Recherche locale", msg_local)


if __name__ == "__main__":
    unittest.main()
