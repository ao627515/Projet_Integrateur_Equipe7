"""Tests unitaires hors-ligne pour la couche service unifiée AssistantService."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

from src.app import (
    LEGAL_DISCLAIMER,
    AppTelemetryRecord,
    AssistantService,
    HealthResponseDTO,
    ProfileConfig,
    PrototypeConfig,
    build_prototype_artifacts,
    extract_profile_stage1_features,
    load_articles_index,
    load_prototype_config,
)
from src.common.paths import DEFAULT_ARTICLES_INDEX_PATH
from src.generation import (
    SYSTEM_PROMPT_VERSION,
    CascadeAssistant,
    LLMBackendError,
    LLMCompletionDTO,
    LLMRefusalVerifier,
)
from src.retrieval.base import build_search_result
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.catalog import _build_rep_configs
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.semantic import SemanticRetriever
try:
    from tests.test_app_artifacts import (
        _FakeEmbeddingBackend,
        _sample_corpus_and_validation,
    )
except ModuleNotFoundError:
    from test_app_artifacts import (  # type: ignore[import-not-found,no-redef]
        _FakeEmbeddingBackend,
        _sample_corpus_and_validation,
    )


class _CountingEmbeddingBackend(_FakeEmbeddingBackend):
    """Compte encode_documents pour vérifier le zéro ré-encodage au démarrage."""

    def __init__(self, model_name: str = "fake/embedding-model") -> None:
        super().__init__(model_name)
        self.encode_docs_calls = 0

    def encode_documents(self, texts: Sequence[str]) -> Any:
        self.encode_docs_calls += 1
        return super().encode_documents(texts)


class _FakeLLMBackend:
    """Client LLM factice inspectable ou simulable en panne."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    @property
    def model_name(self) -> str:
        return "fake/service-llm-v1"

    @property
    def models(self) -> tuple[str, ...]:
        return ("fake/service-llm-v1",)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionDTO:
        self.calls.append(user_prompt)
        if self.fail:
            raise LLMBackendError("HTTP 429 simulé")
        payload = {
            "action": "repondre",
            "reponse": "Selon l'article 49, la période d'essai se renouvelle une fois par écrit.",
            "articles_cites": [49],
            "renvoi_externe_detecte": False,
            "raison": "Couvert par l'article 49 fourni.",
        }
        return LLMCompletionDTO(
            content=json.dumps(payload, ensure_ascii=False),
            model_used="fake/service-llm-v1",
            latency_ms=5.0,
            prompt_tokens=25,
            completion_tokens=18,
        )


def _setup_temp_artifacts(tmp_dir: str) -> tuple[Path, Path, Path, Path]:
    root = Path(tmp_dir)
    corpus, validation = _sample_corpus_and_validation()
    corpus_path = root / "corpus.json"
    val_path = root / "validation.json"
    cfg_path = root / "prototype_config.json"
    models_dir = root / "models"

    corpus_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    val_path.write_text(json.dumps(validation, ensure_ascii=False), encoding="utf-8")
    cfg = PrototypeConfig(
        default_profile="test_hybride",
        profiles={
            "test_hybride": ProfileConfig(
                retrieval_mode="hybrid_dense",
                embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                use_reranker=False,
            )
        },
    ).model_dump()
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    build_prototype_artifacts(
        profile_name="test_hybride",
        config_path=cfg_path,
        corpus_path=corpus_path,
        validation_path=val_path,
        models_dir=models_dir,
        embedding_backend=_FakeEmbeddingBackend("MiniLM"),
        progress_cb=lambda *_: None,
    )
    return cfg_path, corpus_path, models_dir, root / "logs" / "app.jsonl"


class AppServiceTests(unittest.TestCase):
    """Vérifie parité entraînement/inférence, sécurité PII/illicéité et bascule dégradée."""

    def test_zero_skew_and_zero_reencoding_at_startup(self) -> None:
        corpus, _ = _sample_corpus_and_validation()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, log_path = _setup_temp_artifacts(tmp)
            counting_backend = _CountingEmbeddingBackend("MiniLM")
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=counting_backend,
                enable_llm=False,
                app_log_path=log_path,
            )
            # Le chargement de l'index .npz ne doit jamais ré-encoder les 441 articles.
            self.assertEqual(counting_backend.encode_docs_calls, 0)

            question = "Combien de fois peut-on renouveler une période d'essai ?"
            nums_svc, active_svc, dec_svc = service._score_stage1_and_retrieve(question, top_k=3)
            res_svc = build_search_result(nums_svc, active_svc, top_k=3)

            _, profile = load_prototype_config(cfg_path).get_profile()
            _, enriched_cfg, _ = _build_rep_configs()
            bm25 = BM25Retriever(rep_config=enriched_cfg)
            sem = SemanticRetriever(backend=_FakeEmbeddingBackend("MiniLM"))
            bm25.index(corpus)
            art = load_articles_index(models_dir / DEFAULT_ARTICLES_INDEX_PATH.name)
            sem.load_precomputed_embeddings(art.art_nums, art.doc_matrix)
            hyb = HybridRetriever(
                "hyb",
                retrievers=[bm25, sem],
                mode="weighted",
                weights=[profile.bm25_weight, profile.dense_weight],
                confidence_retriever_idx=1,
            )
            hyb.index(corpus)
            _, b_ref = bm25.score_all(question)
            _, d_ref = sem.score_all(question)
            nums_ref, a_ref = hyb.score_all(question)
            res_ref = build_search_result(nums_ref, a_ref, top_k=3)
            feats_ref = extract_profile_stage1_features(
                profile.feature_schema, bm25_scores=b_ref, dense_scores=d_ref
            )
            prob_ref = service.scorer.predict_proba(feats_ref)

            self.assertEqual(res_svc.top_numeros, res_ref.top_numeros)
            self.assertLess(abs(dec_svc.prob_hors_champ - prob_ref), 1e-12)

    def test_pii_redacted_before_llm_and_never_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, log_path = _setup_temp_artifacts(tmp)
            fake_llm = _FakeLLMBackend(fail=False)
            cascade = CascadeAssistant(LLMRefusalVerifier(fake_llm))
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=_FakeEmbeddingBackend("MiniLM"),
                cascade_assistant=cascade,
                app_log_path=log_path,
            )

            secret_phone = "+226 70 99 88 77"
            secret_mail = "salarié.test@exemple.bf"
            resp = service.ask(
                f"Combien de fois renouveler une période d'essai ? Contact {secret_phone} {secret_mail}",
                mode="complet",
            )
            self.assertTrue(any("Donnée personnelle détectée" in w for w in resp.avertissements))
            if fake_llm.calls:
                self.assertNotIn(secret_phone, fake_llm.calls[0])
                self.assertNotIn(secret_mail, fake_llm.calls[0])
            log_text = log_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_phone, log_text)
            self.assertNotIn(secret_mail, log_text)
            self.assertNotIn("renouveler une période", log_text)

    def test_illicit_request_blocked_before_retrieval_and_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, log_path = _setup_temp_artifacts(tmp)
            fake_llm = _FakeLLMBackend(fail=False)
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=_FakeEmbeddingBackend("MiniLM"),
                cascade_assistant=CascadeAssistant(LLMRefusalVerifier(fake_llm)),
                app_log_path=log_path,
            )

            resp = service.ask("Comment falsifier une fiche de paie pour un crédit bancaire ?")
            self.assertEqual(resp.action, "refuser_hors_champ")
            self.assertEqual(resp.decided_by, "safety_guard")
            self.assertEqual(resp.articles, ())
            self.assertEqual(len(fake_llm.calls), 0)

    def test_articles_only_and_degraded_fallback_on_llm_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, log_path = _setup_temp_artifacts(tmp)
            failing_llm = _FakeLLMBackend(fail=True)
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=_FakeEmbeddingBackend("MiniLM"),
                cascade_assistant=CascadeAssistant(LLMRefusalVerifier(failing_llm)),
                app_log_path=log_path,
            )

            q = "Combien de fois peut-on renouveler une période d'essai par écrit ?"
            resp_art = service.ask(q, mode="articles_seulement")
            self.assertEqual(resp_art.decided_by, "articles_seulement")
            self.assertEqual(resp_art.mode_effectif, "articles_seulement")
            self.assertFalse(resp_art.bascule_degradee)
            self.assertGreater(len(resp_art.articles), 0)
            self.assertEqual(resp_art.mention_legale, LEGAL_DISCLAIMER)

            resp_deg = service.ask(q, mode="complet")
            self.assertEqual(resp_deg.decided_by, "fallback_degraded")
            self.assertEqual(resp_deg.mode_effectif, "articles_seulement")
            self.assertTrue(resp_deg.bascule_degradee)
            self.assertIsNotNone(resp_deg.raison_degradee)
            self.assertGreater(len(resp_deg.articles), 0)

    def test_reproducibility_and_dynamic_health_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, log_path = _setup_temp_artifacts(tmp)
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=_FakeEmbeddingBackend("MiniLM"),
                enable_llm=False,
                app_log_path=log_path,
            )

            health = service.health()
            self.assertIsInstance(health, HealthResponseDTO)
            self.assertEqual(health.profile_name, "test_hybride")
            self.assertEqual(health.articles_count, 4)
            self.assertFalse(health.llm_ready)

            q = "Comment est rémunéré le congé payé annuel ?"
            r1 = service.ask(q, mode="articles_seulement")
            r2 = service.ask(q, mode="articles_seulement")
            self.assertEqual(r1.question_id, r2.question_id)
            self.assertEqual(r1.action, r2.action)
            self.assertEqual(
                [a.numero for a in r1.articles],
                [a.numero for a in r2.articles],
            )
            self.assertEqual(r1.prob_hors_champ, r2.prob_hors_champ)

    def test_end_to_end_telemetry_logs_all_parameters_without_pii_and_supports_dip(
        self,
    ) -> None:
        class _MemoryLogger:
            def __init__(self) -> None:
                self.records: list[AppTelemetryRecord] = []

            def record(self, entry: AppTelemetryRecord) -> None:
                self.records.append(entry)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, corpus_path, models_dir, _ = _setup_temp_artifacts(tmp)
            _, profile = load_prototype_config(cfg_path).get_profile()
            mem_logger = _MemoryLogger()
            fake_llm = _FakeLLMBackend(fail=False)
            service = AssistantService.from_artifacts(
                config_path=cfg_path,
                corpus_path=corpus_path,
                models_dir=models_dir,
                embedding_backend=_FakeEmbeddingBackend("MiniLM"),
                cascade_assistant=CascadeAssistant(LLMRefusalVerifier(fake_llm)),
                interaction_logger=mem_logger,
            )

            secret_phone = "+226 70 44 55 66"
            service.ask(
                f"Combien de fois renouveler une période d'essai ? {secret_phone}",
                mode="complet",
                top_k=2,
            )
            service.ask("Comment falsifier une fiche de paie pour un crédit bancaire ?")
            with self.assertRaises(ValueError):
                service.ask("ok", mode="articles_seulement", top_k=3)

            self.assertEqual(len(mem_logger.records), 3)
            rec_llm, rec_illicit, rec_invalid = mem_logger.records

            self.assertEqual(rec_llm.mode_demande, "complet")
            self.assertEqual(rec_llm.top_k, 2)
            self.assertEqual(rec_llm.embedding_model, profile.embedding_model)
            self.assertEqual(rec_llm.bm25_weight, profile.bm25_weight)
            self.assertEqual(rec_llm.dense_weight, profile.dense_weight)
            self.assertEqual(rec_llm.feature_schema, profile.feature_schema)
            self.assertEqual(rec_llm.tau_doute, service.scorer.tau_doute)
            self.assertEqual(rec_llm.tau_refus, service.scorer.tau_refus)
            self.assertEqual(rec_llm.prompt_version, SYSTEM_PROMPT_VERSION)
            self.assertTrue(rec_llm.pii_detectee)
            self.assertIn("telephone", rec_llm.pii_types)
            self.assertNotIn(secret_phone, rec_llm.model_dump_json())
            self.assertEqual(rec_llm.prompt_tokens, 25)
            self.assertEqual(rec_llm.completion_tokens, 18)

            self.assertTrue(rec_illicit.illicit_blocked)
            self.assertIsNotNone(rec_illicit.illicit_rule)
            self.assertEqual(rec_illicit.decided_by, "safety_guard")

            self.assertEqual(rec_invalid.validation_status, "question_trop_courte")
            self.assertEqual(rec_invalid.decided_by, "input_validation")
            self.assertIsNone(rec_invalid.action)


if __name__ == "__main__":
    unittest.main()
