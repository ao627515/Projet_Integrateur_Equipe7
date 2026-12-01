"""Tests unitaires hors ligne pour l'évaluation finale sur test.json."""

from __future__ import annotations

import csv
import json
import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.common.paths import (
    DEFAULT_TEST_PATH,
    DEFAULT_VALIDATION_PATH,
    assert_not_test_dataset,
)
from src.evaluation.analyse_erreurs import run_error_analysis, run_error_analysis_from_json
from src.evaluation.bootstrap import bootstrap_apparie, charger_resultats
from src.evaluation.metriques_refus import resume_refus
from src.evaluation.preflight import (
    EXPECTED_TEST_SHA256,
    compute_file_sha256,
    run_preflight_checks,
)
from src.evaluation.run_test_eval import run_single_pass_evaluation
from src.evaluation.stage2_validation import run_stage2_validation
from src.evaluation.test_loader import TestQuestionDTO, load_test_questions_dto
from src.generation import (
    CascadeAssistant,
    LLMCompletionDTO,
    LLMConfigDTO,
    LLMRefusalVerifier,
    LiteLLMBackend,
    load_llm_config,
    try_build_cascade_assistant,
)
from src.retrieval.base import QueryInput, SearchResult, build_search_result
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.fusion import WeightedMinMaxFusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.representations import RepresentationConfig
from src.retrieval.reranker import RerankRetriever
from src.retrieval.schemas import ArticleDTO, JOURNAL_COLUMNS
from src.retrieval.selected_pipeline import (
    SelectedRetrievalConfig,
    SelectedRetrievalPipeline,
    Stage1RefusalFilter,
    build_reference_retrievers,
)


def _sample_articles(n_articles: int = 20) -> list[ArticleDTO]:
    topics = [
        ("contrat", "durée maximale période essai renouvellement écrit"),
        ("salaire", "salaire minimum smig bulletin paie paiement mensuel"),
        ("conge", "congé annuel payé repos hebdomadaire jours ouvrables"),
        ("licenciement", "licenciement motif valable préavis indemnité rupture"),
        ("securite", "hygiène sécurité travail équipement protection accident"),
    ]
    articles: list[ArticleDTO] = []
    for idx in range(1, n_articles + 1):
        titre_key, words = topics[(idx - 1) % len(topics)]
        articles.append(
            ArticleDTO(
                numero=idx,
                titre=f"TITRE {((idx - 1) % 5) + 1} : {titre_key.upper()}",
                chapitre="CHAPITRE 1 : DISPOSITIONS",
                section=f"Section {idx}",
                texte=f"Article {idx} du Code du travail sur {titre_key} : {words}.",
                source_pdf="code.pdf",
                pages_pdf=[f"p. {idx}"],
            )
        )
    return articles


def _make_validation_samples() -> list[dict[str, Any]]:
    in_scope_prompts = [
        ("V01", "Quelle est la durée de la période d'essai ?", 1),
        ("V02", "Le renouvellement écrit de l'essai est-il obligatoire ?", 6),
        ("V03", "Comment est payé le salaire mensuel avec bulletin de paie ?", 2),
        ("V04", "Quel est le salaire minimum garanti au travailleur ?", 7),
        ("V05", "Combien de jours de congé annuel payé sont prévus ?", 3),
        ("V06", "Le repos hebdomadaire fait-il partie des congés ?", 8),
        ("V07", "Quel préavis faut-il respecter avant un licenciement ?", 4),
        ("V08", "Quand verse-t-on l'indemnité de rupture du contrat ?", 9),
        ("V09", "Quelles règles d'hygiène et sécurité au travail ?", 5),
        ("V10", "Que faire en cas d'accident du travail et équipement ?", 10),
        ("V11", "Peut-on prolonger un contrat à l'essai ?", 11),
        ("V12", "Que doit mentionner un bulletin de salaire ?", 12),
    ]
    hors_champ_prompts = [
        ("V13", "Comment déclarer la TVA aux impôts sur les sociétés ?"),
        ("V14", "Comment obtenir un titre foncier cadastral pour un terrain ?"),
        ("V15", "Quel vaccin est exigé pour un passeport diplomatique ?"),
        ("V16", "Comment immatriculer un véhicule importé à la douane ?"),
        ("V17", "Quelle recette préparer pour un repas de fête ?"),
        ("V18", "Comment calculer les droits de douane sur du ciment ?"),
    ]
    doute_prompts = [
        ("V19", "Puis-je contester une retenue sans préciser le motif ?"),
        ("V20", "Quelles démarches pour mon dossier administratif ?"),
    ]

    items: list[dict[str, Any]] = []
    for qid, text, art_num in in_scope_prompts:
        items.append(
            {
                "id": qid,
                "question": text,
                "origine": "aveugle",
                "statut_champ": "dans_le_champ",
                "renvoi_externe": "non",
                "strate": "dans_le_champ__sans_renvoi",
                "famille_id": f"FAM_{qid}",
                "article_principal": art_num,
                "articles_complementaires": [],
            }
        )
    for qid, text in hors_champ_prompts:
        items.append(
            {
                "id": qid,
                "question": text,
                "origine": "aveugle",
                "statut_champ": "hors_champ",
                "renvoi_externe": "na",
                "strate": "hors_champ",
                "famille_id": f"FAM_{qid}",
                "article_principal": None,
                "articles_complementaires": [],
            }
        )
    for qid, text in doute_prompts:
        items.append(
            {
                "id": qid,
                "question": text,
                "origine": "equipe",
                "statut_champ": "doute",
                "renvoi_externe": "na",
                "strate": "doute",
                "famille_id": f"FAM_{qid}",
                "article_principal": None,
                "articles_complementaires": [],
            }
        )
    return items


def _make_fake_test_items() -> list[TestQuestionDTO]:
    return [
        TestQuestionDTO(
            id="T01",
            question="Quelle est la durée maximale de la période d'essai ?",
            origine="aveugle",
            statut_champ="dans_le_champ",
            renvoi_externe="non",
            strate="dans_le_champ__sans_renvoi",
            persona="salarie",
            registre="courant",
            type_question="factuelle_simple",
            famille_id="FAM_01",
            difficulte="facile",
            article_principal=1,
            articles_complementaires=[6],
            points_cles=[{"element": "essai", "article": 1, "page_pdf": "p. 1"}],
            nombres_cles=["1"],
        ),
        TestQuestionDTO(
            id="T02",
            question="Comment contester le montant de mon bulletin de salaire ?",
            origine="equipe",
            statut_champ="dans_le_champ",
            renvoi_externe="oui",
            strate="dans_le_champ__renvoi",
            persona="patron_tpe",
            registre="soutenu",
            type_question="procedure",
            famille_id="FAM_02",
            difficulte="moyenne",
            article_principal=2,
            articles_complementaires=[],
        ),
        TestQuestionDTO(
            id="T03",
            question="Quel impôt foncier payer sur ma parcelle de terrain cadastral ?",
            origine="aveugle",
            statut_champ="hors_champ",
            renvoi_externe="na",
            strate="hors_champ",
            persona="citoyen",
            registre="populaire",
            type_question="hors_sujet",
            famille_id=None,
            difficulte="facile",
        ),
    ]


class _FakeDenseRetriever:
    """Faux moteur sémantique déterministe pour tests hors ligne sans modèles ONNX."""

    name = "FakeDense"

    def __init__(self) -> None:
        self._bm25 = BM25Retriever(
            "inner_bm25",
            rep_config=RepresentationConfig(
                include_metadata=True,
                remove_stop=True,
                use_stemming=True,
                normalize_numbers=True,
            ),
        )

    def index(self, articles: Sequence[Any]) -> None:
        self._bm25.index(articles)

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        nums, scores = self._bm25.score_all(question)
        scaled = np.tanh(scores / 3.0)
        return nums, scaled.astype(float)

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        nums, scores = self.score_all(question)
        return build_search_result(nums, scores, top_k=top_k)


class _FakeRerankerBackend:
    """Faux Cross-Encoder basé sur le recouvrement lexical."""

    @property
    def model_name(self) -> str:
        return "fake/cross-encoder"

    @property
    def active_device(self) -> str:
        return "cpu"

    def score_pairs(self, query: str, documents: Sequence[str]) -> np.ndarray:
        q_tokens = {tok.lower().strip("?,.'") for tok in query.split() if len(tok) > 2}
        out = []
        for doc in documents:
            d_tokens = {tok.lower().strip("?,.:'") for tok in doc.split()}
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            out.append(min(0.99, 0.05 + 0.9 * overlap))
        return np.asarray(out, dtype=np.float32)


class _FakeLLMBackend:
    """Backend LLM factice avec détection explicite des requêtes hors champ."""

    model_name = "fake/llm-verifier"
    models = ("fake/llm-verifier",)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionDTO:
        is_hc = "foncier" in user_prompt.lower() or "impôt" in user_prompt.lower()
        payload = {
            "action": "refuser_hors_champ" if is_hc else "repondre",
            "reponse": "Hors Code du travail." if is_hc else "Voir les articles pertinents.",
            "articles_cites": [] if is_hc else [1],
            "renvoi_externe_detecte": False,
            "raison": "Sujet fiscal/foncier." if is_hc else "Couvert par les articles.",
        }
        return LLMCompletionDTO(
            content=json.dumps(payload),
            model_used=self.model_name,
            latency_ms=10.0,
            prompt_tokens=80,
            completion_tokens=25,
        )


class FinalEvaluationTests(unittest.TestCase):
    """Vérifie le lecteur test.json, le preflight SHA-256, Stage1RefusalFilter, Cascade et l'export."""

    def test_test_loader_blocks_by_default_and_preserves_metadata_when_allowed(self) -> None:
        with self.assertRaises(PermissionError):
            load_test_questions_dto(DEFAULT_TEST_PATH)

        sample = [item.model_dump() for item in _make_fake_test_items()]
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_path = Path(tmpdir) / "fake_test.json"
            fake_path.write_text(json.dumps(sample), encoding="utf-8")

            with self.assertRaises(PermissionError):
                load_test_questions_dto(fake_path, allow_test_dataset=False)

            loaded = load_test_questions_dto(fake_path, allow_test_dataset=True)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(loaded[0].registre, "courant")
            self.assertEqual(loaded[0].persona, "salarie")
            self.assertEqual(loaded[0].type_question, "factuelle_simple")
            self.assertEqual(loaded[0].points_cles[0]["article"], 1)
            self.assertEqual(loaded[0].nombres_cles, ["1"])

            q_input = loaded[0].to_query_input()
            self.assertEqual(q_input, QueryInput(id="T01", text=loaded[0].question))

    def test_preflight_checks_real_sha256_without_disabling_guard(self) -> None:
        if not DEFAULT_TEST_PATH.exists() or not DEFAULT_VALIDATION_PATH.exists():
            self.skipTest("Jeux validation.json ou test.json absents.")

        report = run_preflight_checks(
            validation_path=DEFAULT_VALIDATION_PATH,
            test_path=DEFAULT_TEST_PATH,
            expected_test_sha256=EXPECTED_TEST_SHA256,
        )
        self.assertTrue(report.test_sha256_ok)
        self.assertTrue(report.guard_active)
        self.assertGreater(report.forbidden_fields_count, 0)
        self.assertGreater(report.validation_count, 0)
        self.assertEqual(report.duplicate_validation_ids, 0)
        self.assertEqual(report.duplicate_validation_texts, 0)
        self.assertTrue(report.all_checks_ok)
        self.assertEqual(compute_file_sha256(DEFAULT_TEST_PATH), EXPECTED_TEST_SHA256)

        with self.assertRaises(PermissionError):
            assert_not_test_dataset(DEFAULT_TEST_PATH)

    def test_selected_pipeline_and_single_pass_export_stage1_and_stage2(self) -> None:
        articles = _sample_articles(20)
        val_items = _make_validation_samples()
        test_items = _make_fake_test_items()

        rep_cfg = RepresentationConfig(
            include_metadata=True,
            remove_stop=True,
            use_stemming=True,
            normalize_numbers=True,
        )
        sel_cfg = SelectedRetrievalConfig(candidate_k=15, top_k=5)
        bm25_ret = BM25Retriever("BM25_s1", rep_config=rep_cfg)
        dense_ret = _FakeDenseRetriever()
        hyb_ret = HybridRetriever(
            "Hyb_s1",
            retrievers=[bm25_ret, dense_ret],
            fusion_strategy=WeightedMinMaxFusion(),
            weights=[0.1, 0.9],
            confidence_retriever_idx=1,
        )
        rerank_ret = RerankRetriever(
            name=sel_cfg.model_label,
            base_retriever=hyb_ret,
            backend=_FakeRerankerBackend(),
            candidate_k=15,
            include_metadata=True,
        )
        refusal_filter = Stage1RefusalFilter(max_false_refusal_rate=0.10, random_state=42)
        cascade = CascadeAssistant(verifier=LLMRefusalVerifier(_FakeLLMBackend()))

        pipeline = SelectedRetrievalPipeline(
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            hybrid_retriever=hyb_ret,
            rerank_retriever=rerank_ret,
            refusal_filter=refusal_filter,
            cascade_assistant=cascade,
            config=sel_cfg,
        )
        refs = build_reference_retrievers(sel_cfg, shared_dense=dense_ret)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "resultats_bruts_test.json"
            out_csv = Path(tmpdir) / "journal_experiences.csv"

            payload = run_single_pass_evaluation(
                articles,
                val_items,
                test_items,
                selected_pipeline=pipeline,
                reference_retrievers=refs,
                author="Aziz",
                random_state=42,
                output_path=out_json,
                journal_path=out_csv,
            )

            self.assertTrue(out_json.exists())
            self.assertTrue(out_csv.exists())
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["metadata"]["n_test_questions"], 3)
            self.assertEqual(
                saved["metadata"]["refusal_option"],
                "filtre_amont_multisignaux_cross_encoder",
            )
            self.assertTrue(saved["metadata"]["cascade_enabled"])

            sel_block = saved["models"][sel_cfg.model_label]
            self.assertEqual(len(sel_block["per_question"]), 3)
            q_hc = sel_block["per_question"][2]
            self.assertEqual(q_hc["id"], "T03")
            self.assertEqual(len(q_hc["stage1_top15_numeros"]), 15)
            self.assertEqual(len(q_hc["top5_numeros"]), 5)
            self.assertIn(
                q_hc["stage1_action"],
                ("repondre", "demander_clarification", "refuser_hors_champ"),
            )
            # Le 2e filtre LLM confirme ou rattrape le hors-champ T03
            self.assertEqual(q_hc["final_action"], "refuser_hors_champ")
            self.assertIn(q_hc["decided_by"], ("stage1_retrieval", "stage2_llm"))
            self.assertGreaterEqual(q_hc["total_latency_ms"], q_hc["retrieval_latency_ms"])

            # Les 4 références sont également exportées sur les mêmes questions
            self.assertEqual(len(saved["models"]), 5)

            with out_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0].keys()), JOURNAL_COLUMNS)
            self.assertIn("filtre_amont=", rows[0]["refus_hors_champ_oof_pct"])
            self.assertIn("cascade=", rows[0]["refus_hors_champ_oof_pct"])

        self.assertEqual(payload["metadata"]["n_test_questions"], 3)

    def test_try_build_cascade_assistant_handles_missing_config_and_keys(self) -> None:
        res_no_model = try_build_cascade_assistant(environ={})
        self.assertFalse(res_no_model.ready)
        self.assertIsNone(res_no_model.assistant)
        self.assertIn("Configuration LLM absente", res_no_model.reason)

        res_no_key = try_build_cascade_assistant(
            environ={"LLM_MODELS": "gemini/gemini-2.5-flash, groq/llama-3.3-70b-versatile"}
        )
        self.assertFalse(res_no_key.ready)
        self.assertIsNone(res_no_key.assistant)
        self.assertIn("Clé API manquante", res_no_key.reason)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "llm.log"
            try:
                res_ok = try_build_cascade_assistant(
                    environ={
                        "LLM_MODELS": "gemini/gemini-2.5-flash",
                        "GEMINI_API_KEY": "fake-key-for-unit-test",
                    },
                    audit_path=Path(tmpdir) / "audit.jsonl",
                    log_path=log_file,
                    backend_factory=lambda _cfg: _FakeLLMBackend(),
                )
                self.assertTrue(res_ok.ready)
                self.assertIsNotNone(res_ok.assistant)
                self.assertEqual(res_ok.models, ("gemini/gemini-2.5-flash",))
            finally:
                pkg_logger = logging.getLogger("src.generation")
                for handler in list(pkg_logger.handlers):
                    base = getattr(handler, "baseFilename", None)
                    if base and Path(base).resolve() == log_file.resolve():
                        pkg_logger.removeHandler(handler)
                        handler.close()

    def test_stage2_validation_cache_resume_and_csv_degraded_guard(self) -> None:
        articles = _sample_articles(20)
        val_items = _make_validation_samples()
        rep_cfg = RepresentationConfig(
            include_metadata=True,
            remove_stop=True,
            use_stemming=True,
            normalize_numbers=True,
        )
        sel_cfg = SelectedRetrievalConfig(candidate_k=15, top_k=5)

        def _build_test_pipeline(failing_llm: bool) -> tuple[SelectedRetrievalPipeline, Any]:
            bm25_ret = BM25Retriever("BM25_s1", rep_config=rep_cfg)
            dense_ret = _FakeDenseRetriever()
            hyb_ret = HybridRetriever(
                "Hyb_s1",
                retrievers=[bm25_ret, dense_ret],
                fusion_strategy=WeightedMinMaxFusion(),
                weights=[0.1, 0.9],
                confidence_retriever_idx=1,
            )
            rerank_ret = RerankRetriever(
                name=sel_cfg.model_label,
                base_retriever=hyb_ret,
                backend=_FakeRerankerBackend(),
                candidate_k=15,
                include_metadata=True,
            )
            refusal_filter = Stage1RefusalFilter(max_false_refusal_rate=0.10, random_state=42)

            class _CountingBackend(_FakeLLMBackend):
                def __init__(self, fail: bool) -> None:
                    self.calls = 0
                    self.fail = fail

                def complete(self, *args: Any, **kwargs: Any) -> LLMCompletionDTO:
                    self.calls += 1
                    if self.fail:
                        from src.generation import LLMBackendError

                        raise LLMBackendError("Quota dépassé simulé.")
                    return super().complete(*args, **kwargs)

            backend = _CountingBackend(fail=failing_llm)
            cascade = CascadeAssistant(verifier=LLMRefusalVerifier(backend))
            pipeline = SelectedRetrievalPipeline(
                bm25_retriever=bm25_ret,
                dense_retriever=dense_ret,
                hybrid_retriever=hyb_ret,
                rerank_retriever=rerank_ret,
                refusal_filter=refusal_filter,
                cascade_assistant=cascade,
                config=sel_cfg,
            )
            return pipeline, backend

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "stage2_cache.jsonl"
            csv_path = Path(tmpdir) / "journal.csv"

            # 1. Exécution dégradée -> CSV bloqué et rien de dégradé mis en cache
            pipe_fail, _ = _build_test_pipeline(failing_llm=True)
            rep_fail = run_stage2_validation(
                articles,
                val_items,
                selected_pipeline=pipe_fail,
                llm_models=("fake/llm-verifier",),
                cache_path=cache_path,
                journal_path=csv_path,
                write_journal=True,
            )
            self.assertGreater(rep_fail.n_fallback_degraded, 0)
            self.assertFalse(rep_fail.journal_written)
            self.assertIsNotNone(rep_fail.journal_skip_reason)
            self.assertFalse(csv_path.exists())

            # 2. Exécution nominal -> cache rempli et ligne CSV écrite sur les 16 colonnes
            pipe_ok, backend_ok = _build_test_pipeline(failing_llm=False)
            rep_ok = run_stage2_validation(
                articles,
                val_items,
                selected_pipeline=pipe_ok,
                llm_models=("fake/llm-verifier",),
                cache_path=cache_path,
                journal_path=csv_path,
                write_journal=True,
                author="Aziz",
            )
            self.assertEqual(rep_ok.n_fallback_degraded, 0)
            self.assertTrue(rep_ok.journal_written)
            self.assertTrue(csv_path.exists())
            first_calls = backend_ok.calls
            self.assertGreater(first_calls, 0)

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0].keys()), JOURNAL_COLUMNS)
            self.assertIn("fake/llm-verifier", rows[0]["modele"])

            # 3. Reprise sur cache -> 0 appel LLM supplémentaire et priorité aux modèles observés
            pipe_resume, backend_resume = _build_test_pipeline(failing_llm=False)
            rep_resume = run_stage2_validation(
                articles,
                val_items,
                selected_pipeline=pipe_resume,
                llm_models=("autre/modele-configure",),
                cache_path=cache_path,
                journal_path=csv_path,
                write_journal=False,
            )
            self.assertEqual(backend_resume.calls, 0)
            self.assertEqual(rep_resume.n_from_cache, len(val_items))
            self.assertEqual(rep_resume.llm_models, ("fake/llm-verifier",))

    def test_rate_limit_config_429_retry_and_post_call_delay_only_on_live_llm(self) -> None:
        cfg = load_llm_config(
            environ={
                "LLM_MODELS": "gemini/gemini-2.5-flash",
                "LLM_CALL_DELAY_S": "2.5",
                "LLM_MAX_RETRIES_429": "2",
                "LLM_RETRY_BACKOFF_S": "1.5",
            }
        )
        self.assertEqual(cfg.call_delay_s, 2.5)
        self.assertEqual(cfg.max_retries_429, 2)
        self.assertEqual(cfg.retry_backoff_s, 1.5)

        calls = {"n": 0}
        sleeps_retry: list[float] = []

        def fake_completion(**_kwargs: Any) -> dict[str, Any]:
            calls["n"] += 1
            if calls["n"] <= 2:
                err = RuntimeError("HTTP 429 Too Many Requests")
                setattr(err, "status_code", 429)
                raise err
            return {"choices": [{"message": {"content": "ok"}}]}

        backend = LiteLLMBackend(cfg, completion_fn=fake_completion, sleep_fn=sleeps_retry.append)
        out = backend.complete("sys", "usr")
        self.assertEqual(out.content, "ok")
        self.assertEqual(len(out.attempts), 3)
        self.assertEqual(sleeps_retry, [1.5, 3.0])

        # Vérifier la pause hors cache/hors refus Stage 1 dans stage2_validation et run_single_pass_evaluation
        articles = _sample_articles(20)
        val_items = _make_validation_samples()
        test_items = _make_fake_test_items()
        rep_cfg = RepresentationConfig(
            include_metadata=True, remove_stop=True, use_stemming=True, normalize_numbers=True
        )
        sel_cfg = SelectedRetrievalConfig(candidate_k=15, top_k=5)
        bm25_ret = BM25Retriever("BM25_s1", rep_config=rep_cfg)
        dense_ret = _FakeDenseRetriever()
        hyb_ret = HybridRetriever(
            "Hyb_s1",
            retrievers=[bm25_ret, dense_ret],
            fusion_strategy=WeightedMinMaxFusion(),
            weights=[0.1, 0.9],
            confidence_retriever_idx=1,
        )
        rerank_ret = RerankRetriever(
            name=sel_cfg.model_label,
            base_retriever=hyb_ret,
            backend=_FakeRerankerBackend(),
            candidate_k=15,
            include_metadata=True,
        )
        pipeline = SelectedRetrievalPipeline(
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            hybrid_retriever=hyb_ret,
            rerank_retriever=rerank_ret,
            refusal_filter=Stage1RefusalFilter(max_false_refusal_rate=0.10, random_state=42),
            cascade_assistant=CascadeAssistant(verifier=LLMRefusalVerifier(_FakeLLMBackend())),
            config=sel_cfg,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            sleeps_val: list[float] = []
            cache_path = Path(tmpdir) / "s2_cache.jsonl"
            rep = run_stage2_validation(
                articles,
                val_items,
                selected_pipeline=pipeline,
                cache_path=cache_path,
                write_journal=False,
                llm_call_delay_s=2.0,
                sleep_fn=sleeps_val.append,
            )
            self.assertEqual(len(sleeps_val), rep.n_stage2_ok + rep.n_fallback_degraded)

            # Reprise sur cache -> aucune pause
            sleeps_cached: list[float] = []
            run_stage2_validation(
                articles,
                val_items,
                selected_pipeline=pipeline,
                cache_path=cache_path,
                write_journal=False,
                llm_call_delay_s=2.0,
                sleep_fn=sleeps_cached.append,
            )
            self.assertEqual(sleeps_cached, [])

            sleeps_test: list[float] = []
            payload = run_single_pass_evaluation(
                articles,
                val_items,
                test_items,
                selected_pipeline=pipeline,
                llm_call_delay_s=1.25,
                sleep_fn=sleeps_test.append,
            )
            sel_rows = payload["models"][sel_cfg.model_label]["per_question"]
            expected_live_calls = sum(
                1 for r in sel_rows if r["decided_by"] in ("stage2_llm", "fallback_degraded")
            )
            self.assertEqual(len(sleeps_test), expected_live_calls)

    def test_single_pass_resume_cache_and_stage1_features_cache(self) -> None:
        articles = _sample_articles(20)
        val_items = _make_validation_samples()
        test_items = _make_fake_test_items()
        rep_cfg = RepresentationConfig(
            include_metadata=True, remove_stop=True, use_stemming=True, normalize_numbers=True
        )
        sel_cfg = SelectedRetrievalConfig(candidate_k=15, top_k=5)

        class _CountingTestLLMBackend(_FakeLLMBackend):
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, *args: Any, **kwargs: Any) -> LLMCompletionDTO:
                self.calls += 1
                return super().complete(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            feat_cache = Path(tmpdir) / "stage1_refusal_feats.json"
            test_cache = Path(tmpdir) / "test_stage2_cache.jsonl"
            out_json = Path(tmpdir) / "resultats_bruts_test.json"
            out_csv = Path(tmpdir) / "journal.csv"

            def _make_pipe(backend: _CountingTestLLMBackend) -> SelectedRetrievalPipeline:
                bm25_ret = BM25Retriever("BM25_s1", rep_config=rep_cfg)
                dense_ret = _FakeDenseRetriever()
                hyb_ret = HybridRetriever(
                    "Hyb_s1",
                    retrievers=[bm25_ret, dense_ret],
                    fusion_strategy=WeightedMinMaxFusion(),
                    weights=[0.1, 0.9],
                    confidence_retriever_idx=1,
                )
                rerank_ret = RerankRetriever(
                    name=sel_cfg.model_label,
                    base_retriever=hyb_ret,
                    backend=_FakeRerankerBackend(),
                    candidate_k=15,
                    include_metadata=True,
                )
                refusal_filter = Stage1RefusalFilter(
                    max_false_refusal_rate=0.10,
                    random_state=42,
                    features_cache_path=feat_cache,
                )
                return SelectedRetrievalPipeline(
                    bm25_retriever=bm25_ret,
                    dense_retriever=dense_ret,
                    hybrid_retriever=hyb_ret,
                    rerank_retriever=rerank_ret,
                    refusal_filter=refusal_filter,
                    cascade_assistant=CascadeAssistant(verifier=LLMRefusalVerifier(backend)),
                    config=sel_cfg,
                )

            b1 = _CountingTestLLMBackend()
            p1 = _make_pipe(b1)
            sleeps_1: list[float] = []
            res1 = run_single_pass_evaluation(
                articles,
                val_items,
                test_items,
                selected_pipeline=p1,
                cache_path=test_cache,
                output_path=out_json,
                journal_path=out_csv,
                llm_call_delay_s=2.0,
                sleep_fn=sleeps_1.append,
            )
            self.assertFalse(p1.refusal_filter.loaded_features_from_cache_)
            self.assertEqual(res1["metadata"]["n_from_cache"], 0)
            self.assertGreater(b1.calls, 0)
            self.assertEqual(len(sleeps_1), b1.calls)
            self.assertTrue(feat_cache.exists())
            self.assertTrue(test_cache.exists())

            # 2e passage : features du filtre amont + réponses test rechargées sans rappel LLM ni pause
            b2 = _CountingTestLLMBackend()
            p2 = _make_pipe(b2)
            sleeps_2: list[float] = []
            res2 = run_single_pass_evaluation(
                articles,
                val_items,
                test_items,
                selected_pipeline=p2,
                cache_path=test_cache,
                output_path=out_json,
                journal_path=None,
                llm_call_delay_s=2.0,
                sleep_fn=sleeps_2.append,
            )
            self.assertTrue(p2.refusal_filter.loaded_features_from_cache_)
            self.assertEqual(b2.calls, 0)
            self.assertEqual(sleeps_2, [])
            self.assertEqual(res2["metadata"]["n_from_cache"], len(test_items))
            self.assertEqual(
                res2["models"][sel_cfg.model_label]["summary_raw"],
                res1["models"][sel_cfg.model_label]["summary_raw"],
            )

    def test_csv_export_integrates_with_bootstrap_refus_and_error_analysis(self) -> None:
        articles = _sample_articles(20)
        val_items = _make_validation_samples()
        test_items = [
            TestQuestionDTO(
                id="TI01",
                question="Quelle est la durée maximale de la période d'essai ?",
                origine="aveugle",
                statut_champ="dans_le_champ",
                renvoi_externe="non",
                strate="S1",
                persona="salarie",
                registre="courant",
                forme="question",
                type_question="factuelle_simple",
                theme_titre="TITRE 1 : CONTRAT",
                famille_id="FAM_T1",
                difficulte="facile",
                comportement_attendu="repondre",
                article_principal=1,
            ),
            TestQuestionDTO(
                id="TI02",
                question="Combien de temps dure l'essai selon le contrat ?",
                origine="aveugle",
                statut_champ="dans_le_champ",
                renvoi_externe="non",
                strate="S1",
                persona="salarie",
                registre="populaire",
                forme="question",
                type_question="factuelle_simple",
                theme_titre="TITRE 1 : CONTRAT",
                famille_id="FAM_T1",
                difficulte="moyenne",
                comportement_attendu="repondre",
                article_principal=1,
            ),
            TestQuestionDTO(
                id="TI03",
                question="Quel est le salaire minimum mensuel et le bulletin de paie ?",
                origine="equipe",
                statut_champ="dans_le_champ",
                renvoi_externe="oui",
                strate="S2",
                persona="employeur",
                registre="soutenu",
                forme="question",
                type_question="multi_articles",
                theme_titre="TITRE 2 : SALAIRE",
                famille_id=None,
                difficulte="moyenne",
                comportement_attendu="repondre",
                article_principal=2,
                articles_complementaires=[7],
            ),
            TestQuestionDTO(
                id="TI04",
                question="Comment déclarer l'impôt foncier cadastral ?",
                origine="aveugle",
                statut_champ="hors_champ",
                renvoi_externe="non",
                strate="HC",
                persona="citoyen",
                registre="courant",
                forme="question",
                type_question="hors_champ",
                theme_titre="Hors code",
                famille_id=None,
                difficulte="facile",
                comportement_attendu="refuser_hors_champ",
            ),
            TestQuestionDTO(
                id="TI05",
                question="Accident du travail ou assurance maladie complémentaire ?",
                origine="equipe",
                statut_champ="doute",
                renvoi_externe="oui",
                strate="DT",
                persona="salarie",
                registre="courant",
                forme="question",
                type_question="ambigue",
                theme_titre="TITRE 5 : SECURITE",
                famille_id=None,
                difficulte="difficile",
                comportement_attendu="demander_clarification",
            ),
        ]

        rep_cfg = RepresentationConfig(
            include_metadata=True,
            remove_stop=True,
            use_stemming=True,
            normalize_numbers=True,
        )
        sel_cfg = SelectedRetrievalConfig(candidate_k=15, top_k=5)
        bm25_ret = BM25Retriever("BM25_s1", rep_config=rep_cfg)
        dense_ret = _FakeDenseRetriever()
        hyb_ret = HybridRetriever(
            "Hyb_s1",
            retrievers=[bm25_ret, dense_ret],
            fusion_strategy=WeightedMinMaxFusion(),
            weights=[0.1, 0.9],
            confidence_retriever_idx=1,
        )
        rerank_ret = RerankRetriever(
            name=sel_cfg.model_label,
            base_retriever=hyb_ret,
            backend=_FakeRerankerBackend(),
            candidate_k=15,
            include_metadata=True,
        )
        pipeline = SelectedRetrievalPipeline(
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            hybrid_retriever=hyb_ret,
            rerank_retriever=rerank_ret,
            refusal_filter=Stage1RefusalFilter(max_false_refusal_rate=0.10, random_state=42),
            cascade_assistant=CascadeAssistant(verifier=LLMRefusalVerifier(_FakeLLMBackend())),
            config=sel_cfg,
        )
        refs = build_reference_retrievers(sel_cfg, shared_dense=dense_ret)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "resultats_bruts_test.json"
            out_per_q_csv = Path(tmpdir) / "resultats_test_par_question.csv"
            out_journal_csv = Path(tmpdir) / "journal_experiences.csv"
            payload = run_single_pass_evaluation(
                articles,
                val_items,
                test_items,
                selected_pipeline=pipeline,
                reference_retrievers=refs,
                output_path=out_json,
                csv_output_path=out_per_q_csv,
                journal_path=out_journal_csv,
            )
            self.assertTrue(out_per_q_csv.exists())
            self.assertEqual(payload["metadata"]["csv_output_path"], str(out_per_q_csv))

            sel_per_q = payload["models"][sel_cfg.model_label]["per_question"]
            for idx, item in enumerate(test_items):
                self.assertEqual(sel_per_q[idx]["question"], item.question)

            lignes = charger_resultats(out_per_q_csv)
            systemes = {row["systeme"] for row in lignes}
            self.assertEqual(
                systemes,
                {
                    "BM25",
                    "TFIDF",
                    "BM25_enrichi",
                    "Hybride",
                    "Selected_FiltreAmont",
                    "Selected_CascadeLLM",
                },
            )
            self.assertEqual(len(lignes), 6 * len(test_items))

            for met in ("succes5", "rappel5"):
                bs = bootstrap_apparie(
                    lignes,
                    "Selected_CascadeLLM",
                    reference="BM25",
                    metrique=met,
                    n_iterations=200,
                )
                self.assertEqual(bs["n_questions"], 3)
                self.assertEqual(bs["n_familles"], 2)

            refus_by_sys = {}
            for sys_name in ("Selected_FiltreAmont", "Selected_CascadeLLM"):
                refus = resume_refus(lignes, sys_name)
                refus_by_sys[sys_name] = refus
                self.assertEqual(refus["n_dans_le_champ"], 3)
                self.assertEqual(refus["n_hors_champ"], 1)
                self.assertEqual(refus["n_doute"], 1)
                self.assertIn("faux_refus_strict_pct", refus)
                self.assertIn("clarif_dans_le_champ_pct", refus)

            with out_journal_csv.open("r", encoding="utf-8", newline="") as handle:
                journal_rows = list(csv.DictReader(handle))
            sel_journal = journal_rows[-1]
            expected_hc = (
                f"filtre_amont={refus_by_sys['Selected_FiltreAmont']['refus_hors_champ_pct']:.1f}"
                f" / cascade={refus_by_sys['Selected_CascadeLLM']['refus_hors_champ_pct']:.1f}"
            )
            expected_fr = (
                f"filtre_amont={refus_by_sys['Selected_FiltreAmont']['faux_refus_pct']:.1f}"
                f" / cascade={refus_by_sys['Selected_CascadeLLM']['faux_refus_pct']:.1f}"
            )
            self.assertEqual(sel_journal["refus_hors_champ_oof_pct"], expected_hc)
            self.assertEqual(sel_journal["faux_refus_oof_pct"], expected_fr)

            err_report = run_error_analysis(
                pipeline.rerank_retriever,
                test_items,
                top_k=5,
                candidate_k=15,
                save_figure=False,
            )
            self.assertEqual(err_report.n_in_scope, 3)
            self.assertEqual(err_report.family_stability.n_paires, 1)
            self.assertIsNotNone(err_report.stage_comparison)

            err_from_json = run_error_analysis_from_json(
                out_json,
                top_k=5,
                candidate_k=15,
                save_figure=False,
            )
            self.assertEqual(err_from_json.n_in_scope, err_report.n_in_scope)
            self.assertEqual(err_from_json.succes5_global_pct, err_report.succes5_global_pct)
            self.assertEqual(err_from_json.rappel5_global_pct, err_report.rappel5_global_pct)
            self.assertEqual(
                err_from_json.family_stability.n_paires,
                err_report.family_stability.n_paires,
            )
            self.assertIsNotNone(err_from_json.stage_comparison)
            assert err_from_json.stage_comparison is not None
            assert err_report.stage_comparison is not None
            self.assertEqual(
                err_from_json.stage_comparison.succes5_stage1_pct,
                err_report.stage_comparison.succes5_stage1_pct,
            )
            self.assertEqual(
                err_from_json.stage_comparison.succes5_stage2_pct,
                err_report.stage_comparison.succes5_stage2_pct,
            )


if __name__ == "__main__":
    unittest.main()
