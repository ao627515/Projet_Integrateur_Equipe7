"""Tests unitaires : chemins centralisés, DTO Pydantic, classes pures internes et SOLID."""

from __future__ import annotations

import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from src.common.constants import (
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TOP_K,
    EXPECTED_ARTICLE_COUNT,
)
from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_VALIDATION_PATH,
    PROJECT_ROOT,
    assert_not_test_dataset,
)
from src.retrieval.base import BaseRetriever, QueryInput
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.catalog import (
    ExperimentSpec,
    build_default_experiments,
    build_default_tuning_specs,
)
from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.embeddings import prepare_gpu_runtime, resolve_onnx_providers
from src.retrieval.evaluation import (
    build_group_ids,
    classify_case_6,
    get_validation_folds,
)
from src.retrieval.fusion import FusionStrategy, RRFFusion, WeightedMinMaxFusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.journal import (
    ExperienceJournal,
    deduplicate_journal_rows,
    resolve_author,
    write_journal_csv,
)
from src.retrieval.pipeline import RetrievalExperimentPipeline
from src.retrieval.plotting import (
    generate_validation_figures,
    plot_refusal_3zones,
    plot_refusal_benchmark,
    plot_tuning_surfaces,
)
from src.retrieval.refusal import RefusalThresholds, decide_action, effective_false_refusal_cap
from src.retrieval.refusal_benchmark import (
    _build_question_features,
    decide_prob_action,
    run_refusal_ablation_oof,
)
from src.retrieval.reranker import RerankRetriever
from src.retrieval.representations import (
    FORBIDDEN_QA_FIELDS,
    RepresentationConfig,
    build_article_text,
    extract_question_text,
    get_variables_audit_table,
    normalize_french_numbers,
    preprocess_tokens,
)
from src.retrieval.schemas import (
    ArticleDTO,
    ExperimentRowDTO,
    ValidationQuestionDTO,
    load_articles_dto,
    load_validation_questions_dto,
)
from src.retrieval.semantic import SemanticRetriever
from src.retrieval.tfidf import TfidfRetriever
from src.retrieval.tuning import TuningResult


class _FakeEmbeddingBackend:
    """Encodeur factice déterministe pour tester SemanticRetriever hors ligne."""

    def __init__(self, device: str = "cpu") -> None:
        self.doc_calls = 0
        self.query_calls = 0
        self._device = device

    @property
    def model_name(self) -> str:
        return "fake/e5-test"

    @property
    def active_device(self) -> str:
        return self._device

    def _featurize(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array(
            [
                float("essai" in low or "contrat" in low) + 0.1,
                float("licenciement" in low or "préavis" in low) + 0.1,
                float("congé" in low or "repos" in low) + 0.1,
                1.0 / (1.0 + len(low) % 7),
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def encode_documents(self, texts):
        self.doc_calls += 1
        return np.vstack([self._featurize(t) for t in texts])

    def encode_queries(self, texts):
        self.query_calls += 1
        return np.vstack([self._featurize(t) for t in texts])


class _FakeRerankerBackend:
    """Reclasseur factice déterministe donnant un score élevé aux passages pertinents."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "fake/reranker-test"

    @property
    def active_device(self) -> str:
        return "cpu"

    def score_pairs(self, query: str, documents):
        self.calls += 1
        q_words = set(query.lower().split())
        out = []
        for doc in documents:
            d_words = set(doc.lower().split())
            overlap = len(q_words & d_words) / max(1, len(q_words))
            out.append(min(0.95, 0.1 + 0.8 * overlap))
        return np.asarray(out, dtype=np.float32)


class _ConstantFusion:
    """Stratégie de fusion personnalisée injectée pour vérifier l'ouverture à l'extension."""

    def fuse(self, art_nums, score_arrays, weights):
        return np.asarray(score_arrays[0], dtype=float)


class RetrievalTests(unittest.TestCase):
    """Vérifie les contrats DTO, les principes SOLID, l'anti-fuite et la validation croisée."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.articles = load_articles_dto(DEFAULT_CORPUS_PATH)
        cls.val_items = load_validation_questions_dto(DEFAULT_VALIDATION_PATH)

    def test_centralized_paths_and_test_guard(self) -> None:
        self.assertTrue((PROJECT_ROOT / "pyproject.toml").exists())
        assert_not_test_dataset(DEFAULT_VALIDATION_PATH)
        with self.assertRaises(PermissionError):
            assert_not_test_dataset(DEFAULT_TEST_PATH)
        with self.assertRaises(PermissionError):
            load_validation_questions_dto(DEFAULT_TEST_PATH)

    def test_boundary_dtos_and_pure_internal_query(self) -> None:
        self.assertEqual(len(self.articles), EXPECTED_ARTICLE_COUNT)
        self.assertEqual(len(self.val_items), 189)
        self.assertIsInstance(self.articles[0], ArticleDTO)
        self.assertIsInstance(self.val_items[0], ValidationQuestionDTO)

        q_internal = self.val_items[0].to_query_input()
        self.assertIsInstance(q_internal, QueryInput)
        self.assertFalse(hasattr(q_internal, "article_principal"))
        self.assertFalse(hasattr(q_internal, "statut_champ"))
        self.assertEqual(extract_question_text(q_internal), self.val_items[0].question.strip())

        with self.assertRaises(ValidationError):
            ArticleDTO(
                numero=0,
                titre="T",
                chapitre="C",
                section="S",
                texte="Texte",
                source_pdf="doc.pdf",
                pages_pdf=["p. 1"],
            )
        with self.assertRaises(ValidationError):
            ValidationQuestionDTO(
                id="Q000",
                question="Question test ?",
                origine="aveugle",
                statut_champ="statut_inconnu",  # type: ignore[arg-type]
                renvoi_externe="non",
                strate="hors_champ",
            )

    def test_representations_zero_leakage_and_numbers(self) -> None:
        sample_item = {
            "id": "Q999",
            "question": "On me fait travailler quarante-huit heures par semaine",
            "article_principal": 999,
            "points_cles": ["secret_leak_token"],
            "reponse_reference": "secret_reference_token",
        }
        q_text = extract_question_text(sample_item)
        self.assertNotIn("secret_leak_token", q_text)
        self.assertNotIn("secret_reference_token", q_text)
        self.assertEqual(
            normalize_french_numbers("quarante-huit heures et quinze jours"),
            "48 heures et 15 jours",
        )
        self.assertEqual(normalize_french_numbers("un contrat de deux ans"), "un contrat de 2 ans")

        cfg = RepresentationConfig(
            include_metadata=True,
            remove_stop=True,
            use_stemming=True,
            normalize_numbers=True,
        )
        tokens = preprocess_tokens(q_text, cfg)
        self.assertIn("48", tokens)
        art_txt = build_article_text(self.articles[0], include_metadata=True)
        self.assertIn(self.articles[0].titre, art_txt)

        audit = get_variables_audit_table()
        self.assertGreaterEqual(len(audit), 5)
        for forbidden in FORBIDDEN_QA_FIELDS:
            for row in audit:
                self.assertNotEqual(row["variable"], forbidden)

    def test_group_ids_null_handling_and_disjoint_folds(self) -> None:
        groups = build_group_ids(self.val_items)
        self.assertEqual(len(groups), len(self.val_items))
        self.assertNotIn("None", groups)
        self.assertEqual(len(set(groups)), len(self.val_items))

        folds = get_validation_folds(
            self.val_items, n_splits=DEFAULT_N_SPLITS, random_state=DEFAULT_RANDOM_STATE
        )
        self.assertEqual(len(folds), DEFAULT_N_SPLITS)
        seen_val: set[int] = set()
        for train_idx, val_idx in folds:
            train_set = {int(i) for i in train_idx}
            val_set = {int(i) for i in val_idx}
            self.assertEqual(train_set & val_set, set())
            train_groups = {groups[i] for i in train_set}
            val_groups = {groups[i] for i in val_set}
            self.assertEqual(train_groups & val_groups, set())
            seen_val |= val_set
        self.assertEqual(len(seen_val), len(self.val_items))

    def test_retrievers_and_injectable_fusion_strategies(self) -> None:
        cfg = RepresentationConfig(
            include_metadata=True,
            remove_stop=True,
            use_stemming=True,
            normalize_numbers=True,
        )
        bm25 = BM25Retriever("BM25_test", rep_config=cfg)
        tfidf = TfidfRetriever("TFIDF_test", rep_config=cfg, ngram_range=(1, 2), sublinear_tf=True)
        hybrid_rrf = HybridRetriever(
            "Hybrid_rrf",
            retrievers=[bm25, tfidf],
            fusion_strategy=RRFFusion(rrf_k=60),
            confidence_retriever_idx=1,
        )
        hybrid_weighted = HybridRetriever(
            "Hybrid_weighted",
            retrievers=[bm25, tfidf],
            fusion_strategy=WeightedMinMaxFusion(),
            confidence_retriever_idx=1,
        )
        custom_strategy: FusionStrategy = _ConstantFusion()
        hybrid_custom = HybridRetriever(
            "Hybrid_custom",
            retrievers=[bm25, tfidf],
            fusion_strategy=custom_strategy,
        )

        for ret in (bm25, tfidf, hybrid_rrf, hybrid_weighted, hybrid_custom):
            self.assertIsInstance(ret, BaseRetriever)
            ret.index(self.articles)
            res1 = ret.search("Quelle est la durée maximale du contrat à l'essai ?", top_k=DEFAULT_TOP_K)
            res2 = ret.search("Quelle est la durée maximale du contrat à l'essai ?", top_k=DEFAULT_TOP_K)
            self.assertEqual(len(res1.top_articles), DEFAULT_TOP_K)
            self.assertEqual(res1.top_numeros, res2.top_numeros)
            self.assertGreaterEqual(res1.s1, res1.s2)
            self.assertAlmostEqual(res1.delta_12, res1.s1 - res1.s2, places=9)

    def test_pipeline_injection_writes_validated_csv(self) -> None:
        raw_cfg = RepresentationConfig()
        spec = ExperimentSpec(
            name="Test Pipeline BM25",
            variables_desc="texte seul",
            protocol_desc="BM25Okapi; StratifiedGroupKFold(k=5)",
            retriever=BM25Retriever("BM25_pipe", rep_config=raw_cfg),
            comment="Test d'injection",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            journal_out = Path(tmpdir) / "journal.csv"
            figs_out = Path(tmpdir) / "figures"
            cfg = RetrievalExperimentConfig(journal_path=journal_out, figures_dir=figs_out, append_journal=True)
            res1 = RetrievalExperimentPipeline(
                config=cfg,
                experiments=[spec],
                tuning_specs=[],
            ).run()
            self.assertEqual(len(res1["rows"]), 1)
            self.assertRegex(
                res1["rows"][0].date_auteur,
                r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}, .+$",
            )
            res2 = RetrievalExperimentPipeline(
                config=cfg,
                experiments=[spec],
                tuning_specs=[],
            ).run()
            self.assertEqual(res2["total_journal_rows"], 1)
            spec2 = ExperimentSpec(
                name="Test Pipeline BM25 v2",
                variables_desc="texte seul",
                protocol_desc="BM25Okapi(k1=1.2); StratifiedGroupKFold(k=5)",
                retriever=BM25Retriever("BM25_pipe_v2", rep_config=raw_cfg),
                comment="Variante distincte",
            )
            res3 = RetrievalExperimentPipeline(
                config=cfg,
                experiments=[spec2],
                tuning_specs=[],
            ).run()
            self.assertEqual(res3["total_journal_rows"], 2)
            content = journal_out.read_text(encoding="utf-8")
            self.assertIn("Test Pipeline BM25", content)
            self.assertIn("Test Pipeline BM25 v2", content)
            lines = content.splitlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue(all(line.strip() for line in lines))

            summary_pipe = res1["summaries"]["Test Pipeline BM25"]
            bm25_ret = spec.retriever
            fake_tuning = {
                "Reglage OOF : BM25 enrichi": TuningResult(
                    oof_summary=summary_pipe,
                    chosen_per_fold=(),
                    best_overall_label="k1=1.5, b=0.75",
                    best_overall_retriever=bm25_ret,
                    best_overall_summary=summary_pipe,
                    n_candidates=2,
                    candidate_summaries=(
                        ("k1=1.2, b=0.5", summary_pipe),
                        ("k1=1.5, b=0.75", summary_pipe),
                    ),
                ),
                "Reglage OOF : Hybride (BM25 + TF-IDF char)": TuningResult(
                    oof_summary=summary_pipe,
                    chosen_per_fold=(),
                    best_overall_label="mode=weighted, w_bm25=0.4",
                    best_overall_retriever=bm25_ret,
                    best_overall_summary=summary_pipe,
                    n_candidates=2,
                    candidate_summaries=(
                        ("mode=rrf, k=60, w_bm25=0.5", summary_pipe),
                        ("mode=weighted, w_bm25=0.4", summary_pipe),
                    ),
                ),
            }
            paths = generate_validation_figures(
                res1["summaries"],
                res1["refusal_reports"],
                best_model_name="Test Pipeline BM25",
                figures_dir=figs_out,
                ref_line_name="Test Pipeline BM25",
                tuning_results=fake_tuning,
            )
            self.assertEqual(len(paths), 4)
            self.assertTrue(plot_tuning_surfaces(fake_tuning, figures_dir=figs_out).exists())
            for p in paths:
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 0)

    def test_matrix_and_refusal_zones(self) -> None:
        self.assertEqual(classify_case_6(1.0, 1.0), "S1_Accepte_Complet")
        self.assertEqual(classify_case_6(1.0, 0.5), "S1_Doute_Partiel")
        self.assertEqual(classify_case_6(1.0, 0.33), "S1_Refus_CouvInsuff")
        self.assertEqual(classify_case_6(0.0, 0.85), "S0_Refus_Inversion")
        self.assertEqual(classify_case_6(0.0, 0.5), "S0_Refus_AmbiguCrit")
        self.assertEqual(classify_case_6(0.0, 0.0), "S0_Refus_EchecFranc")
        self.assertEqual(
            classify_case_6(1.0, 0.70, refusal_threshold=0.30, acceptable_threshold=0.70),
            "S1_Accepte_Complet",
        )
        self.assertEqual(resolve_author(PROJECT_ROOT, "Testeur"), "Testeur")
        self.assertTrue(len(resolve_author(PROJECT_ROOT, None)) > 0)

        thr = RefusalThresholds(tau_score=0.10, tau_haut=0.30, tau_marge=0.05)
        self.assertEqual(decide_action(0.05, 0.02, thr), "refuser_hors_champ")
        self.assertEqual(decide_action(0.20, 0.02, thr), "demander_clarification")
        self.assertEqual(decide_action(0.20, 0.08, thr), "repondre")
        self.assertEqual(decide_action(0.35, 0.01, thr), "repondre")

        cap_small = effective_false_refusal_cap(0.10, 40)
        cap_med = effective_false_refusal_cap(0.10, 112)
        cap_large = effective_false_refusal_cap(0.10, 1000)
        self.assertGreater(cap_small, 0.0)
        self.assertLess(cap_small, cap_med)
        self.assertLess(cap_med, cap_large)
        self.assertLess(cap_large, 0.10)
        self.assertAlmostEqual(effective_false_refusal_cap(0.10, 0), 0.10)

        self.assertEqual(decide_prob_action(0.20, 0.40, 0.70), "repondre")
        self.assertEqual(decide_prob_action(0.55, 0.40, 0.70), "demander_clarification")
        self.assertEqual(decide_prob_action(0.75, 0.40, 0.70), "refuser_hors_champ")
        self.assertEqual(decide_prob_action(0.50, 0.50, 0.50), "refuser_hors_champ")

    def test_semantic_provider_resolution_and_caching(self) -> None:
        self.assertEqual(
            resolve_onnx_providers("auto", available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"]),
            (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"),
        )
        self.assertEqual(
            resolve_onnx_providers("gpu", available_providers=["ROCMExecutionProvider", "CPUExecutionProvider"]),
            (["ROCMExecutionProvider", "CPUExecutionProvider"], "rocm"),
        )
        self.assertEqual(
            resolve_onnx_providers("auto", available_providers=["DmlExecutionProvider", "CPUExecutionProvider"]),
            (["DmlExecutionProvider", "CPUExecutionProvider"], "dml"),
        )
        self.assertEqual(
            resolve_onnx_providers("auto", available_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]),
            (["CoreMLExecutionProvider", "CPUExecutionProvider"], "coreml"),
        )
        self.assertEqual(
            resolve_onnx_providers("dml", available_providers=["CPUExecutionProvider"]),
            (["CPUExecutionProvider"], "cpu"),
        )
        self.assertEqual(
            resolve_onnx_providers("auto", available_providers=["CPUExecutionProvider"]),
            (["CPUExecutionProvider"], "cpu"),
        )
        self.assertEqual(
            resolve_onnx_providers("cpu", available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"]),
            (["CPUExecutionProvider"], "cpu"),
        )
        with self.assertRaises(ValueError):
            resolve_onnx_providers("tpu", available_providers=["CPUExecutionProvider"])

        backend = _FakeEmbeddingBackend(device="cuda")
        sem = SemanticRetriever("Sem_test", backend=backend)
        self.assertIsInstance(sem, BaseRetriever)
        self.assertEqual(sem.active_device, "cuda")
        sem.index(self.articles[:20])
        sem.index(self.articles[:20])
        self.assertEqual(backend.doc_calls, 1)

        r1 = sem.search("Quelle est la durée du contrat à l'essai ?", top_k=DEFAULT_TOP_K)
        r2 = sem.search("Quelle est la durée du contrat à l'essai ?", top_k=DEFAULT_TOP_K)
        self.assertEqual(backend.query_calls, 1)
        self.assertEqual(r1.top_numeros, r2.top_numeros)
        self.assertEqual(len(r1.top_articles), DEFAULT_TOP_K)

        bm25 = BM25Retriever("BM25_sub")
        hyb = HybridRetriever(
            "Hyb_sem_test",
            retrievers=[bm25, sem],
            fusion_strategy=RRFFusion(rrf_k=60),
            confidence_retriever_idx=1,
        )
        hyb.index(self.articles[:20])
        self.assertGreaterEqual(hyb.search("contrat essai", top_k=DEFAULT_TOP_K).s1, 0.0)

        cfg_no_sem = RetrievalExperimentConfig(enable_semantic=False)
        cfg_sem = RetrievalExperimentConfig(enable_semantic=True)
        self.assertEqual(len(build_default_experiments(cfg_no_sem)), 7)
        self.assertEqual(len(build_default_experiments(cfg_sem)), 11)
        self.assertEqual(len(build_default_tuning_specs(cfg_no_sem)), 2)
        self.assertEqual(len(build_default_tuning_specs(cfg_sem)), 3)

    def test_reranker_and_refusal_ablation_oof(self) -> None:
        subset_arts = self.articles[:40]
        subset_items = [
            it
            for it in self.val_items
            if it.statut_champ in ("hors_champ", "doute")
            or (it.article_principal is not None and it.article_principal <= 40)
        ]
        # S'assure d'avoir au moins 5 éléments par classe pour 2 plis ou 5 plis
        folds = get_validation_folds(subset_items, n_splits=2, random_state=DEFAULT_RANDOM_STATE)
        sem = SemanticRetriever("Sem_rerank", backend=_FakeEmbeddingBackend())
        bm25 = BM25Retriever("BM25_rerank")
        hyb = HybridRetriever(
            "Hyb_rerank",
            retrievers=[bm25, sem],
            fusion_strategy=WeightedMinMaxFusion(),
            weights=[0.1, 0.9],
            confidence_retriever_idx=1,
        )
        ce_backend = _FakeRerankerBackend()
        reranker = RerankRetriever("Rerank_test", base_retriever=hyb, backend=ce_backend, candidate_k=10)
        rows = run_refusal_ablation_oof(
            base_retriever=hyb,
            dense_ref=sem,
            bm25_ref=bm25,
            rerank_retriever=reranker,
            articles=subset_arts,
            val_items=subset_items,
            folds=folds,
            max_false_refusal_rate=0.10,
            top_k=DEFAULT_TOP_K,
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(ce_backend.calls, len(subset_items))
        for r in rows:
            self.assertGreaterEqual(r.auc_roc_oof, 0.0)
            self.assertLessEqual(r.auc_roc_oof, 1.0)
            self.assertGreaterEqual(r.clarif_doute_oof_pct, 0.0)
            self.assertLessEqual(r.clarif_doute_oof_pct, r.prudence_doute_oof_pct)
            self.assertEqual(len(r.confusion_3x3), 3)
            self.assertTrue(all(len(row_vals) == 3 for row_vals in r.confusion_3x3))
            self.assertEqual(sum(sum(row_vals) for row_vals in r.confusion_3x3), len(subset_items))
        for r_clf in (rows[1], rows[3]):
            self.assertIsNotNone(r_clf.tau_doute_med)
            self.assertIsNotNone(r_clf.tau_refus_med)
            assert r_clf.tau_doute_med is not None and r_clf.tau_refus_med is not None
            self.assertGreaterEqual(r_clf.tau_doute_med, 0.0)
            self.assertLessEqual(r_clf.tau_doute_med, r_clf.tau_refus_med)
            self.assertLessEqual(r_clf.tau_refus_med, 1.0)

        x_base, x_ce, statuts, _ = _build_question_features(
            subset_items[:6],
            dense_ref=sem,
            bm25_ref=bm25,
            rerank_retriever=reranker,
        )
        self.assertEqual(x_base.shape, (6, 6))
        self.assertEqual(x_ce.shape, (6, 6))
        self.assertEqual(len(statuts), 6)
        self.assertTrue(np.all(np.isfinite(x_base)))
        self.assertTrue(np.all(np.isfinite(x_ce)))

        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = plot_refusal_benchmark(rows, figures_dir=Path(tmpdir))
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 0)
            fig_3z = plot_refusal_3zones(rows[3], figures_dir=Path(tmpdir))
            self.assertTrue(fig_3z.exists())
            self.assertGreater(fig_3z.stat().st_size, 0)

    def test_prepare_gpu_runtime_and_auto_provider_resolution(self) -> None:
        # Ne doit jamais lever d'exception, même sans DLL/lib CUDA présentes
        prepare_gpu_runtime()
        provs_gpu, dev_gpu = resolve_onnx_providers(
            "auto",
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(provs_gpu, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(dev_gpu, "cuda")

        provs_cpu, dev_cpu = resolve_onnx_providers(
            "auto",
            available_providers=["CPUExecutionProvider"],
        )
        self.assertEqual(provs_cpu, ["CPUExecutionProvider"])
        self.assertEqual(dev_cpu, "cpu")

    def test_journal_deduplication_and_dirty_guard(self) -> None:
        def make_row(
            commit: str = "abc1234",
            modele: str = "Modele A",
            reglages: str = "k=5",
            succes5: str = "50.0 (± 2.0)",
        ) -> ExperimentRowDTO:
            return ExperimentRowDTO(
                date_auteur="2026-12-03 10:00:00, test",
                commit=commit,
                modele=modele,
                variables="texte",
                reglages_protocole=reglages,
                succes5_aveugle_moy_std=succes5,
                rappel5_aveugle_moy_std="45.0 (± 2.0)",
                succes5_equipe_moy_std="55.0 (± 2.0)",
                rappel5_equipe_moy_std="50.0 (± 2.0)",
                succes5_global_moy_std="51.0 (± 2.0)",
                rappel5_global_moy_std="46.0 (± 2.0)",
                couverture_insuffisante_pct="10.0",
                refus_hors_champ_oof_pct="20.0",
                faux_refus_oof_pct="5.0",
                graine="42",
                commentaire="test",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            journal_path = Path(tmpdir) / "journal.csv"
            clean_row = make_row(commit="abc1234")
            dirty_row = make_row(commit="abc1234-dirty")

            # reject_dirty=True doit bloquer un commit -dirty
            with self.assertRaises(ValueError):
                write_journal_csv(journal_path, [dirty_row], reject_dirty=True)

            # reject_dirty=False doit émettre un avertissement UserWarning
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                total_dirty = write_journal_csv(journal_path, [dirty_row], reject_dirty=False)
                self.assertEqual(total_dirty, 1)
                self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))

            # deduplicate=False autorise les doublons exacts
            journal_raw = Path(tmpdir) / "journal_raw.csv"
            self.assertEqual(write_journal_csv(journal_raw, [clean_row], deduplicate=False), 1)
            self.assertEqual(write_journal_csv(journal_raw, [clean_row], deduplicate=False), 2)

            # ExperienceJournal déduplique par défaut les ré-exécutions identiques
            # mais conserve les variantes distinctes
            journal_dedup = Path(tmpdir) / "journal_dedup.csv"
            ej = ExperienceJournal(journal_dedup)
            self.assertEqual(ej.record([clean_row, clean_row]), 1)
            self.assertEqual(ej.record([make_row(commit="def5678", reglages="k=10")]), 2)

        # deduplicate_journal_rows préfère un commit propre à un doublon -dirty
        rows_raw = [
            make_row(commit="aaa1111-dirty").to_csv_dict(),
            make_row(commit="bbb2222").to_csv_dict(),
            make_row(commit="bbb2222-dirty").to_csv_dict(),
        ]
        cleaned = deduplicate_journal_rows(rows_raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["commit"], "bbb2222")


if __name__ == "__main__":
    unittest.main()
