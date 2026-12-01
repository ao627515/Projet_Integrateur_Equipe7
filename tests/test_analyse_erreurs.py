"""Tests unitaires pour src/evaluation/analyse_erreurs.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.common.paths import DEFAULT_TEST_PATH
from src.evaluation.analyse_erreurs import (
    compute_family_stability,
    compute_stage_comparison,
    compute_subgroup_scores,
    format_worst_cases_records,
    load_evaluation_questions,
    run_error_analysis,
)
from src.retrieval.base import SearchResult, build_search_result


class _StubRetriever:
    """Retriever déterministe configurable par texte de question."""

    def __init__(self, name: str, scores_by_question: dict[str, dict[int, float]]) -> None:
        self.name = name
        self._art_nums = list(range(1, 21))
        self._scores = scores_by_question

    def index(self, articles) -> None:  
        return None

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        mapping = self._scores.get(question.strip(), {})
        arr = np.array([float(mapping.get(n, 0.01)) for n in self._art_nums], dtype=float)
        return self._art_nums, arr

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        nums, scores = self.score_all(question)
        return build_search_result(nums, scores, top_k=top_k)


class _StubTwoStageRetriever(_StubRetriever):
    """Simule un RerankRetriever avec base_retriever et candidate_k."""

    def __init__(
        self,
        name: str,
        base_retriever: _StubRetriever,
        scores_by_question: dict[str, dict[int, float]],
        candidate_k: int = 8,
    ) -> None:
        super().__init__(name, scores_by_question)
        self.base_retriever = base_retriever
        self.candidate_k = candidate_k


def _make_sample_items() -> list[dict]:
    """Construit 5 questions dans_le_champ (dont 2 paires FAM) + 1 hors_champ."""
    return [
        # Q1 : succes_conserve (S1=1, S2=1), FAM01-a
        {
            "id": "Q1",
            "question": "q_succes_conserve",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "registre": "populaire",
            "difficulte": "facile",
            "type_question": "factuelle_simple",
            "theme_titre": "TITRE III",
            "famille_id": "FAM01",
            "article_principal": 5,
            "articles_complementaires": [],
        },
        # Q2 : gain_etage2 (S1=0 mais dans top-8 -> S2=1), FAM01-b (paire 2/2 stable_succes)
        {
            "id": "Q2",
            "question": "q_gain_etage2",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "registre": "soutenu",
            "difficulte": "moyenne",
            "type_question": "factuelle_simple",
            "theme_titre": "TITRE III",
            "famille_id": "FAM01",
            "article_principal": 5,
            "articles_complementaires": [],
        },
        # Q3 : regression_etage2 (S1=1 -> S2=0), FAM02-a
        {
            "id": "Q3",
            "question": "q_regression_etage2",
            "origine": "equipe",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "oui",
            "registre": "courant",
            "difficulte": "difficile",
            "type_question": "multi_articles",
            "theme_titre": "TITRE IV",
            "famille_id": "FAM02",
            "article_principal": 10,
            "articles_complementaires": [11, 12],
        },
        # Q4 : erreur_etage1_absent_topk (hors top-8 en S1, S2=0), FAM02-b (paire 0/2 stable_echec)
        {
            "id": "Q4",
            "question": "q_err_etage1",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "oui",
            "registre": "populaire",
            "difficulte": "difficile",
            "type_question": "multi_articles",
            "theme_titre": "TITRE IV",
            "famille_id": "FAM02",
            "article_principal": 10,
            "articles_complementaires": [11],
        },
        # Q5 : erreur_etage2_non_promu (dans top-8 en S1 au rang 7, mais S2=0)
        {
            "id": "Q5",
            "question": "q_err_etage2",
            "origine": "equipe",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "registre": "courant",
            "difficulte": "moyenne",
            "type_question": "multi_articles",
            "theme_titre": "TITRE I",
            "famille_id": None,
            "article_principal": 15,
            "articles_complementaires": [16],
        },
        # Q6 : hors_champ (doit être ignorée des métriques dans_le_champ)
        {
            "id": "Q6",
            "question": "q_hors_champ",
            "origine": "aveugle",
            "statut_champ": "hors_champ",
            "renvoi_externe": "na",
            "registre": "populaire",
            "difficulte": "facile",
            "type_question": "factuelle_simple",
            "theme_titre": "HORS_CHAMP",
            "famille_id": None,
            "article_principal": None,
            "articles_complementaires": [],
        },
    ]


class TestAnalyseErreurs(unittest.TestCase):
    """Vérifie les 5 volets d'analyse d'erreurs et la génération du graphique."""

    def _build_retrievers(self) -> tuple[_StubRetriever, _StubTwoStageRetriever]:
        # Scores du 1er étage (top_k=5, candidate_k=8)
        s1_scores = {
            "q_succes_conserve": {5: 0.9, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5},
            # art 5 est au rang 6 (dans top-8, hors top-5)
            "q_gain_etage2": {1: 0.9, 2: 0.85, 3: 0.8, 4: 0.75, 6: 0.7, 5: 0.65},
            # art 10 est au rang 1 en S1
            "q_regression_etage2": {10: 0.9, 11: 0.8, 1: 0.7, 2: 0.6, 3: 0.5},
            # art 10 absent du top-8 en S1 (9 articles mieux classés)
            "q_err_etage1": {
                1: 0.9,
                2: 0.85,
                3: 0.8,
                4: 0.75,
                6: 0.7,
                7: 0.65,
                8: 0.6,
                9: 0.55,
                12: 0.5,
            },
            # art 15 est au rang 7 en S1 (dans top-8, hors top-5)
            "q_err_etage2": {
                1: 0.9,
                2: 0.85,
                3: 0.8,
                4: 0.75,
                6: 0.7,
                7: 0.65,
                15: 0.6,
            },
        }
        # Scores du 2e étage (reranker)
        s2_scores = {
            "q_succes_conserve": {5: 0.95, 1: 0.7, 2: 0.6, 3: 0.5, 4: 0.4},
            # art 5 promu au rang 1 par le 2e étage
            "q_gain_etage2": {5: 0.92, 1: 0.7, 2: 0.6, 3: 0.5, 4: 0.4},
            # art 10 éjecté hors top-5 (seul art 11 reste)
            "q_regression_etage2": {1: 0.9, 2: 0.85, 3: 0.8, 4: 0.75, 11: 0.7},
            # art 10 toujours absent
            "q_err_etage1": {1: 0.9, 2: 0.85, 3: 0.8, 4: 0.75, 6: 0.7},
            # art 15 non promu dans le top-5
            "q_err_etage2": {1: 0.9, 2: 0.85, 3: 0.8, 4: 0.75, 6: 0.7},
        }
        stage1 = _StubRetriever("Stage1_Hybrid", s1_scores)
        stage2 = _StubTwoStageRetriever("Stage2_Reranker", stage1, s2_scores, candidate_k=8)
        return stage1, stage2

    def test_full_error_analysis_two_stage(self) -> None:
        items = _make_sample_items()
        _, stage2 = self._build_retrievers()

        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = Path(tmpdir) / "fig_erreurs.png"
            report = run_error_analysis(
                stage2,
                items,
                top_k=5,
                worst_limit=10,
                figure_path=fig_path,
                save_figure=True,
            )

            # 5 questions dans_le_champ (Q6 hors_champ exclue)
            self.assertEqual(report.n_in_scope, 5)
            self.assertAlmostEqual(report.succes5_global_pct, 40.0)
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 5_000)

            # Vérification 1er vs 2e étage : exactement 1 question dans chacune des 5 catégories
            sc = report.stage_comparison
            self.assertIsNotNone(sc)
            assert sc is not None
            self.assertEqual(sc.candidate_k, 8)
            self.assertEqual(sc.n_succes_conserves, 1)
            self.assertEqual(sc.n_gains_stage2, 1)
            self.assertEqual(sc.n_regressions_stage2, 1)
            self.assertEqual(sc.n_erreurs_stage1_absents_topk, 1)
            self.assertEqual(sc.n_erreurs_stage2_presents_topk, 1)
            self.assertAlmostEqual(sc.recall_at_k_stage1_pct, 80.0)

            # Vérification stabilité FAM : 2 paires (FAM01 = 2/2 stable_succes, FAM02 = 0/2 stable_echec)
            fam = report.family_stability
            self.assertEqual(fam.n_paires, 2)
            self.assertEqual(fam.n_stable_succes, 1)
            self.assertEqual(fam.n_instable, 0)
            self.assertEqual(fam.n_stable_echec, 1)
            self.assertAlmostEqual(fam.taux_stabilite_succes5_pct, 100.0)
            self.assertAlmostEqual(fam.taux_accord_rang1_pct, 100.0)

            # Vérification sous-groupes
            sub_map = {(r.axe, r.modalite): r for r in report.subgroups}
            self.assertEqual(sub_map[("origine", "aveugle")].n, 3)
            self.assertAlmostEqual(sub_map[("origine", "aveugle")].succes5_pct, 66.7)
            self.assertEqual(sub_map[("mono_vs_multi", "mono_article")].n, 2)
            self.assertEqual(sub_map[("mono_vs_multi", "multi_articles")].n, 3)

            # Vérification pires cas : Q1 et Q2 sont S1_Accepte_Complet -> exclus
            worst_ids = [d.id for d in report.worst_cases]
            self.assertEqual(set(worst_ids), {"Q3", "Q4", "Q5"})
            records = format_worst_cases_records(report.worst_cases)
            self.assertEqual(len(records), 3)
            self.assertIn("diagnostic_etage", records[0])

    def test_single_stage_and_instable_family(self) -> None:
        items = _make_sample_items()[:2]  # FAM01 : Q1 et Q2
        # Q1 réussit, Q2 échoue -> paire instable (1/2)
        s1_scores = {
            "q_succes_conserve": {5: 0.9, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5},
            "q_gain_etage2": {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6, 6: 0.5},
        }
        ret = _StubRetriever("MonoStage_BM25", s1_scores)
        report = run_error_analysis(ret, items, save_figure=False)
        self.assertIsNone(report.stage_comparison)
        self.assertEqual(report.family_stability.n_instable, 1)
        self.assertAlmostEqual(report.family_stability.taux_instabilite_pct, 100.0)
        self.assertAlmostEqual(report.family_stability.taux_stabilite_succes5_pct, 0.0)
        # Re-vérifie appels directs
        self.assertIsNone(compute_stage_comparison(report.diagnostics, candidate_k=15))
        self.assertEqual(compute_family_stability(report.diagnostics).n_paires, 1)
        self.assertGreater(len(compute_subgroup_scores(report.diagnostics)), 0)

    def test_load_evaluation_questions_blocks_test_dataset_by_default(self) -> None:
        with self.assertRaises(PermissionError):
            load_evaluation_questions(DEFAULT_TEST_PATH)

    def test_family_stability_warns_when_family_size_not_two(self) -> None:
        items = _make_sample_items()[:2]
        # Ajoute une 3e question dans FAM01 pour vérifier l'avertissement explicite
        extra = dict(items[0], id="Q1_EXTRA", question="q_extra_fam")
        s1_scores = {
            "q_succes_conserve": {5: 0.9, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5},
            "q_gain_etage2": {5: 0.9, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5},
            "q_extra_fam": {5: 0.9, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5},
        }
        ret = _StubRetriever("MonoStage_BM25", s1_scores)
        with self.assertWarns(UserWarning) as ctx:
            report = run_error_analysis(ret, [*items, extra], save_figure=False)
        self.assertEqual(report.family_stability.n_paires, 0)
        self.assertIn("FAM01", str(ctx.warning))


if __name__ == "__main__":
    unittest.main()
