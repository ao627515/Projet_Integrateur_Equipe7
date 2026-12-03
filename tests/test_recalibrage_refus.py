"""Tests unitaires pour src/evaluation/recalibrage_refus.py (Jalon J6)."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.common.paths import DEFAULT_TEST_PATH, DEFAULT_VALIDATION_PATH
from src.evaluation.recalibrage_refus import (
    RecalibrationCandidate,
    build_default_recalibration_grid,
    compute_stage1_features_matrix,
    format_recalibration_records,
    paired_bootstrap_refusal_delta,
    run_recalibrage_from_retrievers,
    run_recalibrage_refus_cv,
)
from src.retrieval.base import SearchResult, build_search_result
from src.retrieval.schemas import load_validation_questions_dto


class _DummyRetriever:
    """Retriever factice déterministe pour tester compute_stage1_features_matrix."""

    def __init__(self, name: str, shift: float = 0.0) -> None:
        self.name = name
        self.shift = shift
        self._nums = list(range(1, 21))

    def index(self, articles) -> None:  # pragma: no cover - no-op
        return None

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        rng = np.random.default_rng(abs(hash(question)) % (2**31))
        base = rng.uniform(0.1, 0.9, size=len(self._nums)) + self.shift
        return self._nums, np.clip(base, 0.01, 0.99)

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        nums, scores = self.score_all(question)
        return build_search_result(nums, scores, top_k=top_k)


def _make_synthetic_validation_set(
    n_in: int = 60,
    n_hc: int = 20,
    n_dt: int = 10,
    seed: int = 42,
) -> tuple[list[dict], np.ndarray]:
    """Construit un jeu synthétique mimant validation.json (avec signal séparable + bruit)."""
    rng = np.random.default_rng(seed)
    items: list[dict] = []
    feats: list[np.ndarray] = []

    for i in range(n_in):
        items.append(
            {
                "id": f"Q_IN_{i:03d}",
                "question": f"question dans le champ {i}",
                "origine": "aveugle" if i % 4 != 0 else "equipe",
                "statut_champ": "dans_le_champ",
                "strate": "dans_le_champ__sans_renvoi",
                "famille_id": None,
            }
        )
        # Scores élevés pour dans_le_champ (proche du Code)
        feats.append(rng.normal(loc=[0.85, 2.2, 2.0, 2.5, 0.8, 1.5], scale=0.35))

    for i in range(n_hc):
        items.append(
            {
                "id": f"Q_HC_{i:03d}",
                "question": f"question hors champ {i}",
                "origine": "aveugle" if i % 4 != 0 else "equipe",
                "statut_champ": "hors_champ",
                "strate": "hors_champ",
                "famille_id": None,
            }
        )
        # Scores plus bas pour hors_champ (éloigné du Code)
        feats.append(rng.normal(loc=[0.55, 0.8, 0.6, -1.2, 0.2, -1.8], scale=0.45))

    for i in range(n_dt):
        items.append(
            {
                "id": f"Q_DT_{i:03d}",
                "question": f"question doute {i}",
                "origine": "aveugle",
                "statut_champ": "doute",
                "strate": "doute",
                "famille_id": None,
            }
        )
        feats.append(rng.normal(loc=[0.70, 1.4, 1.2, 0.3, 0.4, -0.2], scale=0.40))

    return items, np.vstack(feats)


class TestRecalibrageRefus(unittest.TestCase):
    """Vérifie le recalibrage OOF sur les plis du J4, les IC 95 % et le garde-fou anti-test."""

    def test_blocks_test_dataset_guard(self) -> None:
        items, feats = _make_synthetic_validation_set()
        with self.assertRaises(PermissionError):
            run_recalibrage_refus_cv(
                feats,
                items,
                bootstrap_iterations=100,
                save_figure=False,
                source_path=DEFAULT_TEST_PATH,
            )

        dummy = _DummyRetriever("dummy")
        with self.assertRaises(PermissionError):
            run_recalibrage_from_retrievers(
                dummy,
                dummy,
                dummy,
                validation_path=DEFAULT_TEST_PATH,
                bootstrap_iterations=100,
                save_figure=False,
            )

    def test_recalibration_cv_ic95_and_figure(self) -> None:
        items, feats = _make_synthetic_validation_set()
        cands = build_default_recalibration_grid(alphas=(0.02, 0.05, 0.10))

        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = Path(tmpdir) / "fig_recalibrage.png"
            report = run_recalibrage_refus_cv(
                feats,
                items,
                candidates=cands,
                target_max_faux_refus_pct=5.0,
                n_splits=5,
                random_state=42,
                bootstrap_iterations=500,
                figure_path=fig_path,
                save_figure=True,
            )

            self.assertEqual(report.n_total, len(items))
            self.assertEqual(len(report.rows), 3)
            self.assertTrue(report.reference_label.startswith("Ref J5"))
            self.assertIn(report.selected_label, {r.label for r in report.rows})
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 5_000)

            for r in report.rows:
                self.assertEqual(r.n_dans_le_champ, 60)
                self.assertEqual(r.n_hors_champ, 20)
                self.assertEqual(r.n_doute, 10)
                self.assertIsNotNone(r.faux_refus_ic95_bas)
                self.assertIsNotNone(r.faux_refus_ic95_haut)
                assert r.faux_refus_ic95_bas is not None and r.faux_refus_ic95_haut is not None
                self.assertLessEqual(r.faux_refus_ic95_bas, r.faux_refus_pct + 1e-6)
                self.assertGreaterEqual(r.faux_refus_ic95_haut, r.faux_refus_pct - 1e-6)

                assert r.refus_hors_champ_ic95_bas is not None and r.refus_hors_champ_ic95_haut is not None
                self.assertLessEqual(r.refus_hors_champ_ic95_bas, r.refus_hors_champ_pct + 1e-6)
                self.assertGreaterEqual(r.refus_hors_champ_ic95_haut, r.refus_hors_champ_pct - 1e-6)

                self.assertIsNotNone(r.auc_roc)
                assert r.auc_roc is not None
                self.assertGreater(r.auc_roc, 0.8)

                if r.label == report.reference_label:
                    self.assertEqual(r.delta_faux_refus_vs_ref_pts, 0.0)
                    self.assertEqual(r.delta_refus_hc_vs_ref_pts, 0.0)

            # Le formatage tableau doit contenir autant de lignes que de candidats
            records = format_recalibration_records(report)
            self.assertEqual(len(records), 3)
            self.assertEqual(sum(1 for rec in records if rec["retenue"]), 1)

    def test_reproducibility_on_real_validation_j4_folds(self) -> None:
        """Vérifie la compatibilité exacte avec validation.json (189 questions) et ses plis J4."""
        val_items = load_validation_questions_dto(DEFAULT_VALIDATION_PATH)
        rng = np.random.default_rng(42)
        feats = np.vstack(
            [
                rng.normal(loc=[0.85, 2.0, 1.8, 2.2, 0.7, 1.3], scale=0.4)
                if it.statut_champ == "dans_le_champ"
                else rng.normal(loc=[0.55, 0.7, 0.5, -1.0, 0.2, -1.5], scale=0.45)
                for it in val_items
            ]
        )
        cands = [
            RecalibrationCandidate("Recalibre (alpha=0.04)", max_false_refusal_rate=0.04),
            RecalibrationCandidate("Ref J5 (alpha=0.10)", max_false_refusal_rate=0.10),
        ]
        rep1 = run_recalibrage_refus_cv(
            feats,
            val_items,
            candidates=cands,
            bootstrap_iterations=300,
            save_figure=False,
            source_path=DEFAULT_VALIDATION_PATH,
        )
        rep2 = run_recalibrage_refus_cv(
            feats,
            val_items,
            candidates=cands,
            bootstrap_iterations=300,
            save_figure=False,
            source_path=DEFAULT_VALIDATION_PATH,
        )
        self.assertEqual(rep1.n_total, 189)
        self.assertEqual(
            [replace(r, duree_ms=0.0) for r in rep1.rows],
            [replace(r, duree_ms=0.0) for r in rep2.rows],
        )
        self.assertEqual(rep1.oof_decisions_by_label, rep2.oof_decisions_by_label)

    def test_compute_features_matrix_and_paired_delta(self) -> None:
        items, _ = _make_synthetic_validation_set(n_in=10, n_hc=5, n_dt=2)
        d_ret = _DummyRetriever("dense", shift=0.1)
        b_ret = _DummyRetriever("bm25", shift=0.0)
        r_ret = _DummyRetriever("rerank", shift=0.05)
        mat = compute_stage1_features_matrix(items, d_ret, b_ret, r_ret)
        self.assertEqual(mat.shape, (len(items), 6))

        ref_act = ["refuser_hors_champ"] * 2 + ["repondre"] * (len(items) - 2)
        cand_act = ["repondre"] * len(items)
        delta = paired_bootstrap_refusal_delta(
            items,
            cand_act,
            ref_act,
            n_iterations=300,
            random_state=42,
        )
        # 2 faux refus en moins sur 10 dans_le_champ -> -20.0 pts
        self.assertAlmostEqual(delta["delta_faux_refus_pts"], -20.0)


if __name__ == "__main__":
    unittest.main()
