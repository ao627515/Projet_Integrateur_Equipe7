"""Tests unitaires hors-ligne pour le module d'affinage progressif (Tâche A3)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_affinage import main as cli_main
from src.common.paths import DEFAULT_TEST_PATH
from src.retrieval.affinage import (
    ALL_REGIMES,
    AffinageConfig,
    EpochMetrics,
    FoldRunOutput,
    ResidualProjectionHead,
    build_training_pairs,
    compute_mnrl_loss,
    configure_trainable_parameters,
    format_e5_prefixes,
    run_affinage_experiment,
    verify_no_family_leakage,
)
from src.retrieval.evaluation import get_validation_folds


class _FakeTransformerBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _FakeEncoderBackbone(nn.Module):
    def __init__(self, dim: int = 8, n_layers: int = 4) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_FakeTransformerBlock(dim) for _ in range(n_layers)])


class _FakeSentenceEncoder(nn.Module):
    def __init__(self, dim: int = 8, n_layers: int = 4) -> None:
        super().__init__()
        self.encoder = _FakeEncoderBackbone(dim=dim, n_layers=n_layers)
        self.pooler = nn.Linear(dim, dim)


def _sample_articles() -> list[dict[str, Any]]:
    return [
        {
            "numero": i,
            "titre": f"Article {i}",
            "chapitre": "Chapitre I",
            "section": "Section 1",
            "texte": f"Disposition légale numéro {i} sur le contrat de travail.",
            "source_pdf": "code.pdf",
            "pages_pdf": [str(i)],
        }
        for i in range(1, 7)
    ]


def _sample_validation() -> list[dict[str, Any]]:
    return [
        {
            "id": "Q1",
            "question": "Question un",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
            "type_question": "factuelle_simple",
            "registre": "courant",
            "famille_id": "F1",
            "article_principal": 1,
            "articles_complementaires": [2],
        },
        {
            "id": "Q2",
            "question": "Question deux",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
            "type_question": "multi_articles",
            "registre": "soutenu",
            "famille_id": "F2",
            "article_principal": 2,
            "articles_complementaires": [],
        },
        {
            "id": "Q3",
            "question": "Question trois",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
            "type_question": "factuelle_simple",
            "registre": "courant",
            "famille_id": "F3",
            "article_principal": 3,
            "articles_complementaires": [],
        },
        {
            "id": "Q4",
            "question": "Question quatre",
            "origine": "equipe",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
            "type_question": "factuelle_simple",
            "registre": "courant",
            "famille_id": "F4",
            "article_principal": 4,
            "articles_complementaires": [],
        },
        {
            "id": "Q5",
            "question": "Question cinq",
            "origine": "equipe",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
            "type_question": "multi_articles",
            "registre": "populaire",
            "famille_id": "F5",
            "article_principal": 5,
            "articles_complementaires": [],
        },
        {
            "id": "Q6",
            "question": "Question hors champ",
            "origine": "aveugle",
            "statut_champ": "hors_champ",
            "renvoi_externe": "na",
            "strate": "HC",
            "type_question": "hors_champ",
            "registre": "courant",
            "famille_id": "F6",
            "article_principal": None,
            "articles_complementaires": [],
        },
    ]


class TestAffinage(unittest.TestCase):
    """Vérifie le protocole scientifique A3 sans téléchargement ni GPU."""

    def test_rejects_test_dataset_and_invalid_cli_args(self) -> None:
        cfg = AffinageConfig(validation_path=DEFAULT_TEST_PATH)
        with self.assertRaises(PermissionError):
            run_affinage_experiment(cfg, write_outputs=False)

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli_main(["--epochs", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("Erreur", err.getvalue())

    def test_verify_no_family_leakage_catches_overlap_and_validates_cv_folds(self) -> None:
        items = _sample_validation()
        folds = get_validation_folds(items, n_splits=2, random_state=42)
        for tr, va in folds:
            verify_no_family_leakage(items, tr, va)

        leaking_items = list(items)
        leaking_items[1] = {**items[1], "famille_id": "F1"}
        with self.assertRaises(ValueError):
            verify_no_family_leakage(leaking_items, [0], [1])

    def test_e5_prefixes_and_training_pairs_construction(self) -> None:
        self.assertEqual(format_e5_prefixes("intfloat/multilingual-e5-small"), ("query: ", "passage: "))
        self.assertEqual(
            format_e5_prefixes("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            ("", ""),
        )

        articles_by_num = {a["numero"]: a for a in _sample_articles()}
        items = _sample_validation()
        pairs_e5 = build_training_pairs(
            items, range(len(items)), articles_by_num, "intfloat/multilingual-e5-small", include_complementary=False
        )
        self.assertEqual(len(pairs_e5), 5)  # exclut Q6 hors_champ
        self.assertTrue(all(q.startswith("query: ") and p.startswith("passage: ") for q, p in pairs_e5))

        pairs_comp = build_training_pairs(
            items, range(len(items)), articles_by_num, "MiniLM", include_complementary=True
        )
        self.assertEqual(len(pairs_comp), 6)  # Q1 ajoute son article complémentaire 2
        self.assertFalse(any(q.startswith("query: ") for q, _ in pairs_comp))

    def test_transfer_regimes_parameter_freezing_and_residual_head(self) -> None:
        head = ResidualProjectionHead(embedding_dim=8, dropout=0.0)
        x = torch.tensor([[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        out = head(x)
        expected = x / x.norm(dim=-1, keepdim=True)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

        model_e0 = _FakeSentenceEncoder(dim=8, n_layers=4)
        tr0, tot0 = configure_trainable_parameters(model_e0, "E0_gele")
        self.assertEqual(tr0, 0)
        self.assertGreater(tot0, 0)

        model_e1 = _FakeSentenceEncoder(dim=8, n_layers=4)
        tr1, tot1 = configure_trainable_parameters(model_e1, "E1_tete_legere", head=head)
        head_params = sum(p.numel() for p in head.parameters())
        self.assertEqual(tr1, head_params)
        self.assertEqual(tot1, tot0 + head_params)
        self.assertFalse(any(p.requires_grad for p in model_e1.parameters()))

        model_e2 = _FakeSentenceEncoder(dim=8, n_layers=4)
        tr2, _ = configure_trainable_parameters(model_e2, "E2_partiel", partial_unfreeze_layers=2)
        self.assertFalse(any(p.requires_grad for p in model_e2.encoder.layer[0].parameters()))
        self.assertFalse(any(p.requires_grad for p in model_e2.encoder.layer[1].parameters()))
        self.assertTrue(all(p.requires_grad for p in model_e2.encoder.layer[2].parameters()))
        self.assertTrue(all(p.requires_grad for p in model_e2.encoder.layer[3].parameters()))
        self.assertGreater(tr2, 0)

        model_e3 = _FakeSentenceEncoder(dim=8, n_layers=4)
        tr3, tot3 = configure_trainable_parameters(model_e3, "E3_complet")
        self.assertEqual(tr3, tot3)

    def test_mnrl_loss_computes_finite_gradients(self) -> None:
        q = torch.randn(4, 16, requires_grad=True)
        p = torch.randn(4, 16, requires_grad=True)
        loss = compute_mnrl_loss(q, p)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(p.grad)

    def test_run_affinage_experiment_end_to_end_with_mock_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "articles.json"
            val_path = root / "validation.json"
            csv_path = root / "affinage.csv"
            json_path = root / "affinage.json"
            md_path = root / "affinage.md"
            fig_path = root / "figures" / "courbes.png"

            corpus_path.write_text(json.dumps(_sample_articles()), encoding="utf-8")
            val_path.write_text(json.dumps(_sample_validation()), encoding="utf-8")

            def _fake_runner(
                regime: str,
                fold_idx: int,
                train_idx: np.ndarray,
                val_idx: np.ndarray,
                articles: Sequence[Any],
                items: Sequence[Any],
                cfg: AffinageConfig,
                deadline_ts: float,
            ) -> FoldRunOutput:
                epochs_out: list[EpochMetrics] = []
                oof: dict[int, tuple[float, float]] = {}
                for i in val_idx:
                    if items[int(i)].statut_champ == "dans_le_champ":
                        # E2 gagne légèrement, E3 surapprend et baisse
                        s5 = 1.0 if (regime in ("E0_gele", "E1_tete_legere", "E2_partiel") and int(i) == 0) else 0.0
                        if regime == "E2_partiel" and int(i) in (0, 1):
                            s5 = 1.0
                        oof[int(i)] = (s5, s5)

                max_ep = 0 if regime == "E0_gele" else 2
                for ep in range(0, max_ep + 1):
                    tr_loss = None if ep == 0 else max(0.2, 1.5 - 0.5 * ep)
                    va_loss = 1.4 if ep == 0 else (1.2 if regime != "E3_complet" else 1.2 + 0.3 * ep)
                    epochs_out.append(
                        EpochMetrics(
                            regime=regime,
                            fold=fold_idx,
                            epoch=ep,
                            train_loss=tr_loss,
                            val_loss=va_loss,
                            train_succes5=40.0 + 25.0 * ep,
                            val_succes5_aveugle=66.7 if regime == "E2_partiel" else 33.3,
                            val_rappel5_aveugle=66.7 if regime == "E2_partiel" else 33.3,
                            val_succes5_global=60.0 if regime == "E2_partiel" else 30.0,
                            epoch_time_s=0.1,
                            is_best=(ep == (1 if regime != "E0_gele" else 0)),
                        )
                    )
                trainable = {"E0_gele": 0, "E1_tete_legere": 147_840, "E2_partiel": 14_000_000, "E3_complet": 118_000_000}[regime]
                return FoldRunOutput(
                    epoch_history=epochs_out,
                    oof_scores=oof,
                    latencies_ms=[4.2] * max(1, len(oof)),
                    train_time_s=0.0 if regime == "E0_gele" else 1.5,
                    best_epoch=0 if regime == "E0_gele" else 1,
                    trainable_params=trainable,
                    total_params=118_000_000,
                    early_stopped=(regime == "E3_complet"),
                    budget_exceeded=False,
                    device_used="cpu",
                )

            cfg = AffinageConfig(
                corpus_path=corpus_path,
                validation_path=val_path,
                benchmark_json_path=root / "absent.json",
                output_csv_path=csv_path,
                output_json_path=json_path,
                output_md_path=md_path,
                output_fig_path=fig_path,
                checkpoints_dir=root / "ckpts",
                n_splits=2,
                top_k=1,
                epochs=2,
                bootstrap_iterations=200,
                save_checkpoints=False,
            )
            payload = run_affinage_experiment(cfg, fold_runner=_fake_runner, write_outputs=True)

            self.assertEqual(len(payload["summaries"]), len(ALL_REGIMES))
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 1000)

            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["regime"] for r in rows], list(ALL_REGIMES))

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("E0_gele", md_text)
            self.assertIn("E3_complet", md_text)
            self.assertIn("Surveillance du surapprentissage", md_text)
            self.assertIn("MultipleNegativesRankingLoss", md_text)

            by_reg = {s["regime"]: s for s in payload["summaries"]}
            self.assertIn("type_question", by_reg["E2_partiel"]["stratified_breakdown"])
            self.assertIn("registre", by_reg["E2_partiel"]["stratified_breakdown"])


if __name__ == "__main__":
    unittest.main()
