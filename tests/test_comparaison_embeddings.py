"""Tests unitaires hors-ligne pour la comparaison des modèles de plongements."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_comparaison_embeddings import main as cli_main
from src.common.paths import DEFAULT_TEST_PATH
from src.retrieval.base import SearchResult, build_search_result
from src.retrieval.comparaison_embeddings import (
    MODEL_CARDS,
    BenchmarkCandidate,
    EmbeddingBenchmarkConfig,
    bootstrap_paired_delta,
    build_default_benchmark_candidates,
    run_embedding_benchmark,
)


class _FakeRetriever:
    """Moteur simulé conforme au contrat BaseRetriever pour tests 100 % hors-ligne."""

    def __init__(self, name: str, mapping: dict[str, list[int]], default_order: list[int]) -> None:
        self.name = name
        self._mapping = mapping
        self._default_order = default_order
        self._art_nums: list[int] = []

    @property
    def active_device(self) -> str:
        return "cpu"

    def index(self, articles: Sequence[Any]) -> None:
        self._art_nums = [int(a["numero"] if isinstance(a, dict) else a.numero) for a in articles]

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        preferred = self._mapping.get(question.strip(), self._default_order)
        scores = [0.0 for _ in self._art_nums]
        for rank, num in enumerate(preferred):
            if num in self._art_nums:
                scores[self._art_nums.index(num)] = float(len(preferred) - rank)
        return build_search_result(self._art_nums, scores, top_k=top_k)


def _sample_articles() -> list[dict[str, Any]]:
    return [
        {
            "numero": i,
            "titre": f"Article {i}",
            "chapitre": "Chapitre I",
            "section": "Section 1",
            "texte": f"Disposition officielle numéro {i} du Code du travail.",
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
            "famille_id": "F1",
            "article_principal": 1,
            "articles_complementaires": [],
        },
        {
            "id": "Q2",
            "question": "Question deux",
            "origine": "aveugle",
            "statut_champ": "dans_le_champ",
            "renvoi_externe": "non",
            "strate": "S1",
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
            "famille_id": "F5",
            "article_principal": 5,
            "articles_complementaires": [],
        },
        {
            "id": "Q6",
            "question": "Question hors champ 1",
            "origine": "aveugle",
            "statut_champ": "hors_champ",
            "renvoi_externe": "na",
            "strate": "HC",
            "famille_id": "F6",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "Q7",
            "question": "Question hors champ 2",
            "origine": "aveugle",
            "statut_champ": "hors_champ",
            "renvoi_externe": "na",
            "strate": "HC",
            "famille_id": "F7",
            "article_principal": None,
            "articles_complementaires": [],
        },
    ]


class TestComparaisonEmbeddings(unittest.TestCase):
    """Vérifie l'isolation test.json, les fiches de licence, le bootstrap, la CLI et les sorties."""

    def test_rejects_test_dataset_path(self) -> None:
        cfg = EmbeddingBenchmarkConfig(validation_path=DEFAULT_TEST_PATH)
        with self.assertRaises(PermissionError):
            run_embedding_benchmark(cfg, candidates=[], write_outputs=False)

    def test_invalid_config_rejects_missing_files_and_bad_iterations(self) -> None:
        with self.assertRaises(ValueError):
            run_embedding_benchmark(EmbeddingBenchmarkConfig(bootstrap_iterations=0), candidates=[], write_outputs=False)
        with self.assertRaises(FileNotFoundError):
            run_embedding_benchmark(
                EmbeddingBenchmarkConfig(corpus_path=Path("inexistant_corpus.json")),
                candidates=[],
                write_outputs=False,
            )

    def test_unknown_system_id_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_default_benchmark_candidates(selected_systems=["systeme_inexistant"])

    def test_cli_list_systems_and_validation_errors(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc_list = cli_main(["--list-systems"])
            rc_boot = cli_main(["--bootstrap-iterations", "0"])
            rc_sys = cli_main(["--systems", "inconnu"])
            rc_dev = cli_main(["--device", "invalide"])
        self.assertEqual(rc_list, 0)
        self.assertIn("bm25_enrichi", out.getvalue())
        self.assertEqual(rc_boot, 2)
        self.assertEqual(rc_sys, 2)
        self.assertEqual(rc_dev, 2)
        self.assertIn("Erreur d'argument", err.getvalue())

    def test_model_cards_licenses_and_commercial_flags(self) -> None:
        self.assertTrue(MODEL_CARDS["emb_minilm"].usage_commercial)
        self.assertEqual(MODEL_CARDS["emb_minilm"].licence, "Apache-2.0")
        self.assertTrue(MODEL_CARDS["emb_mpnet"].usage_commercial)
        self.assertTrue(MODEL_CARDS["emb_e5_small"].usage_commercial)
        self.assertEqual(MODEL_CARDS["emb_e5_small"].licence, "MIT")
        self.assertTrue(MODEL_CARDS["emb_e5_large"].usage_commercial)
        self.assertEqual(MODEL_CARDS["emb_e5_large"].licence, "MIT")
        self.assertFalse(MODEL_CARDS["hybride_e5_jina"].usage_commercial)
        self.assertIn("CC-BY-NC", MODEL_CARDS["hybride_e5_jina"].licence)
        for sid, card in MODEL_CARDS.items():
            self.assertTrue(card.donnees_entrainement, msg=f"donnees_entrainement manquant pour {sid}")
            self.assertTrue(card.parametres, msg=f"parametres manquant pour {sid}")
            self.assertTrue(card.version_legere, msg=f"version_legere manquant pour {sid}")
            self.assertTrue(card.model_card_url, msg=f"model_card_url manquant pour {sid}")

    def test_bootstrap_paired_delta_deterministic(self) -> None:
        items = _sample_validation()
        ref_scores = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
        sys_scores = {0: (1.0, 1.0), 1: (1.0, 1.0), 2: (1.0, 1.0)}
        d1 = bootstrap_paired_delta(sys_scores, ref_scores, items, n_iterations=500, seed=42)
        d2 = bootstrap_paired_delta(sys_scores, ref_scores, items, n_iterations=500, seed=42)
        self.assertEqual(d1, d2)
        self.assertAlmostEqual(d1["ecart_pts"], 100.0, places=1)
        self.assertTrue(d1["gain_etabli"])
        self.assertFalse(d1["perte_etablie"])
        self.assertEqual(d1["statut"], "gain_etabli")

        loss = bootstrap_paired_delta(ref_scores, sys_scores, items, n_iterations=500, seed=42)
        self.assertAlmostEqual(loss["ecart_pts"], -100.0, places=1)
        self.assertFalse(loss["gain_etabli"])
        self.assertTrue(loss["perte_etablie"])
        self.assertEqual(loss["statut"], "perte_etablie")

        mixed_a = {0: (1.0, 1.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
        mixed_b = {0: (0.0, 0.0), 1: (1.0, 1.0), 2: (0.0, 0.0)}
        neutral = bootstrap_paired_delta(mixed_a, mixed_b, items, n_iterations=500, seed=42)
        self.assertFalse(neutral["gain_etabli"])
        self.assertFalse(neutral["perte_etablie"])
        self.assertEqual(neutral["statut"], "non_etabli")

    def test_run_embedding_benchmark_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "articles.json"
            val_path = root / "validation.json"
            csv_path = root / "out.csv"
            json_path = root / "out.json"
            md_path = root / "out.md"

            corpus_path.write_text(json.dumps(_sample_articles()), encoding="utf-8")
            val_path.write_text(json.dumps(_sample_validation()), encoding="utf-8")

            bm25_fake = _FakeRetriever("bm25", mapping={"Question un": [1]}, default_order=[6])
            minilm_fake = _FakeRetriever(
                "minilm",
                mapping={
                    "Question un": [1],
                    "Question deux": [2],
                    "Question trois": [3],
                    "Question quatre": [4],
                    "Question cinq": [5],
                },
                default_order=[1],
            )
            candidates = [
                BenchmarkCandidate(card=MODEL_CARDS["bm25_enrichi"], retriever=bm25_fake),
                BenchmarkCandidate(card=MODEL_CARDS["emb_minilm"], retriever=minilm_fake),
            ]
            cfg = EmbeddingBenchmarkConfig(
                corpus_path=corpus_path,
                validation_path=val_path,
                cache_dir=root / "empty_cache",
                output_csv_path=csv_path,
                output_json_path=json_path,
                output_md_path=md_path,
                n_splits=2,
                top_k=1,
                bootstrap_iterations=200,
            )
            events: list[tuple[int, str, str]] = []
            payload = run_embedding_benchmark(
                cfg,
                candidates=candidates,
                write_outputs=True,
                progress_callback=lambda step, total, sid, phase, _: events.append((step, sid, phase)),
            )

            self.assertEqual(len(payload["results"]), 2)
            self.assertEqual(len(events), 4)
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["system_id"], "bm25_enrichi")
            self.assertEqual(rows[1]["system_id"], "emb_minilm")
            self.assertGreater(float(rows[1]["succes5_aveugle"]), float(rows[0]["succes5_aveugle"]))

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Comparaison des modèles de plongements pré-entraînés contre BM25", md_text)
            self.assertIn("Fiches détaillées par modèle (critères de l'Annexe A)", md_text)
            self.assertIn("https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", md_text)
            self.assertIn("Données d'entraînement", md_text)
            self.assertIn("Version plus légère / alternative", md_text)
            self.assertIn("camembert-base", md_text)
            self.assertNotIn("§", md_text)
            self.assertNotIn("§", csv_path.read_text(encoding="utf-8"))
            self.assertNotIn("§", json_path.read_text(encoding="utf-8"))

    def test_report_shows_perte_etablie_and_chaine_complete_vs_hybride(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "articles.json"
            val_path = root / "validation.json"
            csv_path = root / "out.csv"
            json_path = root / "out.json"
            md_path = root / "out.md"

            corpus_path.write_text(json.dumps(_sample_articles()), encoding="utf-8")
            val_path.write_text(json.dumps(_sample_validation()), encoding="utf-8")

            brut_fake = _FakeRetriever("brut", mapping={}, default_order=[6])
            bm25_fake = _FakeRetriever(
                "bm25",
                mapping={"Question un": [1], "Question deux": [2], "Question trois": [3]},
                default_order=[6],
            )
            hyb_fake = _FakeRetriever(
                "hyb",
                mapping={"Question un": [1], "Question deux": [2]},
                default_order=[6],
            )
            jina_fake = _FakeRetriever(
                "jina",
                mapping={
                    "Question un": [1],
                    "Question deux": [2],
                    "Question trois": [3],
                    "Question quatre": [4],
                    "Question cinq": [5],
                },
                default_order=[6],
            )
            candidates = [
                BenchmarkCandidate(card=MODEL_CARDS["bm25_brut"], retriever=brut_fake),
                BenchmarkCandidate(card=MODEL_CARDS["bm25_enrichi"], retriever=bm25_fake),
                BenchmarkCandidate(card=MODEL_CARDS["hybride_e5_large"], retriever=hyb_fake),
                BenchmarkCandidate(card=MODEL_CARDS["hybride_e5_jina"], retriever=jina_fake),
            ]
            cfg = EmbeddingBenchmarkConfig(
                corpus_path=corpus_path,
                validation_path=val_path,
                cache_dir=root / "empty_cache",
                output_csv_path=csv_path,
                output_json_path=json_path,
                output_md_path=md_path,
                n_splits=2,
                top_k=1,
                bootstrap_iterations=200,
            )
            payload = run_embedding_benchmark(cfg, candidates=candidates, write_outputs=True)

            by_id = {r["system_id"]: r for r in payload["results"]}
            self.assertTrue(by_id["bm25_brut"]["perte_bm25_s5_etablie"])
            self.assertIn("chaine_complete_vs_hybride", payload["comparaisons_cles"])
            comp = payload["comparaisons_cles"]["chaine_complete_vs_hybride"]
            self.assertAlmostEqual(comp["succes5_aveugle"]["ecart_pts"], 33.3, places=1)
            self.assertAlmostEqual(by_id["hybride_e5_jina"]["delta_hybride_e5_s5"], 33.3, places=1)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("(perte établie)", md_text)
            self.assertIn("Chaîne complète – Hybride sans Cross-Encoder", md_text)
            self.assertNotIn("§", md_text)

    def test_custom_references_and_key_comparisons_are_configurable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "articles.json"
            val_path = root / "validation.json"
            csv_path = root / "out.csv"
            json_path = root / "out.json"
            md_path = root / "out.md"

            corpus_path.write_text(json.dumps(_sample_articles()), encoding="utf-8")
            val_path.write_text(json.dumps(_sample_validation()), encoding="utf-8")

            brut_fake = _FakeRetriever("brut", mapping={"Question un": [1]}, default_order=[6])
            minilm_fake = _FakeRetriever(
                "minilm",
                mapping={"Question un": [1], "Question deux": [2], "Question trois": [3]},
                default_order=[6],
            )
            candidates = [
                BenchmarkCandidate(card=MODEL_CARDS["bm25_brut"], retriever=brut_fake),
                BenchmarkCandidate(card=MODEL_CARDS["emb_minilm"], retriever=minilm_fake),
            ]
            cfg = EmbeddingBenchmarkConfig(
                corpus_path=corpus_path,
                validation_path=val_path,
                cache_dir=root / "empty_cache",
                output_csv_path=csv_path,
                output_json_path=json_path,
                output_md_path=md_path,
                n_splits=2,
                top_k=1,
                bootstrap_iterations=200,
                reference_lexical_id="bm25_brut",
                key_comparisons=(("custom_cmp", "Comparaison personnalisée MiniLM vs Brut", "emb_minilm", "bm25_brut"),),
                gpu_steady_state_warmup=False,
            )
            payload = run_embedding_benchmark(cfg, candidates=candidates, write_outputs=True)
            self.assertEqual(payload["metadata"]["reference_lexicale"], "bm25_brut")
            self.assertIn("custom_cmp", payload["comparaisons_cles"])
            self.assertEqual(
                payload["comparaisons_cles"]["custom_cmp"]["label"],
                "Comparaison personnalisée MiniLM vs Brut",
            )
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Comparaison personnalisée MiniLM vs Brut", md_text)
            self.assertIn("| Ref 2 : BM25 brut |", md_text)
            self.assertIn("| Référence |", md_text)


if __name__ == "__main__":
    unittest.main()
