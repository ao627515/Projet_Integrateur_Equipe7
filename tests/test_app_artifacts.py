"""Tests unitaires hors-ligne pour config, artefacts sans pickle et build_index."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.app import (
    FEATURE_NAMES_BY_SCHEMA,
    JsonStage1Scorer,
    ProfileConfig,
    PrototypeConfig,
    build_prototype_artifacts,
    explain_stage1_model,
    load_articles_index,
    load_model_card,
    load_prototype_config,
    save_articles_index,
)
from src.app.build_index import main as build_index_main
from src.common.paths import DEFAULT_ARTICLES_INDEX_PATH, DEFAULT_PROTOTYPE_CONFIG_PATH
from src.generation import SYSTEM_PROMPT_VERSION
from src.retrieval.embeddings import l2_normalize
from src.retrieval.semantic import SemanticRetriever


class _FakeEmbeddingBackend:
    """Encodeur déterministe hors ligne basé sur des mots-clés juridiques simples."""

    def __init__(self, model_name: str = "fake/embedding-model") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def active_device(self) -> str:
        return "cpu"

    def _encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array(
            [
                float(lower.count("essai") + lower.count("renouvel")),
                float(lower.count("conge") + lower.count("salaire")),
                float(lower.count("licenciement") + lower.count("preavis")),
                1.0,
            ],
            dtype=np.float32,
        )
        return vec

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return l2_normalize(np.vstack([self._encode_one(t) for t in texts]))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return l2_normalize(np.vstack([self._encode_one(t) for t in texts]))


class _FakeRerankerBackend:
    """Reclasseur déterministe hors ligne sans dépendance ONNX."""

    def __init__(self, model_name: str = "fake/reranker-model") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def active_device(self) -> str:
        return "cpu"

    def score_pairs(self, query: str, documents: Sequence[str]) -> np.ndarray:
        q_tokens = {tok for tok in query.lower().split() if len(tok) > 3}
        scores = []
        for doc in documents:
            d_tokens = set(doc.lower().split())
            overlap = len(q_tokens & d_tokens)
            scores.append(min(0.95, 0.15 + 0.25 * overlap))
        return np.asarray(scores, dtype=np.float32)


def _sample_corpus_and_validation() -> tuple[list[dict], list[dict]]:
    corpus = [
        {
            "numero": 48,
            "titre": "TITRE II",
            "chapitre": "CHAPITRE 1",
            "section": "Section 1 : Période d'essai",
            "texte": "La période d'essai permet d'évaluer le salarié avant engagement définitif.",
            "source_pdf": "doc.pdf",
            "pages_pdf": ["p. 12"],
        },
        {
            "numero": 49,
            "titre": "TITRE II",
            "chapitre": "CHAPITRE 1",
            "section": "Section 1 : Période d'essai",
            "texte": "Le contrat à l'essai peut être renouvelé une seule fois par écrit.",
            "source_pdf": "doc.pdf",
            "pages_pdf": ["p. 12"],
        },
        {
            "numero": 120,
            "titre": "TITRE III",
            "chapitre": "CHAPITRE 2",
            "section": "Section 2 : Congés",
            "texte": "Le salarié acquiert un congé payé annuel rémunéré sur son salaire moyen.",
            "source_pdf": "doc.pdf",
            "pages_pdf": ["p. 30"],
        },
        {
            "numero": 150,
            "titre": "TITRE IV",
            "chapitre": "CHAPITRE 1",
            "section": "Section 1 : Rupture",
            "texte": "Tout licenciement donne droit au respect d'un délai de préavis légal.",
            "source_pdf": "doc.pdf",
            "pages_pdf": ["p. 40"],
        },
    ]
    validation = [
        {
            "id": "V01",
            "question": "Combien de fois peut-on renouveler une période d'essai ?",
            "statut_champ": "dans_le_champ",
            "origine": "aveugle",
            "strate": "essai",
            "famille_id": "F1",
            "renvoi_externe": "non",
            "article_principal": 49,
            "articles_complementaires": [48],
        },
        {
            "id": "V02",
            "question": "Comment est rémunéré le congé payé annuel du salarié ?",
            "statut_champ": "dans_le_champ",
            "origine": "equipe",
            "strate": "conge",
            "famille_id": "F2",
            "renvoi_externe": "non",
            "article_principal": 120,
            "articles_complementaires": [],
        },
        {
            "id": "V03",
            "question": "Un licenciement ouvre-t-il droit à un préavis légal ?",
            "statut_champ": "dans_le_champ",
            "origine": "aveugle",
            "strate": "rupture",
            "famille_id": "F3",
            "renvoi_externe": "non",
            "article_principal": 150,
            "articles_complementaires": [],
        },
        {
            "id": "V04",
            "question": "Le renouvellement de l'essai doit-il être rédigé par écrit ?",
            "statut_champ": "dans_le_champ",
            "origine": "equipe",
            "strate": "essai",
            "famille_id": "F4",
            "renvoi_externe": "non",
            "article_principal": 49,
            "articles_complementaires": [],
        },
        {
            "id": "V05",
            "question": "Comment obtenir un titre foncier immobilier chez le notaire ?",
            "statut_champ": "hors_champ",
            "origine": "equipe",
            "strate": "hc",
            "famille_id": "F5",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "V06",
            "question": "Quel est le taux d'imposition des bénéfices commerciaux agricoles ?",
            "statut_champ": "hors_champ",
            "origine": "aveugle",
            "strate": "hc",
            "famille_id": "F6",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "V07",
            "question": "Quelle procédure suivre pour immatriculer un véhicule importé ?",
            "statut_champ": "hors_champ",
            "origine": "equipe",
            "strate": "hc",
            "famille_id": "F7",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "V08",
            "question": "Quelles règles douanières pour exporter des produits artisanaux ?",
            "statut_champ": "hors_champ",
            "origine": "aveugle",
            "strate": "hc",
            "famille_id": "F8",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "V09",
            "question": "Mon employeur ne me donne plus de nouvelles depuis trois jours, que faire ?",
            "statut_champ": "doute",
            "origine": "equipe",
            "strate": "doute",
            "famille_id": "F9",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
        {
            "id": "V10",
            "question": "On m'a demandé de signer un papier flou sans explication.",
            "statut_champ": "doute",
            "origine": "aveugle",
            "strate": "doute",
            "famille_id": "F10",
            "renvoi_externe": "non",
            "article_principal": None,
            "articles_complementaires": [],
        },
    ]
    return corpus, validation


class AppArtifactsTests(unittest.TestCase):
    """Vérifie la config pilotée par profils, la sérialisation sans pickle et build_index."""

    def test_load_prototype_config_and_validation_errors(self) -> None:
        cfg = load_prototype_config(DEFAULT_PROTOTYPE_CONFIG_PATH)
        self.assertIn(cfg.default_profile, cfg.profiles)
        self.assertIn("standard", cfg.profiles)
        self.assertIn("light", cfg.profiles)
        active_name, active_prof = cfg.get_profile()
        self.assertEqual(active_name, cfg.default_profile)
        self.assertIsInstance(active_prof, ProfileConfig)

        with self.assertRaises(ValueError) as ctx:
            cfg.get_profile("profil_inexistant")
        self.assertIn("Profils disponibles", str(ctx.exception))

        with self.assertRaises(ValidationError):
            ProfileConfig(retrieval_mode="bm25_only", use_reranker=True, reranker_model="m")
        with self.assertRaises(ValidationError):
            ProfileConfig(retrieval_mode="hybrid_dense", embedding_model="  ")

    def test_json_stage1_scorer_sklearn_parity_across_all_schemas(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            for schema, names in FEATURE_NAMES_BY_SCHEMA.items():
                n_feats = len(names)
                x_mat = rng.normal(loc=0.0, scale=0.8, size=(24, n_feats))
                y_vec = np.array([0] * 12 + [1] * 12, dtype=int)
                x_mat[:12] -= 2.0
                x_mat[12:] += 2.5

                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
                    ]
                )
                pipe.fit(x_mat, y_vec)

                scorer = JsonStage1Scorer.from_sklearn_pipeline(
                    pipe,
                    feature_schema=schema,
                    tau_doute=0.35,
                    tau_refus=0.72,
                    max_false_refusal_rate=0.05,
                    c_reg=1.0,
                    profile_name="test",
                    corpus_sha256="c_sha",
                    validation_sha256="v_sha",
                )
                out_path = Path(tmp) / f"stage1_{schema}.json"
                scorer.save(out_path)
                reloaded = JsonStage1Scorer.load(out_path)

                sklearn_probs = pipe.predict_proba(x_mat)[:, 1]
                for row, expected_p in zip(x_mat, sklearn_probs):
                    self.assertLess(abs(reloaded.predict_proba(row) - float(expected_p)), 1e-12)

                dec_low = reloaded.decide(x_mat[int(np.argmin(sklearn_probs))])
                dec_high = reloaded.decide(x_mat[int(np.argmax(sklearn_probs))])
                self.assertEqual(dec_low.action, "repondre")
                self.assertEqual(dec_high.action, "refuser_hors_champ")

    def test_articles_index_npz_roundtrip_without_pickle_and_semantic_parity(self) -> None:
        corpus, _ = _sample_corpus_and_validation()
        backend = _FakeEmbeddingBackend("fake/emb")
        ret_live = SemanticRetriever("live", backend=backend)
        ret_live.index(corpus)
        art_nums, doc_matrix = ret_live.export_embeddings()

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "articles_index.npz"
            save_articles_index(
                npz_path,
                art_nums=art_nums,
                doc_matrix=doc_matrix,
                embedding_model="fake/emb",
                corpus_sha256="sha123",
            )
            artifact = load_articles_index(npz_path)

        ret_loaded = SemanticRetriever("loaded", backend=backend)
        ret_loaded.load_precomputed_embeddings(artifact.art_nums, artifact.doc_matrix)

        q = "renouvellement période d'essai salarié"
        nums_live, sc_live = ret_live.score_all(q)
        nums_loaded, sc_loaded = ret_loaded.score_all(q)
        self.assertEqual(nums_live, nums_loaded)
        self.assertTrue(np.allclose(sc_live, sc_loaded, atol=1e-6))

    def test_build_prototype_artifacts_reconfigures_cleanly_across_modes(self) -> None:
        corpus, validation = _sample_corpus_and_validation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.json"
            val_path = root / "validation.json"
            cfg_path = root / "prototype_config.json"
            corpus_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
            val_path.write_text(json.dumps(validation, ensure_ascii=False), encoding="utf-8")

            cfg_dict = PrototypeConfig(
                default_profile="hybride_sans_rerank",
                profiles={
                    "lexical": ProfileConfig(retrieval_mode="bm25_only"),
                    "hybride_sans_rerank": ProfileConfig(
                        retrieval_mode="hybrid_dense",
                        embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                        use_reranker=False,
                    ),
                    "hybride_avec_rerank": ProfileConfig(
                        retrieval_mode="hybrid_dense",
                        embedding_model="intfloat/multilingual-e5-large",
                        use_reranker=True,
                        reranker_model="jinaai/jina-reranker-v2-base-multilingual",
                        reranker_candidates=3,
                    ),
                },
            ).model_dump()
            cfg_path.write_text(json.dumps(cfg_dict, ensure_ascii=False), encoding="utf-8")

            expected_modes = (
                ("lexical", "2_signals_bm25_only", False),
                ("hybride_sans_rerank", "3_signals_hybrid_only", True),
                ("hybride_avec_rerank", "6_signals_with_reranker", True),
            )
            for prof_name, expected_schema, expect_npz in expected_modes:
                out_dir = root / f"models_{prof_name}"
                summary = build_prototype_artifacts(
                    profile_name=prof_name,
                    config_path=cfg_path,
                    corpus_path=corpus_path,
                    validation_path=val_path,
                    models_dir=out_dir,
                    embedding_backend=_FakeEmbeddingBackend(prof_name),
                    reranker_backend=_FakeRerankerBackend(prof_name),
                    progress_cb=lambda *_: None,
                )
                self.assertEqual(summary.feature_schema, expected_schema)
                self.assertEqual(summary.index_path is not None, expect_npz)
                self.assertEqual(
                    (out_dir / DEFAULT_ARTICLES_INDEX_PATH.name).exists(), expect_npz
                )
                scorer = JsonStage1Scorer.load(summary.stage1_path)
                self.assertEqual(scorer.feature_schema, expected_schema)
                card = load_model_card(summary.model_card_path)
                self.assertEqual(card["profile_name"], prof_name)
                self.assertEqual(card["versions"]["prompt_version"], SYSTEM_PROMPT_VERSION)
                self.assertIsInstance(card["versions"]["python"], str)
                self.assertTrue(card["versions"]["python"])
                libs = card["versions"]["libraries"]
                for pkg in ("numpy", "scikit-learn", "fastapi", "streamlit"):
                    self.assertIn(pkg, libs)
                    self.assertIsInstance(libs[pkg], str)
                    self.assertTrue(libs[pkg])

    def test_guard_blocks_test_dataset_and_cli_ux_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_test = Path(tmp) / "test.json"
            fake_test.write_text("[]", encoding="utf-8")
            with self.assertRaises(PermissionError):
                build_prototype_artifacts(
                    validation_path=fake_test,
                    models_dir=Path(tmp) / "models",
                    embedding_backend=_FakeEmbeddingBackend(),
                    progress_cb=lambda *_: None,
                )

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc_list = build_index_main(["--list-profiles"])
        self.assertEqual(rc_list, 0)
        self.assertIn("standard", stdout_buf.getvalue())

        with contextlib.redirect_stderr(stderr_buf):
            rc_bad = build_index_main(["--profile", "profil_inexistant"])
        self.assertEqual(rc_bad, 2)
        self.assertIn("Erreur", stderr_buf.getvalue())

    def test_explain_stage1_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage1_refusal.json"
            scorer = JsonStage1Scorer(
                feature_schema="6_signals_with_reranker",
                scaler_mean=(0.8, 3.0, 5.0, -1.5, 0.3, -2.0),
                scaler_scale=(0.02, 0.6, 1.3, 0.6, 0.3, 0.5),
                coef=(-0.45, 0.12, 0.25, -0.37, 0.09, -0.56),
                intercept=-0.38,
                tau_doute=0.779,
                tau_refus=0.80,
                max_false_refusal_rate=0.04,
                c_reg=0.1,
                profile_name="standard",
                corpus_sha256="c1",
                validation_sha256="v1",
            )
            scorer.save(path)
            ex = explain_stage1_model(path)
        self.assertEqual(ex["profile_name"], "standard")
        self.assertEqual(len(ex["signals"]), 6)
        self.assertEqual(ex["signals"][0]["name"], "c_lm5")
        self.assertEqual(ex["signals"][0]["effet_sur_prob_hors_champ"], "diminue_refus")
        abs_vals = [s["abs_coef"] for s in ex["signals"]]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))
        self.assertAlmostEqual(sum(s["part_poids_pct"] for s in ex["signals"]), 100.0, delta=0.5)
        self.assertIn("note_colinearite", ex)


if __name__ == "__main__":
    unittest.main()
