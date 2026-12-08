"""Tests de la mesure des coûts, sur données fictives : aucun modèle n'est chargé."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.couts import (
    construire_estimation_energie,
    cout_appel,
    cout_pour_n_questions,
    estimer_energie_wh,
    lire_jetons_jsonl,
    lire_latences_llm_jsonl,
    memoire_processus_mo,
    resumer_latences,
    taille_dossier_mo,
)


class TestLatences(unittest.TestCase):
    def test_resume_simple(self) -> None:
        latences = [1000.0, 2000.0, 3000.0, 4000.0, 15000.0]
        resume = resumer_latences(latences)
        self.assertEqual(resume["n"], 5)
        self.assertEqual(resume["moyenne_s"], 5.0)
        self.assertEqual(resume["mediane_s"], 3.0)
        self.assertEqual(resume["max_s"], 15.0)
        # 1 réponse sur 5 dépasse 10 s.
        self.assertEqual(resume["part_au_dela_seuil_pct"], 20.0)

    def test_p95_entre_les_valeurs(self) -> None:
        latences = []
        for i in range(1, 101):
            latences.append(float(i * 100))
        resume = resumer_latences(latences)
        self.assertGreater(resume["p95_s"], 9.0)
        self.assertLessEqual(resume["p95_s"], 10.0)

    def test_seuil_strict(self) -> None:
        # Exactement 10 s ne compte pas comme « au-delà ».
        resume = resumer_latences([10000.0, 10001.0])
        self.assertEqual(resume["part_au_dela_seuil_pct"], 50.0)

    def test_liste_vide(self) -> None:
        with self.assertRaises(ValueError):
            resumer_latences([])


class TestCoutApi(unittest.TestCase):
    def test_cout_appel(self) -> None:
        # 1 million de jetons en entrée et en sortie : 0,10 $ + 0,50 $.
        self.assertAlmostEqual(cout_appel(1_000_000, 1_000_000), 0.60)

    def test_retrouve_le_cout_du_j5(self) -> None:
        # Totaux du passage unique sur test : 68 appels sur 81 questions, 0,0621 $.
        jetons = [(162_104, 91_799)] + [(0, 0)] * 80
        resultat = cout_pour_n_questions(jetons, n=100)
        self.assertAlmostEqual(resultat["cout_observe_dollars"], 0.0621, places=4)
        self.assertAlmostEqual(resultat["cout_pour_100_questions_dollars"], 0.0767, places=4)

    def test_questions_sans_llm_gratuites(self) -> None:
        jetons = [(1000, 200), (0, 0), (0, 0), (1000, 200)]
        resultat = cout_pour_n_questions(jetons, n=4)
        self.assertEqual(resultat["nb_appels_llm"], 2)
        self.assertEqual(resultat["part_questions_envoyees_llm_pct"], 50.0)
        self.assertEqual(resultat["jetons_entree_moyens_par_appel"], 1000)
        self.assertAlmostEqual(resultat["cout_pour_4_questions_dollars"], 2 * cout_appel(1000, 200), places=6)

    def test_liste_vide(self) -> None:
        with self.assertRaises(ValueError):
            cout_pour_n_questions([])


class TestLectureCache(unittest.TestCase):
    def setUp(self) -> None:
        self.dossier = tempfile.TemporaryDirectory()
        self.chemin = Path(self.dossier.name) / "cache_validation.jsonl"
        lignes = [
            {"question_id": "Q1", "retrieval_latency_ms": 500.0, "total_latency_ms": 2500.0,
             "llm_prompt_tokens": 1400, "llm_completion_tokens": 300},
            {"question_id": "Q2", "retrieval_latency_ms": 400.0, "total_latency_ms": 400.0,
             "llm_prompt_tokens": None, "llm_completion_tokens": None},
        ]
        texte = ""
        for ligne in lignes:
            texte = texte + json.dumps(ligne) + "\n"
        self.chemin.write_text(texte + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.dossier.cleanup()

    def test_jetons(self) -> None:
        self.assertEqual(lire_jetons_jsonl(self.chemin), [(1400, 300), (0, 0)])

    def test_latences_llm(self) -> None:
        latences = lire_latences_llm_jsonl(self.chemin)
        self.assertEqual(latences["Q1"], 2000.0)
        self.assertEqual(latences["Q2"], 0.0)

    def test_refuse_fichier_test(self) -> None:
        with self.assertRaises(PermissionError):
            lire_jetons_jsonl(Path(self.dossier.name) / "test_stage2_cache.jsonl")


class TestDisqueEtMemoire(unittest.TestCase):
    def test_taille_dossier(self) -> None:
        with tempfile.TemporaryDirectory() as dossier:
            sous_dossier = Path(dossier) / "modele"
            sous_dossier.mkdir()
            (sous_dossier / "poids.onnx").write_bytes(b"0" * (2 * 1024 * 1024))
            (Path(dossier) / "config.json").write_bytes(b"0" * (1024 * 1024))
            self.assertEqual(taille_dossier_mo(Path(dossier)), 3.0)

    def test_dossier_absent(self) -> None:
        self.assertEqual(taille_dossier_mo(Path("dossier_qui_n_existe_pas")), 0.0)

    def test_memoire(self) -> None:
        memoire = memoire_processus_mo()
        self.assertGreater(memoire["ram_actuelle_mo"], 0)
        self.assertGreaterEqual(memoire["ram_pic_mo"], memoire["ram_actuelle_mo"])


class TestEnergieLocale(unittest.TestCase):
    def test_estimer_energie_wh_et_resume(self) -> None:
        self.assertAlmostEqual(estimer_energie_wh(3600.0, puissance_w=45.0), 45.0)
        with self.assertRaises(ValueError):
            estimer_energie_wh(10.0, puissance_w=-1.0)

        resume = construire_estimation_energie(782.7, 0.64, 13.92)
        self.assertEqual(resume["puissance_reference_w"], 45.0)
        self.assertIn("non mesurée", resume["note_puissance"])
        self.assertAlmostEqual(resume["indexation_unique_wh"], 9.78, places=2)
        self.assertAlmostEqual(resume["hybride_sans_cross_encoder_mwh_par_question"], 8.0, places=2)
        self.assertAlmostEqual(resume["chaine_complete_recherche_mwh_par_question"], 174.0, places=2)
        self.assertAlmostEqual(resume["ratio_chaine_vs_hybride"], 21.8, places=1)
        self.assertIsNone(resume["energie_serveur_llm_wh"])


if __name__ == "__main__":
    unittest.main()
