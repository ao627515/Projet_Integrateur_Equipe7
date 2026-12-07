"""Tests du bootstrap apparié par famille et des métriques de refus, sur données fictives."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")  # pas de fenêtre pendant les tests
import matplotlib.pyplot as plt

from src.evaluation.bootstrap import (
    COLONNES_ATTENDUES,
    bootstrap_apparie,
    bootstrap_sous_groupes,
    charger_resultats,
    convertir_binaire,
    tracer_intervalles,
)
from src.evaluation.metriques_refus import _auc_par_paires, bootstrap_refus, resume_refus

FIXTURE = Path(__file__).parent / "fixtures" / "resultats_exemple_alexis.csv"


class TestChargement(unittest.TestCase):
    def test_fixture_types(self) -> None:
        lignes = charger_resultats(FIXTURE)
        self.assertEqual(len(lignes), 16)
        premiere = lignes[0]
        self.assertEqual(premiere["hors_champ"], 0)
        self.assertEqual(premiere["succes5"], 1.0)
        self.assertEqual(premiere["famille_id"], "FAM_A")
        self.assertIsNone(lignes[2]["famille_id"])
        self.assertIsNone(lignes[5]["succes5"])

    def test_convertir_binaire_tolerant(self) -> None:
        for valeur in (1, True, "1", "True", "true", " TRUE "):
            self.assertEqual(convertir_binaire(valeur, "hors_champ"), 1)
        for valeur in (0, False, "0", "False", "false"):
            self.assertEqual(convertir_binaire(valeur, "hors_champ"), 0)

    def test_convertir_binaire_erreur_claire(self) -> None:
        for valeur in (2, "2", "oui", "", None, 0.5):
            with self.assertRaises(ValueError) as ctx:
                convertir_binaire(valeur, "doute")
            self.assertIn("doute", str(ctx.exception))

    def test_chargement_true_false_texte(self) -> None:
        texte = FIXTURE.read_text(encoding="utf-8").splitlines()
        entete, ligne = texte[0], texte[1].split(",")
        ligne[COLONNES_ATTENDUES.index("hors_champ")] = "False"
        ligne[COLONNES_ATTENDUES.index("doute")] = "True"
        with tempfile.TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "r.csv"
            chemin.write_text(entete + "\n" + ",".join(ligne) + "\n", encoding="utf-8")
            lignes = charger_resultats(chemin)
        self.assertEqual(lignes[0]["hors_champ"], 0)
        self.assertEqual(lignes[0]["doute"], 1)

    def test_chargement_valeur_invalide(self) -> None:
        texte = FIXTURE.read_text(encoding="utf-8").splitlines()
        entete, ligne = texte[0], texte[1].split(",")
        ligne[COLONNES_ATTENDUES.index("hors_champ")] = "peut-etre"
        with tempfile.TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "r.csv"
            chemin.write_text(entete + "\n" + ",".join(ligne) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                charger_resultats(chemin)


class TestBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        self.lignes = charger_resultats(FIXTURE)

    def test_familles_et_ecart(self) -> None:
        res = bootstrap_apparie(self.lignes, "Hybride", n_iterations=2000)
        # 5 questions dans le champ : FAM_A (EX01, EX02) + 3 questions sans famille_id.
        self.assertEqual(res["n_questions"], 5)
        self.assertEqual(res["n_familles"], 4)
        # Succès@5 : Hybride 4/5, BM25 3/5 -> +20 pts.
        self.assertEqual(res["ecart_pts"], 20.0)
        self.assertLessEqual(res["ic95_bas_pts"], res["ecart_pts"])
        self.assertGreaterEqual(res["ic95_haut_pts"], res["ecart_pts"])

    def test_reproductible(self) -> None:
        a = bootstrap_apparie(self.lignes, "Hybride", metrique="rappel5", n_iterations=2000)
        b = bootstrap_apparie(self.lignes, "Hybride", metrique="rappel5", n_iterations=2000)
        self.assertEqual(a, b)

    def test_systeme_identique_ecart_nul(self) -> None:
        res = bootstrap_apparie(self.lignes, "BM25", reference="BM25", n_iterations=500)
        self.assertEqual((res["ecart_pts"], res["ic95_bas_pts"], res["ic95_haut_pts"]), (0.0, 0.0, 0.0))
        self.assertFalse(res["significatif"])

    def test_filtre_origine(self) -> None:
        res = bootstrap_apparie(self.lignes, "Hybride", origine="aveugle", n_iterations=500)
        self.assertEqual(res["n_questions"], 4)
        self.assertEqual(res["n_familles"], 3)

    def test_questions_non_appariees(self) -> None:
        lignes = [l for l in self.lignes if not (l["systeme"] == "BM25" and l["id_question"] == "EX04")]
        with self.assertRaises(ValueError):
            bootstrap_apparie(lignes, "Hybride", n_iterations=100)

    def test_graphique_intervalles(self) -> None:
        resultats = [
            bootstrap_apparie(self.lignes, "Hybride", metrique="succes5", n_iterations=500),
            bootstrap_apparie(self.lignes, "Hybride", metrique="rappel5", n_iterations=500),
        ]
        with tempfile.TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "figures" / "intervalles.png"
            figure = tracer_intervalles(resultats, chemin_sortie=chemin)
            self.assertTrue(chemin.exists())
        self.assertEqual(len(figure.axes[0].get_yticklabels()), 2)
        plt.close(figure)

    def test_graphique_vide(self) -> None:
        with self.assertRaises(ValueError):
            tracer_intervalles([])

    def test_bootstrap_sous_groupes(self) -> None:
        res_reg = bootstrap_sous_groupes(
            self.lignes, systeme="Hybride", colonne="registre", n_iterations=500
        )
        par_mod = {row["modalite"]: row for row in res_reg}
        self.assertEqual(sum(row["n_questions"] for row in res_reg), 5)
        for row in res_reg:
            self.assertLessEqual(row["succes5_ic95_bas"], row["succes5_pct"])
            self.assertGreaterEqual(row["succes5_ic95_haut"], row["succes5_pct"])
            self.assertLessEqual(row["faux_refus_ic95_bas"], row["faux_refus_pct"])
            self.assertGreaterEqual(row["faux_refus_ic95_haut"], row["faux_refus_pct"])
        self.assertGreaterEqual(len(par_mod), 1)

        res_multi = bootstrap_sous_groupes(
            self.lignes, systeme="Hybride", colonne="mono_vs_multi", n_iterations=200
        )
        self.assertTrue({r["modalite"] for r in res_multi} <= {"mono_article", "multi_articles"})

        with self.assertRaises(ValueError):
            bootstrap_sous_groupes(self.lignes, systeme="Hybride", colonne="colonne_absente")


class TestRefus(unittest.TestCase):
    def setUp(self) -> None:
        self.lignes = charger_resultats(FIXTURE)

    def test_taux_hybride(self) -> None:
        res = resume_refus(self.lignes, "Hybride")
        self.assertEqual((res["n_dans_le_champ"], res["n_hors_champ"], res["n_doute"]), (5, 2, 1))
        self.assertEqual(res["refus_hors_champ_pct"], 50.0)
        self.assertEqual(res["faux_refus_pct"], 20.0)
        self.assertEqual(res["faux_refus_strict_pct"], 0.0)
        self.assertEqual(res["clarif_dans_le_champ_pct"], 20.0)
        self.assertEqual(res["clarif_doute_pct"], 100.0)
        self.assertEqual(res["prudence_doute_pct"], 100.0)
        self.assertEqual(res["auc_roc"], 0.9)
        self.assertEqual(res["matrice_confusion"]["dans_le_champ"]["demander_clarification"], 1)

    def test_score_inverse_donne_1_moins_auc(self) -> None:
        normal = resume_refus(self.lignes, "Hybride")
        lignes_inversees = copy.deepcopy(self.lignes)
        for ligne in lignes_inversees:
            ligne["score_refus"] = -ligne["score_refus"]
        # Score inversé lu avec le mauvais sens : l'AUC devient 1 - AUC.
        faux_sens = resume_refus(lignes_inversees, "Hybride")
        self.assertAlmostEqual(faux_sens["auc_roc"], 1.0 - normal["auc_roc"], places=3)
        # Avec sens="hors_sujet_bas", on retrouve l'AUC d'origine.
        bon_sens = resume_refus(lignes_inversees, "Hybride", sens="hors_sujet_bas")
        self.assertAlmostEqual(bon_sens["auc_roc"], normal["auc_roc"], places=3)

    def test_sens_invalide(self) -> None:
        with self.assertRaises(ValueError):
            resume_refus(self.lignes, "Hybride", sens="haut")

    def test_decision_invalide(self) -> None:
        lignes = copy.deepcopy(self.lignes)
        lignes[0]["decision_refus"] = "refuser"
        with self.assertRaises(ValueError):
            resume_refus(lignes, "BM25")

    def test_bootstrap_refus(self) -> None:
        res = bootstrap_refus(self.lignes, "Hybride", n_iterations=500)
        # 8 questions : FAM_A (EX01, EX02) + 6 questions sans famille_id.
        self.assertEqual(res["n_familles"], 7)
        self.assertEqual((res["refus_hors_champ_pct"], res["faux_refus_pct"], res["auc_roc"]), (50.0, 20.0, 0.9))
        for nom in ("refus_hors_champ", "faux_refus"):
            self.assertLessEqual(res[f"{nom}_ic95_bas"], res[f"{nom}_pct"])
            self.assertGreaterEqual(res[f"{nom}_ic95_haut"], res[f"{nom}_pct"])
        self.assertLessEqual(res["auc_roc_ic95_bas"], res["auc_roc"])
        self.assertGreaterEqual(res["auc_roc_ic95_haut"], res["auc_roc"])
        self.assertEqual(res, bootstrap_refus(self.lignes, "Hybride", n_iterations=500))

    def test_auc_par_paires_egale_sklearn(self) -> None:
        hc = np.array([0.9, 0.4, 0.7, 0.7])
        dans = np.array([0.1, 0.7, 0.5, 0.2, 0.3])
        y_vrai = [1] * len(hc) + [0] * len(dans)
        attendu = roc_auc_score(y_vrai, np.concatenate([hc, dans]))
        self.assertAlmostEqual(_auc_par_paires(hc, dans), attendu)


if __name__ == "__main__":
    unittest.main()
