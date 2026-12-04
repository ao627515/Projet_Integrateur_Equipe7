"""Tests de la fusion et de l'accord des annotations de fidélité (B4), sur données fictives."""

from __future__ import annotations

import unittest

from src.evaluation.accord_fidelite import (
    A_ARBITRER,
    accord_entre_annotateurs,
    bilan,
    fusionner,
    kappa_cohen,
    valeur_retenue,
)


def fiche(identifiant: str, double: str = "non", renvoi: str = "non") -> dict[str, str]:
    ligne = {"id": identifiant, "double_annotation": double, "renvoi_externe": renvoi,
             "verdict_final": "", "avis_juriste": ""}
    for annotateur in ["annot1", "annot2"]:
        for critere in ["verdict_fidelite", "nombres_exacts", "renvoi_respecte", "respect_prompt"]:
            ligne[critere + "_" + annotateur] = ""
        ligne["commentaire_" + annotateur] = ""
    return ligne


class TestKappa(unittest.TestCase):
    def test_accord_parfait(self) -> None:
        self.assertAlmostEqual(kappa_cohen(["A", "B", "A"], ["A", "B", "A"]), 1.0)

    def test_exemple_calcule_a_la_main(self) -> None:
        # Accord observé 3/4 = 0,75 ; attendu 0,5*0,75 + 0,5*0,25 = 0,5 ; kappa = 0,5.
        a = ["F", "F", "I", "I"]
        b = ["F", "F", "I", "F"]
        self.assertAlmostEqual(kappa_cohen(a, b), 0.5)

    def test_une_seule_valeur_non_calculable(self) -> None:
        self.assertIsNone(kappa_cohen(["F", "F"], ["F", "F"]))

    def test_liste_vide(self) -> None:
        self.assertIsNone(kappa_cohen([], []))


class TestFusion(unittest.TestCase):
    def test_recopie_les_deux_exports(self) -> None:
        base = [fiche("Q1", double="oui")]
        export_alexis = [dict(base[0], verdict_fidelite_annot1="Fidèle")]
        export_faridatou = [dict(base[0], verdict_fidelite_annot2="Incomplète")]
        lignes = fusionner(base, [export_alexis, export_faridatou])
        self.assertEqual(lignes[0]["verdict_fidelite_annot1"], "Fidèle")
        self.assertEqual(lignes[0]["verdict_fidelite_annot2"], "Incomplète")
        # La base d'origine n'est pas modifiée.
        self.assertEqual(base[0]["verdict_fidelite_annot1"], "")

    def test_conflit_detecte(self) -> None:
        base = [fiche("Q1")]
        export_1 = [dict(base[0], verdict_fidelite_annot1="Fidèle")]
        export_2 = [dict(base[0], verdict_fidelite_annot1="Erronée")]
        with self.assertRaises(ValueError):
            fusionner(base, [export_1, export_2])

    def test_question_inconnue(self) -> None:
        with self.assertRaises(ValueError):
            fusionner([fiche("Q1")], [[fiche("Q9")]])


class TestValeurRetenue(unittest.TestCase):
    def test_desaccord_a_arbitrer(self) -> None:
        ligne = fiche("Q1", double="oui")
        ligne["verdict_fidelite_annot1"] = "Fidèle"
        ligne["verdict_fidelite_annot2"] = "Erronée"
        self.assertEqual(valeur_retenue(ligne, "verdict_fidelite"), A_ARBITRER)
        ligne["verdict_final"] = "Erronée"
        self.assertEqual(valeur_retenue(ligne, "verdict_fidelite"), "Erronée")

    def test_un_seul_annotateur(self) -> None:
        ligne = fiche("Q1")
        ligne["respect_prompt_annot2"] = "Partiel"
        self.assertEqual(valeur_retenue(ligne, "respect_prompt"), "Partiel")


class TestBilan(unittest.TestCase):
    def setUp(self) -> None:
        self.lignes = []
        for i in range(4):
            ligne = fiche("Q" + str(i), double="oui" if i < 2 else "non", renvoi="oui" if i == 0 else "non")
            ligne["verdict_fidelite_annot1"] = "Fidèle"
            ligne["nombres_exacts_annot1"] = "Oui"
            ligne["respect_prompt_annot1"] = "Oui"
            ligne["renvoi_respecte_annot1"] = "Oui" if i == 0 else "N/A"
            self.lignes.append(ligne)
        # Q0 : Faridatou d'accord ; Q1 : désaccord sur le verdict.
        self.lignes[0]["verdict_fidelite_annot2"] = "Fidèle"
        self.lignes[1]["verdict_fidelite_annot2"] = "Incomplète"
        # Q3 : erreur numérique, donc Erronée.
        self.lignes[3]["verdict_fidelite_annot1"] = "Erronée"
        self.lignes[3]["nombres_exacts_annot1"] = "Non"

    def test_bilan(self) -> None:
        resultat = bilan(self.lignes)
        self.assertEqual(resultat["fiches_a_arbitrer"], ["Q1"])
        self.assertEqual(resultat["nb_verdicts_retenus"], 3)
        self.assertEqual(resultat["verdicts"]["Fidèle"], 2)
        self.assertEqual(resultat["fidele_pct"], 66.7)
        self.assertFalse(resultat["fidele_cible_atteinte"])
        self.assertEqual(resultat["erreur_nombres_pct"], 25.0)
        self.assertEqual(resultat["renvoi_evalues"], 1)
        self.assertEqual(resultat["prompt_respect_complet_pct"], 100.0)

    def test_accord(self) -> None:
        accord = accord_entre_annotateurs(self.lignes)
        self.assertEqual(accord["verdict_fidelite"]["n"], 2)
        self.assertEqual(accord["verdict_fidelite"]["accord_pct"], 50.0)
        # Les fiches sans double annotation ne comptent pas.
        self.assertEqual(accord["nombres_exacts"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
