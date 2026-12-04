"""Audit de fidélité B4 : fusion des annotations, accord entre annotateurs et bilan.

Chaque annotateur exporte son CSV depuis l'interface HTML
(ex. `audit_fidelite_validation_30_annot1.csv`). Ce module :
1. fusionne les exports en un seul tableau (une ligne par question) ;
2. calcule l'accord entre annot1 et annot2 sur les fiches en double annotation
   (pourcentage d'accord et kappa de Cohen) ;
3. retient un verdict par fiche et calcule les taux à comparer aux cibles
   du protocole (section 4.3).

Exemple :
    uv run python -m src.evaluation.accord_fidelite \
        reports/audit_fidelite_validation_30.csv \
        export_alexis.csv export_faridatou.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ANNOTATEURS = ["annot1", "annot2"]
CRITERES = ["verdict_fidelite", "nombres_exacts", "renvoi_respecte", "respect_prompt"]

# Cibles du protocole (docs/protocole_evaluation.md, section 4.3).
CIBLE_FIDELE_PCT = 85.0
CIBLE_ERREUR_NOMBRES_MAX_PCT = 5.0
CIBLE_PROMPT_OUI_PCT = 90.0

A_ARBITRER = "à arbitrer"


def lire_csv(chemin: Path) -> list[dict[str, str]]:
    """Lit un CSV d'audit (avec ou sans BOM)."""
    lignes = []
    with open(chemin, encoding="utf-8-sig", newline="") as fichier:
        for ligne in csv.DictReader(fichier):
            lignes.append(ligne)
    return lignes


def fusionner(base: list[dict[str, str]], exports: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    """Recopie dans `base` toute case d'annotation remplie dans un export.

    Si deux exports remplissent la même case avec des valeurs différentes,
    une erreur est levée : il faut alors vérifier qui a annoté quoi.
    """
    colonnes_annotation = []
    for annotateur in ANNOTATEURS:
        for critere in CRITERES:
            colonnes_annotation.append(critere + "_" + annotateur)
        colonnes_annotation.append("commentaire_" + annotateur)
    colonnes_annotation.append("verdict_final")
    colonnes_annotation.append("avis_juriste")

    fusion = []
    index = {}
    for ligne in base:
        copie = dict(ligne)
        fusion.append(copie)
        index[copie["id"]] = copie

    for export in exports:
        for ligne_export in export:
            identifiant = ligne_export.get("id", "")
            if identifiant not in index:
                raise ValueError("Question inconnue dans un export : " + identifiant)
            cible = index[identifiant]
            for colonne in colonnes_annotation:
                valeur = (ligne_export.get(colonne) or "").strip()
                if valeur == "":
                    continue
                ancienne = (cible.get(colonne) or "").strip()
                if ancienne != "" and ancienne != valeur:
                    raise ValueError(
                        "Conflit sur " + identifiant + " / " + colonne + " : "
                        + repr(ancienne) + " contre " + repr(valeur)
                    )
                cible[colonne] = valeur
    return fusion


def kappa_cohen(valeurs_a: list[str], valeurs_b: list[str]) -> float | None:
    """Kappa de Cohen entre deux listes de même longueur.

    Renvoie None si le kappa n'est pas calculable (liste vide, ou les deux
    annotateurs ont toujours donné la même valeur unique : accord attendu = 1).
    """
    if len(valeurs_a) != len(valeurs_b):
        raise ValueError("Les deux listes doivent avoir la même longueur.")
    n = len(valeurs_a)
    if n == 0:
        return None

    nb_accords = 0
    for i in range(n):
        if valeurs_a[i] == valeurs_b[i]:
            nb_accords = nb_accords + 1
    accord_observe = nb_accords / n

    categories = set(valeurs_a) | set(valeurs_b)
    accord_attendu = 0.0
    for categorie in categories:
        part_a = valeurs_a.count(categorie) / n
        part_b = valeurs_b.count(categorie) / n
        accord_attendu = accord_attendu + part_a * part_b

    if accord_attendu == 1.0:
        return None
    return (accord_observe - accord_attendu) / (1.0 - accord_attendu)


def lire_kappa(kappa: float | None) -> str:
    """Lecture usuelle du kappa (échelle de Landis et Koch)."""
    if kappa is None:
        return "non calculable"
    if kappa < 0.2:
        return "accord faible"
    if kappa < 0.4:
        return "accord passable"
    if kappa < 0.6:
        return "accord modéré"
    if kappa < 0.8:
        return "accord important"
    return "accord presque parfait"


def accord_entre_annotateurs(lignes: list[dict[str, str]]) -> dict:
    """Accord annot1 / annot2 sur les fiches en double annotation, critère par critère."""
    resultat = {}
    for critere in CRITERES:
        valeurs_1 = []
        valeurs_2 = []
        for ligne in lignes:
            if ligne.get("double_annotation") != "oui":
                continue
            v1 = (ligne.get(critere + "_annot1") or "").strip()
            v2 = (ligne.get(critere + "_annot2") or "").strip()
            if v1 == "" or v2 == "":
                continue
            valeurs_1.append(v1)
            valeurs_2.append(v2)

        n = len(valeurs_1)
        nb_accords = 0
        for i in range(n):
            if valeurs_1[i] == valeurs_2[i]:
                nb_accords = nb_accords + 1
        kappa = kappa_cohen(valeurs_1, valeurs_2)
        resultat[critere] = {
            "n": n,
            "accord_pct": round(100.0 * nb_accords / n, 1) if n > 0 else None,
            "kappa": round(kappa, 3) if kappa is not None else None,
            "lecture": lire_kappa(kappa),
        }
    return resultat


def valeur_retenue(ligne: dict[str, str], critere: str) -> str:
    """Valeur retenue pour une fiche et un critère.

    - verdict_final rempli (arbitrage) : il l'emporte pour le verdict ;
    - un seul annotateur : sa valeur ;
    - deux annotateurs d'accord : leur valeur ;
    - deux annotateurs en désaccord : « à arbitrer » ;
    - personne : chaîne vide.
    """
    if critere == "verdict_fidelite":
        arbitrage = (ligne.get("verdict_final") or "").strip()
        if arbitrage != "":
            return arbitrage
    v1 = (ligne.get(critere + "_annot1") or "").strip()
    v2 = (ligne.get(critere + "_annot2") or "").strip()
    if v1 == "":
        return v2
    if v2 == "":
        return v1
    if v1 == v2:
        return v1
    return A_ARBITRER


def pourcentage(nb: int, total: int) -> float | None:
    if total == 0:
        return None
    return round(100.0 * nb / total, 1)


def bilan(lignes: list[dict[str, str]]) -> dict:
    """Taux de fidélité, d'erreur numérique, de renvoi et de respect du prompt."""
    nb_fiches = len(lignes)
    non_annotees = []
    a_arbitrer = []
    compte_verdicts = {"Fidèle": 0, "Incomplète": 0, "Erronée": 0}
    nb_verdicts = 0
    nb_nombres = 0
    nb_nombres_faux = 0
    nb_renvoi = 0
    nb_renvoi_oui = 0
    nb_prompt = 0
    nb_prompt_oui = 0

    for ligne in lignes:
        verdict = valeur_retenue(ligne, "verdict_fidelite")
        if verdict == "":
            non_annotees.append(ligne["id"])
        elif verdict == A_ARBITRER:
            a_arbitrer.append(ligne["id"])
        else:
            nb_verdicts = nb_verdicts + 1
            if verdict in compte_verdicts:
                compte_verdicts[verdict] = compte_verdicts[verdict] + 1

        nombres = valeur_retenue(ligne, "nombres_exacts")
        if nombres in ("Oui", "Non"):
            nb_nombres = nb_nombres + 1
            if nombres == "Non":
                nb_nombres_faux = nb_nombres_faux + 1

        if ligne.get("renvoi_externe") == "oui":
            renvoi = valeur_retenue(ligne, "renvoi_respecte")
            if renvoi in ("Oui", "Non"):
                nb_renvoi = nb_renvoi + 1
                if renvoi == "Oui":
                    nb_renvoi_oui = nb_renvoi_oui + 1

        prompt = valeur_retenue(ligne, "respect_prompt")
        if prompt in ("Oui", "Partiel", "Non"):
            nb_prompt = nb_prompt + 1
            if prompt == "Oui":
                nb_prompt_oui = nb_prompt_oui + 1

    fidele_pct = pourcentage(compte_verdicts["Fidèle"], nb_verdicts)
    erreur_nombres_pct = pourcentage(nb_nombres_faux, nb_nombres)
    prompt_pct = pourcentage(nb_prompt_oui, nb_prompt)

    return {
        "nb_fiches": nb_fiches,
        "nb_verdicts_retenus": nb_verdicts,
        "fiches_non_annotees": non_annotees,
        "fiches_a_arbitrer": a_arbitrer,
        "verdicts": compte_verdicts,
        "fidele_pct": fidele_pct,
        "fidele_cible_atteinte": fidele_pct is not None and fidele_pct >= CIBLE_FIDELE_PCT,
        "nombres_evalues": nb_nombres,
        "erreur_nombres_pct": erreur_nombres_pct,
        "erreur_nombres_cible_atteinte": erreur_nombres_pct is not None
        and erreur_nombres_pct <= CIBLE_ERREUR_NOMBRES_MAX_PCT,
        "renvoi_evalues": nb_renvoi,
        "renvoi_respecte_pct": pourcentage(nb_renvoi_oui, nb_renvoi),
        "prompt_evalues": nb_prompt,
        "prompt_respect_complet_pct": prompt_pct,
        "prompt_cible_atteinte": prompt_pct is not None and prompt_pct >= CIBLE_PROMPT_OUI_PCT,
    }


def ecrire_csv(lignes: list[dict[str, str]], chemin: Path) -> None:
    colonnes = list(lignes[0].keys())
    with open(chemin, "w", encoding="utf-8-sig", newline="") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=colonnes)
        ecrivain.writeheader()
        for ligne in lignes:
            ecrivain.writerow(ligne)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusion et accord des annotations de fidélité (B4).")
    parser.add_argument("base", type=Path, help="CSV d'audit d'origine (ex. reports/audit_fidelite_validation_30.csv)")
    parser.add_argument("exports", type=Path, nargs="+", help="CSV exportés depuis l'interface HTML")
    args = parser.parse_args()

    base = lire_csv(args.base)
    exports = []
    for chemin in args.exports:
        exports.append(lire_csv(chemin))
    lignes = fusionner(base, exports)

    resultat = {
        "fichier": args.base.name,
        "accord_double_annotation": accord_entre_annotateurs(lignes),
        "bilan": bilan(lignes),
    }

    nom = args.base.stem
    chemin_csv = args.base.with_name(nom + "_fusion.csv")
    chemin_json = args.base.with_name(nom + "_bilan.json")
    ecrire_csv(lignes, chemin_csv)
    chemin_json.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
    print("Fusion : " + str(chemin_csv))
    print("Bilan : " + str(chemin_json))


if __name__ == "__main__":
    main()
