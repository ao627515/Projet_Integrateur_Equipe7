"""Chargement des résultats Test par question et bootstrap apparié par famille.

Fichier d'entrée : ``reports/resultats_test_par_question.csv``, une ligne par question
et par système. Ce module ne lit jamais ``data/processed/test.json``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from src.common.constants import DEFAULT_RANDOM_STATE
from src.retrieval.evaluation import build_group_ids

COLONNES_ATTENDUES = (
    "id_question",
    "famille_id",
    "origine",
    "registre",
    "strate",
    "type_question",
    "persona",
    "nb_articles_attendus",
    "hors_champ",
    "doute",
    "systeme",
    "top15_etage1",
    "top5_etage2",
    "succes5",
    "rappel5",
    "cas_6",
    "score_refus",
    "decision_refus",
    "temps_ms",
)
COLONNES_BINAIRES = ("hors_champ", "doute")
COLONNES_NUMERIQUES = ("nb_articles_attendus", "succes5", "rappel5", "score_refus", "temps_ms")

VALEURS_VRAIES = ("1", "true")
VALEURS_FAUSSES = ("0", "false")


def convertir_binaire(valeur: Any, nom_colonne: str) -> int:
    """Convertit True/False, "True"/"False" ou 0/1 en entier 0/1, sinon lève ValueError."""
    if isinstance(valeur, bool):
        if valeur:
            return 1
        return 0
    if isinstance(valeur, int) and valeur in (0, 1):
        return valeur
    if isinstance(valeur, str):
        texte = valeur.strip().lower()
        if texte in VALEURS_VRAIES:
            return 1
        if texte in VALEURS_FAUSSES:
            return 0
    raise ValueError(
        f"Colonne '{nom_colonne}' : valeur {valeur!r} invalide "
        "(attendu 0/1, True/False ou \"True\"/\"False\")."
    )


def _vers_nombre(valeur: str, nom_colonne: str) -> float | None:
    """Convertit une cellule texte en nombre ; une cellule vide donne None."""
    texte = valeur.strip()
    if texte == "":
        return None
    try:
        return float(texte)
    except ValueError as erreur:
        raise ValueError(f"Colonne '{nom_colonne}' : valeur {valeur!r} non numérique.") from erreur


def charger_resultats(chemin: str | Path) -> list[dict[str, Any]]:
    """Lit le CSV des résultats Test et convertit les types colonne par colonne."""
    lignes: list[dict[str, Any]] = []
    with open(chemin, encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        manquantes = [col for col in COLONNES_ATTENDUES if col not in (lecteur.fieldnames or [])]
        if manquantes:
            raise ValueError(f"Colonnes manquantes dans {chemin} : {manquantes}")
        for brute in lecteur:
            ligne: dict[str, Any] = dict(brute)
            famille = ligne["famille_id"].strip()
            if famille == "":
                ligne["famille_id"] = None
            else:
                ligne["famille_id"] = famille
            for col in COLONNES_BINAIRES:
                ligne[col] = convertir_binaire(ligne[col], col)
            for col in COLONNES_NUMERIQUES:
                ligne[col] = _vers_nombre(ligne[col], col)
            lignes.append(ligne)
    return lignes


def statut_champ(ligne: dict[str, Any]) -> str:
    """Déduit le statut (dans_le_champ, hors_champ, doute) des colonnes 0/1."""
    if ligne["hors_champ"] == 1 and ligne["doute"] == 1:
        raise ValueError(f"Question {ligne['id_question']} : hors_champ et doute valent 1 en même temps.")
    if ligne["hors_champ"] == 1:
        return "hors_champ"
    if ligne["doute"] == 1:
        return "doute"
    return "dans_le_champ"


def _lignes_par_question(
    lignes: list[dict[str, Any]], systeme: str, origine: str | None
) -> dict[str, dict[str, Any]]:
    """Garde les questions dans le champ d'un système (et d'une origine) indexées par id."""
    resultat: dict[str, dict[str, Any]] = {}
    for ligne in lignes:
        if ligne["systeme"] != systeme:
            continue
        if statut_champ(ligne) != "dans_le_champ":
            continue
        if origine is not None and ligne["origine"] != origine:
            continue
        resultat[ligne["id_question"]] = ligne
    return resultat


def _bootstrap_moyenne_par_famille(
    valeurs: list[float],
    fiches: list[dict[str, Any]],
    n_iterations: int,
    graine: int,
) -> tuple[int, float, float, float]:
    """Calcule moyenne et IC 95 % par tirage bootstrap avec remise par famille_id."""
    groupes = build_group_ids(fiches)
    familles = sorted(set(groupes))
    pos_par_famille = {famille: i for i, famille in enumerate(familles)}
    somme_par_famille = np.zeros(len(familles))
    taille_par_famille = np.zeros(len(familles))
    for groupe, val in zip(groupes, valeurs):
        position = pos_par_famille[groupe]
        somme_par_famille[position] += val
        taille_par_famille[position] += 1

    rng = np.random.default_rng(graine)
    n_familles = len(familles)
    moyennes = np.zeros(n_iterations)
    for b in range(n_iterations):
        tirage = rng.integers(0, n_familles, size=n_familles)
        moyennes[b] = somme_par_famille[tirage].sum() / taille_par_famille[tirage].sum()

    ic_bas, ic_haut = np.percentile(moyennes, [2.5, 97.5])
    return n_familles, float(np.mean(valeurs)), float(ic_bas), float(ic_haut)


def bootstrap_apparie(
    lignes: list[dict[str, Any]],
    systeme: str,
    reference: str = "BM25",
    metrique: str = "succes5",
    origine: str | None = None,
    n_iterations: int = 10_000,
    graine: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """IC 95 % de l'écart (système - référence) par bootstrap apparié, tiré par famille_id.

    Chaque tirage prend des familles entières avec remise (une question sans famille_id
    forme sa propre famille), puis calcule l'écart moyen sur toutes leurs questions.
    Les écarts sont exprimés en points de pourcentage.
    """
    if metrique not in ("succes5", "rappel5"):
        raise ValueError(f"Métrique inconnue : {metrique!r} (attendu 'succes5' ou 'rappel5').")

    lignes_sys = _lignes_par_question(lignes, systeme, origine)
    lignes_ref = _lignes_par_question(lignes, reference, origine)
    if not lignes_sys:
        raise ValueError(f"Aucune question dans le champ pour le système {systeme!r}.")
    if set(lignes_sys) != set(lignes_ref):
        manque_ref = sorted(set(lignes_sys) - set(lignes_ref))
        manque_sys = sorted(set(lignes_ref) - set(lignes_sys))
        raise ValueError(
            f"Questions non appariées : absentes de {reference!r} {manque_ref}, "
            f"absentes de {systeme!r} {manque_sys}."
        )

    # Écart individuel d_i = m_système(i) - m_référence(i), question par question.
    ids = sorted(lignes_sys)
    ecarts = []
    for id_question in ids:
        valeur_sys = lignes_sys[id_question][metrique]
        valeur_ref = lignes_ref[id_question][metrique]
        if valeur_sys is None or valeur_ref is None:
            raise ValueError(f"Question {id_question} : {metrique} vide alors qu'elle est dans le champ.")
        ecarts.append(valeur_sys - valeur_ref)

    # Regroupement par famille : moyenne et IC 95 % de l'écart individuel.
    fiches = [{"id": i, "famille_id": lignes_sys[i]["famille_id"]} for i in ids]
    n_familles, moyenne, ic_bas, ic_haut = _bootstrap_moyenne_par_famille(
        ecarts, fiches, n_iterations, graine
    )
    return {
        "systeme": systeme,
        "reference": reference,
        "metrique": metrique,
        "origine": origine if origine is not None else "toutes",
        "n_questions": len(ids),
        "n_familles": n_familles,
        "ecart_pts": round(100.0 * moyenne, 1),
        "ic95_bas_pts": round(100.0 * ic_bas, 1),
        "ic95_haut_pts": round(100.0 * ic_haut, 1),
        "significatif": bool(ic_bas > 0),
        "n_iterations": n_iterations,
        "graine": graine,
    }


def _cle_sous_groupe(ligne: dict[str, Any], colonne: str) -> str:
    """Extrait ou dérive l'étiquette d'un sous-groupe pour une ligne dans le champ."""
    if colonne == "mono_vs_multi":
        nb = ligne.get("nb_articles_attendus")
        if nb is None:
            raise ValueError(f"Question {ligne['id_question']} : nb_articles_attendus vide.")
        return "mono_article" if int(nb) <= 1 else "multi_articles"
    if colonne == "renvoi_externe":
        return "avec_renvoi" if ligne.get("strate") == "dans_le_champ__renvoi" else "sans_renvoi"
    if colonne not in ligne:
        raise ValueError(f"Colonne de regroupement inconnue : {colonne!r}.")
    val = str(ligne[colonne] or "").strip()
    return val if val else "non_renseigne"


def bootstrap_sous_groupes(
    lignes: list[dict[str, Any]],
    systeme: str = "Selected_CascadeLLM",
    colonne: str = "registre",
    n_iterations: int = 10_000,
    graine: int = DEFAULT_RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Calcule Succès@5, Rappel@5 et faux refus par sous-groupe avec IC 95 % bootstrap par famille."""
    dans_champ = [
        l for l in lignes if l["systeme"] == systeme and statut_champ(l) == "dans_le_champ"
    ]
    if not dans_champ:
        raise ValueError(f"Aucune question dans le champ pour le système {systeme!r}.")

    groupes_lignes: dict[str, list[dict[str, Any]]] = {}
    for l in dans_champ:
        cle = _cle_sous_groupe(l, colonne)
        groupes_lignes.setdefault(cle, []).append(l)

    resultats: list[dict[str, Any]] = []
    for modalite in sorted(groupes_lignes):
        sous = sorted(groupes_lignes[modalite], key=lambda item: item["id_question"])
        fiches = [{"id": l["id_question"], "famille_id": l["famille_id"]} for l in sous]
        s5_vals = [float(l["succes5"]) for l in sous]
        r5_vals = [float(l["rappel5"]) for l in sous]
        fr_vals = [1.0 if str(l["decision_refus"]).strip() != "repondre" else 0.0 for l in sous]

        n_familles, s5_moy, s5_bas, s5_haut = _bootstrap_moyenne_par_famille(
            s5_vals, fiches, n_iterations, graine
        )
        _, r5_moy, r5_bas, r5_haut = _bootstrap_moyenne_par_famille(
            r5_vals, fiches, n_iterations, graine
        )
        _, fr_moy, fr_bas, fr_haut = _bootstrap_moyenne_par_famille(
            fr_vals, fiches, n_iterations, graine
        )
        resultats.append(
            {
                "systeme": systeme,
                "colonne": colonne,
                "modalite": modalite,
                "n_questions": len(sous),
                "n_familles": n_familles,
                "succes5_pct": round(100.0 * s5_moy, 1),
                "succes5_ic95_bas": round(100.0 * s5_bas, 1),
                "succes5_ic95_haut": round(100.0 * s5_haut, 1),
                "rappel5_pct": round(100.0 * r5_moy, 1),
                "rappel5_ic95_bas": round(100.0 * r5_bas, 1),
                "rappel5_ic95_haut": round(100.0 * r5_haut, 1),
                "faux_refus_pct": round(100.0 * fr_moy, 1),
                "faux_refus_ic95_bas": round(100.0 * fr_bas, 1),
                "faux_refus_ic95_haut": round(100.0 * fr_haut, 1),
            }
        )
    return resultats


def tracer_intervalles(
    resultats: list[dict[str, Any]],
    titre: str = "Écart avec la référence et IC à 95 % (bootstrap par famille)",
    chemin_sortie: str | Path | None = None,
    ligne_cible: float | None = None,
):
    """Trace un point (écart) et une barre (IC 95 %) par résultat de ``bootstrap_apparie``.

    Une ligne verticale marque 0 : une barre entièrement à droite de 0 est un gain
    significatif (en couleur), sinon la barre est grise. ``ligne_cible`` ajoute une ligne
    verticale verte (par exemple la cible de +10 points). Renvoie la figure matplotlib.
    """
    import matplotlib.pyplot as plt

    if not resultats:
        raise ValueError("Aucun résultat de bootstrap à tracer.")

    hauteur = 1.0 + 0.5 * len(resultats)
    figure, axe = plt.subplots(figsize=(9, hauteur))
    etiquettes = []
    for position, res in enumerate(resultats):
        # Le premier résultat est affiché en haut du graphique.
        y = len(resultats) - 1 - position
        if res["significatif"]:
            couleur = "tab:blue"
        else:
            couleur = "tab:gray"
        axe.plot([res["ic95_bas_pts"], res["ic95_haut_pts"]], [y, y], color=couleur, linewidth=3)
        axe.plot(res["ecart_pts"], y, "o", color=couleur, markersize=8)
        axe.annotate(
            f"{res['ecart_pts']:+.1f} [{res['ic95_bas_pts']:+.1f} ; {res['ic95_haut_pts']:+.1f}]",
            (res["ic95_haut_pts"], y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
        etiquettes.append(
            f"{res['systeme']} vs {res['reference']} | {res['metrique']} | {res['origine']}\n"
            f"(n={res['n_questions']}, {res['n_familles']} familles)"
        )

    axe.axvline(0, color="black", linestyle="--", linewidth=1)
    if ligne_cible is not None:
        axe.axvline(ligne_cible, color="tab:green", linestyle=":", linewidth=1.5, label=f"Cible ({ligne_cible:+.0f} pts)")
        axe.legend(loc="lower left", fontsize=8)
    axe.set_yticks(list(range(len(resultats) - 1, -1, -1)))
    axe.set_yticklabels(etiquettes, fontsize=8)
    axe.set_xlabel("Écart avec la référence (points de pourcentage)")
    axe.set_title(titre)
    axe.grid(axis="x", alpha=0.3)
    figure.tight_layout()

    if chemin_sortie is not None:
        chemin_sortie = Path(chemin_sortie)
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(chemin_sortie, dpi=150, bbox_inches="tight")
    return figure


__all__ = [
    "COLONNES_ATTENDUES",
    "bootstrap_apparie",
    "bootstrap_sous_groupes",
    "charger_resultats",
    "convertir_binaire",
    "statut_champ",
    "tracer_intervalles",
]
