"""Métriques de refus calculées sur les résultats de test par question.

Convention du contrat pour ``score_refus`` : plus ``score_refus`` est haut, plus la
question est probablement hors sujet. Si un fichier suit la convention inverse, passer
``sens="hors_sujet_bas"`` à ``resume_refus`` : le score est alors inversé avant l'AUC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common.constants import DEFAULT_RANDOM_STATE
from src.evaluation.bootstrap import statut_champ
from src.retrieval.evaluation import build_group_ids
from src.retrieval.refusal_benchmark import ACTION_LABELS, STATUT_LABELS

SENS_VALIDES = ("hors_sujet_haut", "hors_sujet_bas")


def _pourcentage(compte: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round(100.0 * compte / total, 1)


def resume_refus(
    lignes: list[dict[str, Any]],
    systeme: str,
    sens: str = "hors_sujet_haut",
    origine: str | None = None,
) -> dict[str, Any]:
    """Calcule les taux de refus, la matrice 3 × 3 et l'AUC hors champ d'un système.

    - refus_hors_champ_pct : questions hors_champ dont la décision n'est pas "repondre" ;
    - faux_refus_pct : questions dans_le_champ dont la décision n'est pas "repondre" ;
    - faux_refus_strict_pct : questions dans_le_champ avec "refuser_hors_champ" uniquement ;
    - clarif_dans_le_champ_pct : questions dans_le_champ avec "demander_clarification" ;
    - clarif_doute_pct : questions doute avec la décision "demander_clarification" ;
    - prudence_doute_pct : questions doute dont la décision n'est pas "repondre" ;
    - auc_roc : AUC de score_refus (hors_champ = positif contre dans_le_champ).

    ``score_refus`` : plus il est haut, plus la question est probablement hors sujet
    (``sens="hors_sujet_haut"``). Avec ``sens="hors_sujet_bas"``, le score est inversé.
    """
    if sens not in SENS_VALIDES:
        raise ValueError(f"sens={sens!r} invalide (attendu {SENS_VALIDES}).")

    matrice = {}
    for statut in STATUT_LABELS:
        matrice[statut] = {}
        for action in ACTION_LABELS:
            matrice[statut][action] = 0

    y_vrai: list[int] = []
    y_score: list[float] = []
    for ligne in lignes:
        if ligne["systeme"] != systeme:
            continue
        if origine is not None and ligne["origine"] != origine:
            continue
        decision = ligne["decision_refus"]
        if decision not in ACTION_LABELS:
            raise ValueError(
                f"Question {ligne['id_question']} : decision_refus={decision!r} invalide "
                f"(attendu {ACTION_LABELS})."
            )
        statut = statut_champ(ligne)
        matrice[statut][decision] += 1

        if statut == "doute":
            continue
        score = ligne["score_refus"]
        if score is None:
            raise ValueError(f"Question {ligne['id_question']} : score_refus vide.")
        if sens == "hors_sujet_bas":
            score = -score
        if statut == "hors_champ":
            y_vrai.append(1)
        else:
            y_vrai.append(0)
        y_score.append(score)

    n_in = sum(matrice["dans_le_champ"].values())
    n_hc = sum(matrice["hors_champ"].values())
    n_dt = sum(matrice["doute"].values())
    if n_in + n_hc + n_dt == 0:
        raise ValueError(f"Aucune ligne pour le système {systeme!r}.")

    auc = None
    if 0 in y_vrai and 1 in y_vrai:
        auc = round(float(roc_auc_score(y_vrai, y_score)), 3)

    return {
        "systeme": systeme,
        "origine": origine if origine is not None else "toutes",
        "sens": sens,
        "n_dans_le_champ": n_in,
        "n_hors_champ": n_hc,
        "n_doute": n_dt,
        "refus_hors_champ_pct": _pourcentage(n_hc - matrice["hors_champ"]["repondre"], n_hc),
        "faux_refus_pct": _pourcentage(n_in - matrice["dans_le_champ"]["repondre"], n_in),
        "faux_refus_strict_pct": _pourcentage(matrice["dans_le_champ"]["refuser_hors_champ"], n_in),
        "clarif_dans_le_champ_pct": _pourcentage(
            matrice["dans_le_champ"]["demander_clarification"], n_in
        ),
        "clarif_doute_pct": _pourcentage(matrice["doute"]["demander_clarification"], n_dt),
        "prudence_doute_pct": _pourcentage(n_dt - matrice["doute"]["repondre"], n_dt),
        "auc_roc": auc,
        "matrice_confusion": matrice,
    }


def _auc_par_paires(scores_hc: np.ndarray, scores_dans: np.ndarray) -> float:
    """AUC = part des paires (hors champ, dans le champ) bien ordonnées, égalités comptées 0,5.

    Même valeur que ``roc_auc_score``, mais bien plus rapide dans une boucle de 10 000 tirages.
    """
    plus_haut = (scores_hc[:, None] > scores_dans[None, :]).sum()
    egaux = (scores_hc[:, None] == scores_dans[None, :]).sum()
    return float((plus_haut + 0.5 * egaux) / (len(scores_hc) * len(scores_dans)))


def bootstrap_refus(
    lignes: list[dict[str, Any]],
    systeme: str,
    sens: str = "hors_sujet_haut",
    origine: str | None = None,
    n_iterations: int = 10_000,
    graine: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """IC 95 % du refus hors champ, des faux refus et de l'AUC, par bootstrap tiré par famille_id.

    Chaque tirage prend des familles entières avec remise (une question sans famille_id
    forme sa propre famille), tous statuts confondus, puis recalcule les trois métriques.
    Un tirage sans question hors champ (ou sans question dans le champ) est ignoré pour
    la métrique concernée.
    """
    resume = resume_refus(lignes, systeme, sens=sens, origine=origine)

    selection = []
    for ligne in lignes:
        if ligne["systeme"] != systeme:
            continue
        if origine is not None and ligne["origine"] != origine:
            continue
        selection.append(ligne)

    est_hc = np.zeros(len(selection), dtype=bool)
    est_in = np.zeros(len(selection), dtype=bool)
    refuse = np.zeros(len(selection), dtype=bool)
    score = np.zeros(len(selection))
    for i, ligne in enumerate(selection):
        statut = statut_champ(ligne)
        est_hc[i] = statut == "hors_champ"
        est_in[i] = statut == "dans_le_champ"
        refuse[i] = ligne["decision_refus"] != "repondre"
        if statut != "doute":
            score[i] = ligne["score_refus"]
    if sens == "hors_sujet_bas":
        score = -score

    fiches = [{"id": l["id_question"], "famille_id": l["famille_id"]} for l in selection]
    groupes = build_group_ids(fiches)
    familles = sorted(set(groupes))
    indices_par_famille = []
    for famille in familles:
        indices = [i for i, groupe in enumerate(groupes) if groupe == famille]
        indices_par_famille.append(np.array(indices))

    rng = np.random.default_rng(graine)
    n_familles = len(familles)
    tirages_refus_hc = np.full(n_iterations, np.nan)
    tirages_faux_refus = np.full(n_iterations, np.nan)
    tirages_auc = np.full(n_iterations, np.nan)
    for b in range(n_iterations):
        tirage = rng.integers(0, n_familles, size=n_familles)
        idx = np.concatenate([indices_par_famille[f] for f in tirage])
        hc = est_hc[idx]
        dans = est_in[idx]
        if hc.any():
            tirages_refus_hc[b] = refuse[idx][hc].mean()
        if dans.any():
            tirages_faux_refus[b] = refuse[idx][dans].mean()
        if hc.any() and dans.any():
            tirages_auc[b] = _auc_par_paires(score[idx][hc], score[idx][dans])

    def _ic(tirages: np.ndarray, echelle: float, decimales: int) -> tuple[float | None, float | None]:
        if np.isnan(tirages).all():
            return None, None
        bas, haut = np.nanpercentile(tirages, [2.5, 97.5])
        return round(echelle * float(bas), decimales), round(echelle * float(haut), decimales)

    refus_bas, refus_haut = _ic(tirages_refus_hc, 100.0, 1)
    faux_bas, faux_haut = _ic(tirages_faux_refus, 100.0, 1)
    auc_bas, auc_haut = _ic(tirages_auc, 1.0, 3)
    return {
        "systeme": systeme,
        "origine": resume["origine"],
        "n_familles": n_familles,
        "refus_hors_champ_pct": resume["refus_hors_champ_pct"],
        "refus_hors_champ_ic95_bas": refus_bas,
        "refus_hors_champ_ic95_haut": refus_haut,
        "faux_refus_pct": resume["faux_refus_pct"],
        "faux_refus_ic95_bas": faux_bas,
        "faux_refus_ic95_haut": faux_haut,
        "auc_roc": resume["auc_roc"],
        "auc_roc_ic95_bas": auc_bas,
        "auc_roc_ic95_haut": auc_haut,
        "n_iterations": n_iterations,
        "graine": graine,
    }


__all__ = ["SENS_VALIDES", "bootstrap_refus", "resume_refus"]
