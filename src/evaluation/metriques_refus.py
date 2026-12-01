"""Métriques de refus calculées sur les résultats de test par question.

Convention du contrat pour ``score_refus`` : plus ``score_refus`` est haut, plus la
question est probablement hors sujet. Si un fichier suit la convention inverse, passer
``sens="hors_sujet_bas"`` à ``resume_refus`` : le score est alors inversé avant l'AUC.
"""

from __future__ import annotations

from typing import Any

from sklearn.metrics import roc_auc_score

from src.evaluation.bootstrap import statut_champ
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


__all__ = ["SENS_VALIDES", "resume_refus"]
