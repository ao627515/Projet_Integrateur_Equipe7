"""Protocole d'évaluation StratifiedGroupKFold, matrice 6 cas et métriques par question."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.common.constants import (
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    DEFAULT_TOP_K,
)
from src.common.paths import assert_not_test_dataset
from src.retrieval.base import BaseRetriever
from src.retrieval.representations import extract_question_text
from src.retrieval.schemas import CVSummaryDTO

CASE_6_LABELS = (
    "S1_Accepte_Complet",
    "S1_Doute_Partiel",
    "S1_Refus_CouvInsuff",
    "S0_Refus_Inversion",
    "S0_Refus_AmbiguCrit",
    "S0_Refus_EchecFranc",
)


def read_field(item: Any, key: str, default: Any = None) -> Any:
    """Lit un attribut sur un DTO ou une clé sur un mapping."""
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def build_group_ids(items: Sequence[Any]) -> list[str]:
    """Assigne un identifiant de groupe unique à chaque fiche sans famille_id."""
    return [str(read_field(it, "famille_id") or f"INDIV_{read_field(it, 'id')}") for it in items]


def get_validation_folds(
    items: Sequence[Any],
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construit des plis StratifiedGroupKFold sur (strate, origine) groupés par famille_id."""
    strata = [f"{read_field(it, 'strate')}__{read_field(it, 'origine')}" for it in items]
    groups = build_group_ids(items)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [
        (train_idx, val_idx)
        for train_idx, val_idx in splitter.split(np.zeros(len(items)), strata, groups)
    ]


def classify_case_6(
    succes5: float,
    rappel5: float,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> str:
    """Classe une question dans_le_champ selon Succès@5 et les seuils configurés de Rappel@5."""
    if succes5 >= 0.5:
        if rappel5 >= acceptable_threshold - 1e-9:
            return "S1_Accepte_Complet"
        if rappel5 > refusal_threshold + 1e-9:
            return "S1_Doute_Partiel"
        return "S1_Refus_CouvInsuff"
    if rappel5 >= acceptable_threshold - 1e-9:
        return "S0_Refus_Inversion"
    if rappel5 > refusal_threshold + 1e-9:
        return "S0_Refus_AmbiguCrit"
    return "S0_Refus_EchecFranc"


def score_question_top_k(item: Any, top_numeros: Sequence[int]) -> tuple[float, float]:
    """Calcule (Succès@k, Rappel@k) pour une question dans_le_champ."""
    top_set = {int(n) for n in top_numeros}
    ap = int(read_field(item, "article_principal"))
    comps = read_field(item, "articles_complementaires") or []
    ri = {ap} | {int(c) for c in comps}
    succes = 1.0 if ap in top_set else 0.0
    rappel = len(ri & top_set) / max(1, len(ri))
    return succes, rappel


def _mean_std_pct(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=float) * 100.0
    return round(float(arr.mean()), 1), round(float(arr.std(ddof=0)), 1)


def compute_subset_metrics(
    per_item_scores: Sequence[tuple[Any, float, float]],
) -> dict[str, Any]:
    """Calcule les pourcentages moyens Succès@5 et Rappel@5 sur un sous-ensemble."""
    if not per_item_scores:
        return {"n": 0, "succes5": 0.0, "rappel5": 0.0}
    s_vals = [s for _, s, _ in per_item_scores]
    r_vals = [r for _, _, r in per_item_scores]
    return {
        "n": len(per_item_scores),
        "succes5": round(100.0 * sum(s_vals) / len(s_vals), 1),
        "rappel5": round(100.0 * sum(r_vals) / len(r_vals), 1),
    }


def compute_all_item_scores(
    retriever: BaseRetriever,
    val_items: Sequence[Any],
    top_k: int = DEFAULT_TOP_K,
) -> dict[int, tuple[float, float]]:
    """Pré-calcule (Succès@k, Rappel@k) pour chaque index dans_le_champ de val_items."""
    scores_by_idx: dict[int, tuple[float, float]] = {}
    items_iter: Any = enumerate(val_items)
    if hasattr(retriever, "candidate_k") and len(val_items) > 10:
        try:
            from tqdm.auto import tqdm

            items_iter = tqdm(
                items_iter,
                total=len(val_items),
                desc=f"Évaluation {getattr(retriever, 'name', 'Cross-Encoder')}",
                leave=False,
            )
        except ImportError:
            pass
    for idx, it in items_iter:
        if read_field(it, "statut_champ") != "dans_le_champ":
            continue
        res = retriever.search(extract_question_text(it), top_k=top_k)
        scores_by_idx[idx] = score_question_top_k(it, res.top_numeros)
    return scores_by_idx


def summarize_from_item_scores(
    val_items: Sequence[Any],
    scores_by_idx: dict[int, tuple[float, float]],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> CVSummaryDTO:
    """Agrège les scores par pli (moyenne et écart-type), par origine et matrice 6 cas."""
    fold_s_av, fold_r_av = [], []
    fold_s_eq, fold_r_eq = [], []
    fold_s_gl, fold_r_gl = [], []
    fold_s_ren, fold_r_ren = [], []

    for _, val_idx in folds:
        av_s, av_r, eq_s, eq_r, gl_s, gl_r, ren_s, ren_r = [], [], [], [], [], [], [], []
        for idx in val_idx:
            i = int(idx)
            if i not in scores_by_idx:
                continue
            it = val_items[i]
            s5, r5 = scores_by_idx[i]
            gl_s.append(s5)
            gl_r.append(r5)
            if read_field(it, "origine") == "aveugle":
                av_s.append(s5)
                av_r.append(r5)
            else:
                eq_s.append(s5)
                eq_r.append(r5)
            if read_field(it, "renvoi_externe") == "oui":
                ren_s.append(s5)
                ren_r.append(r5)
        for src, dst in (
            (av_s, fold_s_av),
            (av_r, fold_r_av),
            (eq_s, fold_s_eq),
            (eq_r, fold_r_eq),
            (gl_s, fold_s_gl),
            (gl_r, fold_r_gl),
            (ren_s, fold_s_ren),
            (ren_r, fold_r_ren),
        ):
            if src:
                dst.append(sum(src) / len(src))

    case_counts = {label: 0 for label in CASE_6_LABELS}
    in_scope_total = 0
    for s5, r5 in scores_by_idx.values():
        in_scope_total += 1
        case_counts[
            classify_case_6(
                s5,
                r5,
                refusal_threshold=refusal_threshold,
                acceptable_threshold=acceptable_threshold,
            )
        ] += 1

    s_av_m, s_av_sd = _mean_std_pct(fold_s_av)
    r_av_m, r_av_sd = _mean_std_pct(fold_r_av)
    s_eq_m, s_eq_sd = _mean_std_pct(fold_s_eq)
    r_eq_m, r_eq_sd = _mean_std_pct(fold_r_eq)
    s_gl_m, s_gl_sd = _mean_std_pct(fold_s_gl)
    r_gl_m, r_gl_sd = _mean_std_pct(fold_r_gl)
    s_ren_m, s_ren_sd = _mean_std_pct(fold_s_ren)
    r_ren_m, r_ren_sd = _mean_std_pct(fold_r_ren)

    couv_insuff_pct = round(
        100.0 * case_counts["S1_Refus_CouvInsuff"] / max(1, in_scope_total), 1
    )

    return CVSummaryDTO(
        n_in_scope=in_scope_total,
        succes5_aveugle_mean=s_av_m,
        succes5_aveugle_std=s_av_sd,
        rappel5_aveugle_mean=r_av_m,
        rappel5_aveugle_std=r_av_sd,
        succes5_equipe_mean=s_eq_m,
        succes5_equipe_std=s_eq_sd,
        rappel5_equipe_mean=r_eq_m,
        rappel5_equipe_std=r_eq_sd,
        succes5_global_mean=s_gl_m,
        succes5_global_std=s_gl_sd,
        rappel5_global_mean=r_gl_m,
        rappel5_global_std=r_gl_sd,
        succes5_renvoi_mean=s_ren_m,
        succes5_renvoi_std=s_ren_sd,
        rappel5_renvoi_mean=r_ren_m,
        rappel5_renvoi_std=r_ren_sd,
        case_6_counts=case_counts,
        couverture_insuffisante_pct=couv_insuff_pct,
    )


def evaluate_retriever_cv(
    retriever: BaseRetriever,
    articles: Sequence[Any],
    val_items: Sequence[Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    top_k: int = DEFAULT_TOP_K,
    already_indexed: bool = False,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> CVSummaryDTO:
    """Indexe le moteur sur le corpus (si besoin) et évalue sur les plis StratifiedGroupKFold."""
    if not already_indexed:
        retriever.index(articles)
    scores_by_idx = compute_all_item_scores(retriever, val_items, top_k=top_k)
    return summarize_from_item_scores(
        val_items,
        scores_by_idx,
        folds,
        refusal_threshold=refusal_threshold,
        acceptable_threshold=acceptable_threshold,
    )


__all__ = [
    "CASE_6_LABELS",
    "assert_not_test_dataset",
    "build_group_ids",
    "classify_case_6",
    "compute_all_item_scores",
    "compute_subset_metrics",
    "evaluate_retriever_cv",
    "get_validation_folds",
    "read_field",
    "score_question_top_k",
    "summarize_from_item_scores",
]
