"""Sélection et réglage des hyperparamètres hors-pli (OOF) sans fuite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from src.common.constants import (
    DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    DEFAULT_TOP_K,
)
from src.retrieval.base import BaseRetriever
from src.retrieval.evaluation import (
    compute_all_item_scores,
    compute_subset_metrics,
    read_field,
    summarize_from_item_scores,
)
from src.retrieval.schemas import CVSummaryDTO


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Résultat interne d'une recherche d'hyperparamètres hors-pli."""

    oof_summary: CVSummaryDTO
    chosen_per_fold: tuple[dict[str, Any], ...]
    best_overall_label: str
    best_overall_retriever: BaseRetriever
    best_overall_summary: CVSummaryDTO
    n_candidates: int
    candidate_summaries: tuple[tuple[str, CVSummaryDTO], ...] = ()


def tune_candidates_oof(
    candidates: Sequence[tuple[str, Callable[[], BaseRetriever]]],
    articles: Sequence[Any],
    val_items: Sequence[Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    top_k: int = DEFAULT_TOP_K,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> TuningResult:
    """Sélectionne les meilleurs hyperparamètres sur 4 plis et évalue hors-pli sur le 5e."""
    cand_scores: list[tuple[str, BaseRetriever, dict[int, tuple[float, float]]]] = []
    for label, factory in candidates:
        ret = factory()
        ret.index(articles)
        cand_scores.append((label, ret, compute_all_item_scores(ret, val_items, top_k=top_k)))

    oof_scores: dict[int, tuple[float, float]] = {}
    chosen_per_fold: list[dict[str, Any]] = []

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        train_set = {int(i) for i in train_idx}
        best_tuple: tuple[tuple[float, float, float], str, dict[int, tuple[float, float]]] | None = None

        for label, _, sc_map in cand_scores:
            av_pairs = [
                (val_items[i], sc_map[i][0], sc_map[i][1])
                for i in train_set
                if i in sc_map and read_field(val_items[i], "origine") == "aveugle"
            ]
            gl_pairs = [(val_items[i], sc_map[i][0], sc_map[i][1]) for i in train_set if i in sc_map]
            av_m = compute_subset_metrics(av_pairs)
            gl_m = compute_subset_metrics(gl_pairs)
            score_key = (
                av_m["rappel5"] + av_m["succes5"],
                av_m["rappel5"],
                gl_m["rappel5"],
            )
            if best_tuple is None or score_key > best_tuple[0]:
                best_tuple = (score_key, label, sc_map)

        assert best_tuple is not None
        _, best_label, best_sc_map = best_tuple
        chosen_per_fold.append({"fold": fold_id, "selected_params": best_label})
        for idx in val_idx:
            i = int(idx)
            if i in best_sc_map:
                oof_scores[i] = best_sc_map[i]

    oof_summary = summarize_from_item_scores(
        val_items,
        oof_scores,
        folds,
        refusal_threshold=refusal_threshold,
        acceptable_threshold=acceptable_threshold,
    )

    full_ranking: list[tuple[tuple[float, float], str, BaseRetriever, CVSummaryDTO]] = []
    ordered_summaries: list[tuple[str, CVSummaryDTO]] = []
    for label, ret, sc_map in cand_scores:
        summary = summarize_from_item_scores(
            val_items,
            sc_map,
            folds,
            refusal_threshold=refusal_threshold,
            acceptable_threshold=acceptable_threshold,
        )
        ordered_summaries.append((label, summary))
        key = (
            summary.rappel5_aveugle_mean + summary.succes5_aveugle_mean,
            summary.rappel5_aveugle_mean,
        )
        full_ranking.append((key, label, ret, summary))
    full_ranking.sort(key=lambda row: row[0], reverse=True)
    _, best_overall_label, best_overall_retriever, best_overall_summary = full_ranking[0]

    return TuningResult(
        oof_summary=oof_summary,
        chosen_per_fold=tuple(chosen_per_fold),
        best_overall_label=best_overall_label,
        best_overall_retriever=best_overall_retriever,
        best_overall_summary=best_overall_summary,
        n_candidates=len(candidates),
        candidate_summaries=tuple(ordered_summaries),
    )


__all__ = ["TuningResult", "tune_candidates_oof"]
