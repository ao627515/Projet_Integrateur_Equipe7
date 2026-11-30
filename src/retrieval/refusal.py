"""Décision et calibration hors-pli des seuils de refus hors champ et zone de doute."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.common.constants import DEFAULT_MAX_FALSE_REFUSAL_RATE, DEFAULT_TOP_K
from src.retrieval.base import BaseRetriever
from src.retrieval.representations import extract_question_text
from src.retrieval.schemas import RefusalReportDTO


@dataclass(frozen=True, slots=True)
class RefusalThresholds:
    """Trois seuils de décision : seuil bas τ_score, seuil haut τ_haut et marge minimale τ_marge."""

    tau_score: float
    tau_haut: float
    tau_marge: float


def _statut_champ(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item["statut_champ"])
    return str(getattr(item, "statut_champ"))


def effective_false_refusal_cap(max_false_refusal_rate: float, n_in_scope: int) -> float:
    """Ajuste le plafond d'entraînement d'un écart-type binomial sqrt(α(1-α)/n)."""
    alpha = float(np.clip(max_false_refusal_rate, 0.0, 1.0))
    if n_in_scope <= 0:
        return alpha
    margin = float(np.sqrt(alpha * (1.0 - alpha) / n_in_scope))
    return max(0.0, alpha - margin)


def decide_action(s1: float, delta_12: float, thresholds: RefusalThresholds) -> str:
    """Applique la règle à 3 zones : refus hors champ, doute ou réponse directe."""
    if s1 < thresholds.tau_score:
        return "refuser_hors_champ"
    if s1 < thresholds.tau_haut and delta_12 < thresholds.tau_marge:
        return "demander_clarification"
    return "repondre"


def _evaluate_refusal_records(
    records: list[tuple[float, float, str]],
    thresholds: RefusalThresholds,
) -> dict[str, float]:
    in_scope = [r for r in records if r[2] == "dans_le_champ"]
    out_scope = [r for r in records if r[2] == "hors_champ"]
    doubt = [r for r in records if r[2] == "doute"]

    refus_hc = sum(
        1 for s1, d12, _ in out_scope if decide_action(s1, d12, thresholds) != "repondre"
    )
    faux_refus = sum(
        1 for s1, d12, _ in in_scope if decide_action(s1, d12, thresholds) != "repondre"
    )
    clarif_doute = sum(
        1
        for s1, d12, _ in doubt
        if decide_action(s1, d12, thresholds) == "demander_clarification"
    )
    non_repondu_doute = sum(
        1 for s1, d12, _ in doubt if decide_action(s1, d12, thresholds) != "repondre"
    )

    return {
        "n_dans_le_champ": float(len(in_scope)),
        "n_hors_champ": float(len(out_scope)),
        "n_doute": float(len(doubt)),
        "refus_hors_champ_pct": 100.0 * refus_hc / max(1, len(out_scope)),
        "faux_refus_pct": 100.0 * faux_refus / max(1, len(in_scope)),
        "clarif_doute_pct": 100.0 * clarif_doute / max(1, len(doubt)),
        "prudence_doute_pct": 100.0 * non_repondu_doute / max(1, len(doubt)),
    }


def calibrate_thresholds(
    records_train: list[tuple[float, float, str]],
    max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE,
) -> RefusalThresholds:
    """Calibre τ_score, τ_haut, τ_marge sur le pli d'entraînement seul (sans fuite)."""
    in_s1 = [s1 for s1, _, st in records_train if st == "dans_le_champ"]
    all_s1 = [s1 for s1, _, _ in records_train]
    all_d12 = [d12 for _, d12, _ in records_train]
    if not in_s1 or not all_s1:
        return RefusalThresholds(0.0, 0.0, 0.0)

    tau_score_grid = sorted(
        {float(np.quantile(all_s1, q)) for q in np.linspace(0.05, 0.55, 19)}
        | {float(np.quantile(in_s1, q)) for q in (0.02, 0.05, 0.08, 0.10, 0.12)}
    )
    tau_haut_grid = sorted({float(np.quantile(in_s1, q)) for q in (0.30, 0.50, 0.70, 0.85)})
    tau_marge_grid = sorted(
        {0.0} | {float(np.quantile(all_d12, q)) for q in (0.10, 0.25, 0.40, 0.60)}
    )
    effective_max_fr = effective_false_refusal_cap(max_false_refusal_rate, len(in_s1))

    best_feasible: tuple[float, float, RefusalThresholds] | None = None
    best_fallback: tuple[float, float, RefusalThresholds] | None = None

    for tau_s in tau_score_grid:
        for tau_h in tau_haut_grid:
            if tau_h < tau_s:
                continue
            for tau_m in tau_marge_grid:
                cand = RefusalThresholds(tau_score=tau_s, tau_haut=tau_h, tau_marge=tau_m)
                metrics = _evaluate_refusal_records(records_train, cand)
                fr = metrics["faux_refus_pct"] / 100.0
                hc = metrics["refus_hors_champ_pct"] / 100.0
                pr_doute = metrics["prudence_doute_pct"] / 100.0
                utility = hc + 0.25 * pr_doute - 1.5 * fr
                if fr <= effective_max_fr:
                    key = (hc + 0.25 * pr_doute, -fr)
                    if best_feasible is None or key > (best_feasible[0], best_feasible[1]):
                        best_feasible = (key[0], key[1], cand)
                fb_key = (utility, -fr)
                if best_fallback is None or fb_key > (best_fallback[0], best_fallback[1]):
                    best_fallback = (fb_key[0], fb_key[1], cand)

    if best_feasible is not None:
        return best_feasible[2]
    if best_fallback is not None:
        return best_fallback[2]
    return RefusalThresholds(
        tau_score=float(np.quantile(in_s1, 0.10)),
        tau_haut=float(np.quantile(in_s1, 0.50)),
        tau_marge=float(np.quantile(all_d12, 0.25)),
    )


def evaluate_refusal_oof(
    retriever: BaseRetriever,
    val_items: Sequence[Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE,
    top_k: int = DEFAULT_TOP_K,
) -> RefusalReportDTO:
    """Calibre les seuils sur chaque pli train et mesure la performance hors-pli (OOF)."""
    all_records: list[tuple[float, float, str]] = []
    for it in val_items:
        res = retriever.search(extract_question_text(it), top_k=top_k)
        all_records.append((res.s1, res.delta_12, _statut_champ(it)))

    fold_metrics: list[dict[str, float]] = []
    calibrated_folds: list[RefusalThresholds] = []
    oof_decisions: list[tuple[float, float, str, RefusalThresholds]] = []

    for train_idx, val_idx in folds:
        train_rec = [all_records[int(i)] for i in train_idx]
        val_rec = [all_records[int(i)] for i in val_idx]
        thr = calibrate_thresholds(train_rec, max_false_refusal_rate=max_false_refusal_rate)
        calibrated_folds.append(thr)
        fold_metrics.append(_evaluate_refusal_records(val_rec, thr))
        for rec in val_rec:
            oof_decisions.append((rec[0], rec[1], rec[2], thr))

    oof_hc_total = sum(1 for _, _, st, _ in oof_decisions if st == "hors_champ")
    oof_hc_refused = sum(
        1
        for s1, d12, st, thr in oof_decisions
        if st == "hors_champ" and decide_action(s1, d12, thr) != "repondre"
    )
    oof_in_total = sum(1 for _, _, st, _ in oof_decisions if st == "dans_le_champ")
    oof_in_refused = sum(
        1
        for s1, d12, st, thr in oof_decisions
        if st == "dans_le_champ" and decide_action(s1, d12, thr) != "repondre"
    )
    oof_doubt_total = sum(1 for _, _, st, _ in oof_decisions if st == "doute")
    oof_doubt_clarif = sum(
        1
        for s1, d12, st, thr in oof_decisions
        if st == "doute" and decide_action(s1, d12, thr) == "demander_clarification"
    )
    oof_doubt_prudent = sum(
        1
        for s1, d12, st, thr in oof_decisions
        if st == "doute" and decide_action(s1, d12, thr) != "repondre"
    )

    return RefusalReportDTO(
        refus_hors_champ_oof_pct=round(100.0 * oof_hc_refused / max(1, oof_hc_total), 1),
        faux_refus_oof_pct=round(100.0 * oof_in_refused / max(1, oof_in_total), 1),
        clarif_doute_oof_pct=round(100.0 * oof_doubt_clarif / max(1, oof_doubt_total), 1),
        prudence_doute_oof_pct=round(100.0 * oof_doubt_prudent / max(1, oof_doubt_total), 1),
        tau_score_med=round(float(np.median([t.tau_score for t in calibrated_folds])), 4),
        tau_haut_med=round(float(np.median([t.tau_haut for t in calibrated_folds])), 4),
        tau_marge_med=round(float(np.median([t.tau_marge for t in calibrated_folds])), 4),
        fold_metrics=fold_metrics,
    )
