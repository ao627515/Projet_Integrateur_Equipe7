"""Protocole d'ablation hors-pli pour comparer les stratégies de détection du hors champ."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.constants import (
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TOP_K,
)
from src.retrieval.base import BaseRetriever
from src.retrieval.refusal import (
    RefusalThresholds,
    effective_false_refusal_cap,
    evaluate_refusal_oof,
)
from src.retrieval.representations import extract_question_text


STATUT_LABELS: tuple[str, ...] = ("dans_le_champ", "doute", "hors_champ")
ACTION_LABELS: tuple[str, ...] = ("repondre", "demander_clarification", "refuser_hors_champ")


@dataclass(frozen=True, slots=True)
class RefusalBenchmarkRow:
    """Résultat OOF d'une méthode de détection du hors champ et de la zone de doute."""

    method: str
    refus_hors_champ_oof_pct: float
    faux_refus_oof_pct: float
    prudence_doute_oof_pct: float
    auc_roc_oof: float
    latency_ms: float
    fpr: tuple[float, ...]
    tpr: tuple[float, ...]
    clarif_doute_oof_pct: float = 0.0
    confusion_3x3: tuple[tuple[int, int, int], ...] = ()
    tau_doute_med: float | None = None
    tau_refus_med: float | None = None
    oof_scores_by_statut: tuple[tuple[str, tuple[float, ...]], ...] = ()


def decide_prob_action(prob: float, tau_doute: float, tau_refus: float) -> str:
    """Applique la règle à 3 zones sur P(hors_champ) : refus, clarification ou réponse."""
    if prob >= tau_refus:
        return "refuser_hors_champ"
    if prob >= tau_doute:
        return "demander_clarification"
    return "repondre"


def extract_statut_champ(item: Any) -> str:
    """Extrait le champ statut_champ depuis un dictionnaire ou un DTO."""
    return str(item["statut_champ"] if isinstance(item, Mapping) else getattr(item, "statut_champ"))


_statut_champ = extract_statut_champ


def distribution_stats(scores: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Calcule (s1, s2, s5, delta_12, mean_top5, z_s1) à partir d'un vecteur de scores."""
    arr = np.asarray(scores, dtype=float)
    desc = np.sort(arr)[::-1]
    s1 = float(desc[0]) if len(desc) > 0 else 0.0
    s2 = float(desc[1]) if len(desc) > 1 else s1
    s5 = float(desc[min(4, len(desc) - 1)]) if len(desc) > 0 else 0.0
    mean_top5 = float(desc[:5].mean()) if len(desc) > 0 else 0.0
    mean_all = float(arr.mean()) if len(arr) > 0 else 0.0
    std_all = float(arr.std(ddof=0)) if len(arr) > 0 else 0.0
    z_s1 = (s1 - mean_all) / max(std_all, 1e-6)
    return s1, s2, s5, s1 - s2, mean_top5, z_s1


def _build_question_features(
    val_items: Sequence[Any],
    dense_ref: BaseRetriever,
    bm25_ref: BaseRetriever,
    rerank_retriever: BaseRetriever,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float]]:
    """Extrait les signaux numériques par question et mesure les latences moyennes."""
    base_feats: list[list[float]] = []
    ce_feats: list[list[float]] = []
    statuts: list[str] = []

    dense_times: list[float] = []
    rerank_times: list[float] = []

    items_iter: Any = val_items
    if len(val_items) > 10:
        try:
            from tqdm.auto import tqdm

            items_iter = tqdm(
                val_items,
                total=len(val_items),
                desc="Ablation refus (Cross-Encoder)",
                leave=False,
            )
        except ImportError:
            pass

    for it in items_iter:
        q = extract_question_text(it)
        statuts.append(_statut_champ(it))

        t0 = time.perf_counter()
        _, d_scores = dense_ref.score_all(q)
        dense_times.append((time.perf_counter() - t0) * 1000.0)
        d_s1, _, _, d_d12, d_m5, d_z1 = _distribution_stats(d_scores)

        _, b_scores = bm25_ref.score_all(q)
        b_s1, _, _, _, _, b_z1 = _distribution_stats(b_scores)

        t1 = time.perf_counter()
        _, c_scores = rerank_retriever.score_all(q)
        rerank_times.append((time.perf_counter() - t1) * 1000.0)
        pos_c = np.sort(c_scores[c_scores > 0.0])[::-1] if np.any(c_scores > 0.0) else np.zeros(1)
        pos_c_clip = np.clip(pos_c, 1e-6, 1.0 - 1e-6)
        ce_logits = np.log(pos_c_clip / (1.0 - pos_c_clip))
        c_l1 = float(ce_logits[0])
        c_l2 = float(ce_logits[1]) if len(ce_logits) > 1 else c_l1
        c_lm5 = float(ce_logits[:5].mean())

        row_base = [d_s1, d_d12, d_m5, d_z1, b_s1, b_z1]
        row_ce = [d_s1, d_z1, b_z1, c_l1, c_l1 - c_l2, c_lm5]
        base_feats.append(row_base)
        ce_feats.append(row_ce)

    latencies = {
        "dense_ms": float(np.mean(dense_times)) if dense_times else 0.0,
        "rerank_ms": float(np.mean(rerank_times)) if rerank_times else 0.0,
    }
    return (
        np.asarray(base_feats, dtype=float),
        np.asarray(ce_feats, dtype=float),
        statuts,
        latencies,
    )


def calibrate_prob_thresholds(
    probs_train: np.ndarray,
    statuts_train: Sequence[str],
    max_false_refusal_rate: float,
) -> tuple[float, float]:
    """Calibre sur le pli train les seuils (tau_doute, tau_refus) sur P(hors_champ)."""
    in_mask = np.array([st == "dans_le_champ" for st in statuts_train])
    hc_mask = np.array([st == "hors_champ" for st in statuts_train])
    dt_mask = np.array([st == "doute" for st in statuts_train])

    p_in = probs_train[in_mask]
    if len(p_in) == 0:
        return 0.5, 0.5

    effective_max_fr = effective_false_refusal_cap(max_false_refusal_rate, len(p_in))
    grid = sorted(
        {float(q) for q in np.linspace(0.05, 0.95, 37)}
        | {float(np.quantile(p_in, q)) for q in np.linspace(0.85, 0.98, 14)}
    )
    best_feasible: tuple[tuple[float, float], float] | None = None
    best_fallback: tuple[float, float] | None = None

    for thr in grid:
        fr = float(np.mean(p_in >= thr))
        hc = float(np.mean(probs_train[hc_mask] >= thr)) if np.any(hc_mask) else 0.0
        dt = float(np.mean(probs_train[dt_mask] >= thr)) if np.any(dt_mask) else 0.0
        if fr <= effective_max_fr:
            key = (hc + 0.20 * dt, -fr)
            if best_feasible is None or key > best_feasible[0]:
                best_feasible = (key, thr)
        util = hc - 1.5 * fr
        if best_fallback is None or util > best_fallback[0]:
            best_fallback = (util, thr)

    tau_doute = best_feasible[1] if best_feasible is not None else (best_fallback[1] if best_fallback else 0.5)

    p_hc = probs_train[hc_mask]
    p_dt = probs_train[dt_mask]
    best_refus: tuple[tuple[float, float], float] | None = None
    for thr_r in grid:
        if thr_r < tau_doute:
            continue
        hc_franc = float(np.mean(p_hc >= thr_r)) if np.any(hc_mask) else 0.0
        dt_clarif = float(np.mean((p_dt >= tau_doute) & (p_dt < thr_r))) if np.any(dt_mask) else 0.0
        fr_franc = float(np.mean(p_in >= thr_r))
        sep_key = (hc_franc + 0.5 * dt_clarif - 0.5 * fr_franc, -thr_r)
        if best_refus is None or sep_key > best_refus[0]:
            best_refus = (sep_key, thr_r)

    tau_refus = best_refus[1] if best_refus is not None else tau_doute
    return float(tau_doute), float(tau_refus)


def _evaluate_classifier_oof(
    method_name: str,
    features: np.ndarray,
    statuts: Sequence[str],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    max_false_refusal_rate: float,
    latency_ms: float,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> RefusalBenchmarkRow:
    """Entraîne et calibre hors-pli une régression logistique multi-signaux sans fuite."""
    oof_scores: dict[int, float] = {}
    oof_refused: dict[int, bool] = {}
    oof_clarif: dict[int, bool] = {}
    oof_actions: dict[int, str] = {}
    fold_taus_doute: list[float] = []
    fold_taus_refus: list[float] = []

    for train_idx, val_idx in folds:
        tr_list = [int(i) for i in train_idx]
        fit_idx = [i for i in tr_list if statuts[i] in ("dans_le_champ", "hors_champ")]
        y_fit = np.array([1 if statuts[i] == "hors_champ" else 0 for i in fit_idx], dtype=int)

        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        n_inner = min(5, int(np.bincount(y_fit).min())) if len(np.unique(y_fit)) == 2 else 0
        if n_inner >= 2:
            inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
            oof_fit_probs = cross_val_predict(
                clone(clf),
                features[fit_idx],
                y_fit,
                cv=inner_cv,
                method="predict_proba",
            )[:, 1]
        else:
            clf.fit(features[fit_idx], y_fit)
            oof_fit_probs = clf.predict_proba(features[fit_idx])[:, 1]

        clf.fit(features[fit_idx], y_fit)
        fit_prob_map = {idx: float(prob) for idx, prob in zip(fit_idx, oof_fit_probs)}
        p_train = np.array(
            [
                fit_prob_map[i]
                if i in fit_prob_map
                else float(clf.predict_proba(features[i : i + 1])[0, 1])
                for i in tr_list
            ],
            dtype=float,
        )
        tau_doute, tau_refus = _calibrate_prob_thresholds(
            p_train,
            [statuts[i] for i in tr_list],
            max_false_refusal_rate=max_false_refusal_rate,
        )
        fold_taus_doute.append(tau_doute)
        fold_taus_refus.append(tau_refus)

        va_list = [int(i) for i in val_idx]
        p_val = clf.predict_proba(features[va_list])[:, 1]
        for idx, prob in zip(va_list, p_val):
            action = decide_prob_action(float(prob), tau_doute, tau_refus)
            oof_scores[idx] = float(prob)
            oof_refused[idx] = action != "repondre"
            oof_clarif[idx] = action == "demander_clarification"
            oof_actions[idx] = action

    tau_doute_med = round(float(np.median(fold_taus_doute)), 4) if fold_taus_doute else None
    tau_refus_med = round(float(np.median(fold_taus_refus)), 4) if fold_taus_refus else None

    return _build_benchmark_row(
        method_name,
        statuts,
        oof_scores,
        oof_refused,
        latency_ms,
        oof_clarif=oof_clarif,
        oof_actions=oof_actions,
        tau_doute_med=tau_doute_med,
        tau_refus_med=tau_refus_med,
    )


def _evaluate_score_rule_oof(
    method_name: str,
    retriever: BaseRetriever,
    val_items: Sequence[Any],
    statuts: Sequence[str],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    max_false_refusal_rate: float,
    top_k: int,
    latency_ms: float,
) -> RefusalBenchmarkRow:
    """Évalue hors-pli le seuillage (tau_score, tau_haut, tau_marge) sur s1 et delta_12."""
    report = evaluate_refusal_oof(
        retriever,
        val_items,
        folds,
        max_false_refusal_rate=max_false_refusal_rate,
        top_k=top_k,
    )
    oof_scores: dict[int, float] = {}
    oof_refused: dict[int, bool] = {}
    oof_clarif: dict[int, bool] = {}
    oof_actions: dict[int, str] = {}

    from src.retrieval.refusal import calibrate_thresholds, decide_action

    records: list[tuple[float, float, str]] = []
    for it in val_items:
        res = retriever.search(extract_question_text(it), top_k=top_k)
        records.append((res.s1, res.delta_12, _statut_champ(it)))

    for train_idx, val_idx in folds:
        thr: RefusalThresholds = calibrate_thresholds(
            [records[int(i)] for i in train_idx],
            max_false_refusal_rate=max_false_refusal_rate,
        )
        for idx in val_idx:
            i = int(idx)
            s1, d12, _ = records[i]
            action = decide_action(s1, d12, thr)
            oof_scores[i] = float(-s1)
            oof_refused[i] = action != "repondre"
            oof_clarif[i] = action == "demander_clarification"
            oof_actions[i] = action

    row = _build_benchmark_row(
        method_name,
        statuts,
        oof_scores,
        oof_refused,
        latency_ms,
        oof_clarif=oof_clarif,
        oof_actions=oof_actions,
    )
    return RefusalBenchmarkRow(
        method=row.method,
        refus_hors_champ_oof_pct=report.refus_hors_champ_oof_pct,
        faux_refus_oof_pct=report.faux_refus_oof_pct,
        prudence_doute_oof_pct=report.prudence_doute_oof_pct,
        auc_roc_oof=row.auc_roc_oof,
        latency_ms=row.latency_ms,
        fpr=row.fpr,
        tpr=row.tpr,
        clarif_doute_oof_pct=report.clarif_doute_oof_pct,
        confusion_3x3=row.confusion_3x3,
        oof_scores_by_statut=row.oof_scores_by_statut,
    )


def _build_benchmark_row(
    method_name: str,
    statuts: Sequence[str],
    oof_scores: dict[int, float],
    oof_refused: dict[int, bool],
    latency_ms: float,
    oof_clarif: dict[int, bool] | None = None,
    oof_actions: dict[int, str] | None = None,
    tau_doute_med: float | None = None,
    tau_refus_med: float | None = None,
) -> RefusalBenchmarkRow:
    hc_idx = [i for i, st in enumerate(statuts) if st == "hors_champ"]
    in_idx = [i for i, st in enumerate(statuts) if st == "dans_le_champ"]
    dt_idx = [i for i, st in enumerate(statuts) if st == "doute"]

    hc_pct = round(100.0 * sum(1 for i in hc_idx if oof_refused[i]) / max(1, len(hc_idx)), 1)
    fr_pct = round(100.0 * sum(1 for i in in_idx if oof_refused[i]) / max(1, len(in_idx)), 1)
    dt_pct = round(100.0 * sum(1 for i in dt_idx if oof_refused[i]) / max(1, len(dt_idx)), 1)
    clarif_pct = (
        round(100.0 * sum(1 for i in dt_idx if oof_clarif[i]) / max(1, len(dt_idx)), 1)
        if oof_clarif is not None
        else 0.0
    )

    confusion_3x3: tuple[tuple[int, int, int], ...] = ()
    if oof_actions is not None:
        confusion_3x3 = tuple(
            (
                sum(1 for i, st in enumerate(statuts) if st == st_lbl and oof_actions.get(i) == ACTION_LABELS[0]),
                sum(1 for i, st in enumerate(statuts) if st == st_lbl and oof_actions.get(i) == ACTION_LABELS[1]),
                sum(1 for i, st in enumerate(statuts) if st == st_lbl and oof_actions.get(i) == ACTION_LABELS[2]),
            )
            for st_lbl in STATUT_LABELS
        )

    oof_scores_by_statut = tuple(
        (
            st_lbl,
            tuple(float(oof_scores[i]) for i, st in enumerate(statuts) if st == st_lbl and i in oof_scores),
        )
        for st_lbl in STATUT_LABELS
    )

    roc_idx = hc_idx + in_idx
    y_true = np.array([1 if statuts[i] == "hors_champ" else 0 for i in roc_idx], dtype=int)
    y_score = np.array([oof_scores[i] for i in roc_idx], dtype=float)
    if len(np.unique(y_true)) == 2:
        auc_val = round(float(roc_auc_score(y_true, y_score)), 3)
        fpr, tpr, _ = roc_curve(y_true, y_score)
    else:
        auc_val = 0.5
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    return RefusalBenchmarkRow(
        method=method_name,
        refus_hors_champ_oof_pct=hc_pct,
        faux_refus_oof_pct=fr_pct,
        prudence_doute_oof_pct=dt_pct,
        auc_roc_oof=auc_val,
        latency_ms=round(latency_ms, 1),
        fpr=tuple(float(v) for v in fpr),
        tpr=tuple(float(v) for v in tpr),
        clarif_doute_oof_pct=clarif_pct,
        confusion_3x3=confusion_3x3,
        tau_doute_med=tau_doute_med,
        tau_refus_med=tau_refus_med,
        oof_scores_by_statut=oof_scores_by_statut,
    )


def run_refusal_ablation_oof(
    base_retriever: BaseRetriever,
    dense_ref: BaseRetriever,
    bm25_ref: BaseRetriever,
    rerank_retriever: BaseRetriever,
    articles: Sequence[Any],
    val_items: Sequence[Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE,
    top_k: int = DEFAULT_TOP_K,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[RefusalBenchmarkRow]:
    """Compare hors-pli les stratégies A (cosinus), B (multi-signaux) et C (cross-encoder)."""
    dense_ref.index(articles)
    bm25_ref.index(articles)
    base_retriever.index(articles)
    rerank_retriever.index(articles)

    x_base, x_ce, statuts, latencies = _build_question_features(
        val_items,
        dense_ref=dense_ref,
        bm25_ref=bm25_ref,
        rerank_retriever=rerank_retriever,
    )

    dense_ms = latencies["dense_ms"]
    total_ce_ms = dense_ms + latencies["rerank_ms"]

    row_a = _evaluate_score_rule_oof(
        "A. Seuillage cosinus bi-encodeur (ref.)",
        base_retriever,
        val_items,
        statuts,
        folds,
        max_false_refusal_rate=max_false_refusal_rate,
        top_k=top_k,
        latency_ms=dense_ms,
    )
    row_b = _evaluate_classifier_oof(
        "B. Filtre multi-signaux OOF (sans CE)",
        x_base,
        statuts,
        folds,
        max_false_refusal_rate=max_false_refusal_rate,
        latency_ms=dense_ms,
        random_state=random_state,
    )
    row_c = _evaluate_score_rule_oof(
        "C. Cross-Encoder seul (s1, delta12)",
        rerank_retriever,
        val_items,
        statuts,
        folds,
        max_false_refusal_rate=max_false_refusal_rate,
        top_k=top_k,
        latency_ms=total_ce_ms,
    )
    row_d = _evaluate_classifier_oof(
        "D. Cross-Encoder + Multi-signaux OOF",
        x_ce,
        statuts,
        folds,
        max_false_refusal_rate=max_false_refusal_rate,
        latency_ms=total_ce_ms,
        random_state=random_state,
    )
    return [row_a, row_b, row_c, row_d]


_calibrate_prob_thresholds = calibrate_prob_thresholds
_distribution_stats = distribution_stats


__all__ = [
    "ACTION_LABELS",
    "RefusalBenchmarkRow",
    "STATUT_LABELS",
    "calibrate_prob_thresholds",
    "decide_prob_action",
    "distribution_stats",
    "extract_statut_champ",
    "run_refusal_ablation_oof",
]
