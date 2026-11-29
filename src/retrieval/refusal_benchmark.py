"""Protocole d'ablation hors-pli pour comparer les stratégies de détection du hors champ."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.constants import (
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TOP_K,
)
from src.retrieval.base import BaseRetriever
from src.retrieval.refusal import RefusalThresholds, evaluate_refusal_oof
from src.retrieval.representations import extract_question_text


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


def _statut_champ(item: Any) -> str:
    return str(item["statut_champ"] if isinstance(item, Mapping) else getattr(item, "statut_champ"))


def _distribution_stats(scores: np.ndarray) -> tuple[float, float, float, float, float, float]:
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
        d_s1, d_s2, d_s5, d_d12, d_m5, d_z1 = _distribution_stats(d_scores)
        d_desc = np.sort(d_scores)[::-1]
        d_std20 = float(d_desc[:20].std(ddof=0)) if len(d_desc) >= 2 else 0.0

        _, b_scores = bm25_ref.score_all(q)
        b_s1, _, _, b_d12, _, b_z1 = _distribution_stats(b_scores)

        t1 = time.perf_counter()
        _, c_scores = rerank_retriever.score_all(q)
        rerank_times.append((time.perf_counter() - t1) * 1000.0)
        pos_c = np.sort(c_scores[c_scores > 0.0])[::-1] if np.any(c_scores > 0.0) else np.zeros(1)
        c_s1 = float(pos_c[0])
        c_s2 = float(pos_c[1]) if len(pos_c) > 1 else c_s1
        c_s5 = float(pos_c[min(4, len(pos_c) - 1)])
        c_m5 = float(pos_c[:5].mean())
        c_std = float(pos_c.std(ddof=0)) if len(pos_c) >= 2 else 0.0

        row_base = [d_s1, d_s2, d_s5, d_d12, d_s1 - d_s5, d_m5, d_std20, d_z1, b_s1, b_d12, b_z1]
        row_ce = row_base + [c_s1, c_s2, c_s1 - c_s2, c_s1 - c_s5, c_m5, c_std]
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


def _calibrate_prob_thresholds(
    probs_train: np.ndarray,
    statuts_train: Sequence[str],
    max_false_refusal_rate: float,
) -> tuple[float, float]:
    """Calibre sur le pli train les seuils (tau_refus, tau_doute) sur P(hors_champ)."""
    in_mask = np.array([st == "dans_le_champ" for st in statuts_train])
    hc_mask = np.array([st == "hors_champ" for st in statuts_train])
    dt_mask = np.array([st == "doute" for st in statuts_train])

    p_in = probs_train[in_mask]
    if len(p_in) == 0:
        return 0.5, 0.5

    grid = sorted({float(q) for q in np.linspace(0.05, 0.95, 37)} | {float(np.quantile(p_in, q)) for q in (0.85, 0.90, 0.92, 0.95)})
    best_feasible: tuple[tuple[float, float], float] | None = None
    best_fallback: tuple[float, float] | None = None

    for thr in grid:
        fr = float(np.mean(p_in >= thr))
        hc = float(np.mean(probs_train[hc_mask] >= thr)) if np.any(hc_mask) else 0.0
        dt = float(np.mean(probs_train[dt_mask] >= thr)) if np.any(dt_mask) else 0.0
        if fr <= max_false_refusal_rate:
            key = (hc + 0.20 * dt, -fr)
            if best_feasible is None or key > best_feasible[0]:
                best_feasible = (key, thr)
        util = hc - 1.5 * fr
        if best_fallback is None or util > best_fallback[0]:
            best_fallback = (util, thr)

    tau_doute = best_feasible[1] if best_feasible is not None else (best_fallback[1] if best_fallback else 0.5)
    return float(tau_doute), float(tau_doute)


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
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        clf.fit(features[fit_idx], y_fit)
        p_train = clf.predict_proba(features[tr_list])[:, 1]
        _, tau_doute = _calibrate_prob_thresholds(
            p_train,
            [statuts[i] for i in tr_list],
            max_false_refusal_rate=max_false_refusal_rate,
        )

        va_list = [int(i) for i in val_idx]
        p_val = clf.predict_proba(features[va_list])[:, 1]
        for idx, prob in zip(va_list, p_val):
            oof_scores[idx] = float(prob)
            oof_refused[idx] = bool(prob >= tau_doute)

    return _build_benchmark_row(method_name, statuts, oof_scores, oof_refused, latency_ms)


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
            oof_scores[i] = float(-s1)
            oof_refused[i] = decide_action(s1, d12, thr) != "repondre"

    row = _build_benchmark_row(method_name, statuts, oof_scores, oof_refused, latency_ms)
    return RefusalBenchmarkRow(
        method=row.method,
        refus_hors_champ_oof_pct=report.refus_hors_champ_oof_pct,
        faux_refus_oof_pct=report.faux_refus_oof_pct,
        prudence_doute_oof_pct=report.prudence_doute_oof_pct,
        auc_roc_oof=row.auc_roc_oof,
        latency_ms=row.latency_ms,
        fpr=row.fpr,
        tpr=row.tpr,
    )


def _build_benchmark_row(
    method_name: str,
    statuts: Sequence[str],
    oof_scores: dict[int, float],
    oof_refused: dict[int, bool],
    latency_ms: float,
) -> RefusalBenchmarkRow:
    hc_idx = [i for i, st in enumerate(statuts) if st == "hors_champ"]
    in_idx = [i for i, st in enumerate(statuts) if st == "dans_le_champ"]
    dt_idx = [i for i, st in enumerate(statuts) if st == "doute"]

    hc_pct = round(100.0 * sum(1 for i in hc_idx if oof_refused[i]) / max(1, len(hc_idx)), 1)
    fr_pct = round(100.0 * sum(1 for i in in_idx if oof_refused[i]) / max(1, len(in_idx)), 1)
    dt_pct = round(100.0 * sum(1 for i in dt_idx if oof_refused[i]) / max(1, len(dt_idx)), 1)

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


__all__ = ["RefusalBenchmarkRow", "run_refusal_ablation_oof"]
