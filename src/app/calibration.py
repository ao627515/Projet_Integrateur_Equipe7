"""Calibration hors-pli du filtre amont Stage 1 et mesure des métriques."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.app.artifacts import extract_profile_stage1_features
from src.app.config import ProfileConfig, RetrieverBundle
from src.common.constants import (
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TOP_K,
)
from src.retrieval.base import build_search_result
from src.retrieval.evaluation import (
    get_validation_folds,
    score_question_top_k,
    summarize_from_item_scores,
)
from src.retrieval.refusal_benchmark import (
    calibrate_prob_thresholds,
    decide_prob_action,
    extract_statut_champ,
)
from src.retrieval.representations import extract_question_text


def _build_stage1_pipeline(c_reg: float) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(c_reg),
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=DEFAULT_RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_and_calibrate_stage1_pipeline(
    features: np.ndarray,
    statuts: Sequence[str],
    indices: Sequence[int],
    profile: ProfileConfig,
) -> tuple[Pipeline, float, float]:
    """Entraîne StandardScaler+LogisticRegression et calibre (tau_doute, tau_refus)."""
    fit_idx = [i for i in indices if statuts[i] in ("dans_le_champ", "hors_champ")]
    if not fit_idx:
        raise ValueError("Aucun exemple dans_le_champ/hors_champ pour entraîner Stage 1.")
    y_fit = np.array([1 if statuts[i] == "hors_champ" else 0 for i in fit_idx], dtype=int)
    if len(np.unique(y_fit)) < 2:
        raise ValueError("Les deux classes dans_le_champ et hors_champ sont requises.")

    clf = _build_stage1_pipeline(profile.stage1_c_reg)
    n_inner = min(DEFAULT_N_SPLITS, int(np.bincount(y_fit).min()))
    if n_inner >= 2:
        inner_cv = StratifiedKFold(
            n_splits=n_inner, shuffle=True, random_state=DEFAULT_RANDOM_STATE
        )
        oof_fit = cross_val_predict(
            clone(clf), features[fit_idx], y_fit, cv=inner_cv, method="predict_proba"
        )[:, 1]
    else:
        clf.fit(features[fit_idx], y_fit)
        oof_fit = clf.predict_proba(features[fit_idx])[:, 1]

    clf.fit(features[fit_idx], y_fit)
    fit_map = {idx: float(p) for idx, p in zip(fit_idx, oof_fit)}
    p_train = np.array(
        [
            fit_map[i] if i in fit_map else float(clf.predict_proba(features[i : i + 1])[0, 1])
            for i in indices
        ],
        dtype=float,
    )
    tau_doute, tau_refus = calibrate_prob_thresholds(
        p_train,
        [statuts[i] for i in indices],
        profile.stage1_max_false_refusal_rate,
    )
    return clf, float(tau_doute), float(tau_refus)


def resolve_validation_folds(
    validation_items: Sequence[Any],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construit des plis StratifiedGroupKFold (avec repli sur petits jeux)."""
    n_items = len(validation_items)
    n_splits = min(DEFAULT_N_SPLITS, max(2, n_items // 2))
    try:
        return get_validation_folds(
            validation_items, n_splits=n_splits, random_state=DEFAULT_RANDOM_STATE
        )
    except ValueError:
        statuts = [extract_statut_champ(it) for it in validation_items]
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
        return [(tr, va) for tr, va in cv.split(np.zeros(n_items), statuts)]


def extract_validation_signals(
    validation_items: Sequence[Any],
    bundle: RetrieverBundle,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Extrait les signaux Stage 1 et mesure rappel@5 et latences sur validation."""
    statuts = [extract_statut_champ(it) for it in validation_items]
    schema = bundle.profile.feature_schema
    q_texts = [extract_question_text(it) for it in validation_items]

    dense_list: list[np.ndarray] | None = [] if bundle.dense_retriever is not None else None
    bm25_list: list[np.ndarray] = []
    rerank_list: list[np.ndarray] | None = [] if bundle.rerank_retriever is not None else None
    active_scores_by_q: list[tuple[list[int], np.ndarray]] = []
    latencies_ms: list[float] = []

    for q_text in q_texts:
        t0 = time.perf_counter()
        b_nums, b_sc = bundle.bm25_retriever.score_all(q_text)
        bm25_list.append(b_sc)

        if bundle.dense_retriever is not None and dense_list is not None:
            _, d_sc = bundle.dense_retriever.score_all(q_text)
            dense_list.append(d_sc)

        if bundle.rerank_retriever is not None and bundle.hybrid_retriever is not None:
            # Pré-remplit le cache de fusion avant de libérer le modèle dense de la VRAM.
            a_nums, a_sc = bundle.hybrid_retriever.score_all(q_text)
        else:
            a_nums, a_sc = (
                bundle.hybrid_retriever.score_all(q_text)
                if bundle.hybrid_retriever is not None
                else (b_nums, b_sc)
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        active_scores_by_q.append((a_nums, a_sc))

    if bundle.rerank_retriever is not None and rerank_list is not None:
        if bundle.dense_retriever is not None:
            bundle.dense_retriever.release()
        latencies_ms.clear()
        for idx_q, q_text in enumerate(q_texts):
            t0 = time.perf_counter()
            r_nums, r_sc = bundle.rerank_retriever.score_all(q_text)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            rerank_list.append(r_sc)
            active_scores_by_q[idx_q] = (r_nums, r_sc)
        bundle.rerank_retriever.release()

    rows = [
        extract_profile_stage1_features(
            schema,
            bm25_scores=bm25_list[i],
            dense_scores=dense_list[i] if dense_list is not None else None,
            rerank_scores=rerank_list[i] if rerank_list is not None else None,
        )
        for i in range(len(validation_items))
    ]
    features = np.vstack(rows)

    item_scores: dict[int, tuple[float, float]] = {}
    for idx, item in enumerate(validation_items):
        if statuts[idx] != "dans_le_champ":
            continue
        nums, sc = active_scores_by_q[idx]
        res = build_search_result(nums, sc, top_k=DEFAULT_TOP_K)
        item_scores[idx] = score_question_top_k(item, res.top_numeros)

    cv_summary = summarize_from_item_scores(validation_items, item_scores, folds)
    lat_arr = np.asarray(latencies_ms, dtype=float)
    metrics = {
        "rappel5_aveugle_pct": cv_summary.rappel5_aveugle_mean,
        "succes5_aveugle_pct": cv_summary.succes5_aveugle_mean,
        "rappel5_global_pct": cv_summary.rappel5_global_mean,
        "succes5_global_pct": cv_summary.succes5_global_mean,
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2) if len(lat_arr) else 0.0,
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2) if len(lat_arr) else 0.0,
    }
    return features, statuts, metrics


def evaluate_stage1_oof(
    features: np.ndarray,
    statuts: Sequence[str],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    profile: ProfileConfig,
) -> dict[str, float]:
    """Calcule les taux OOF (refus HC, faux refus, prudence doute, AUC) du filtre amont."""
    oof_probs: dict[int, float] = {}
    oof_actions: dict[int, str] = {}
    for train_idx, val_idx in folds:
        clf_f, td, tr = fit_and_calibrate_stage1_pipeline(
            features, statuts, [int(i) for i in train_idx], profile
        )
        va_list = [int(i) for i in val_idx]
        probs_va = clf_f.predict_proba(features[va_list])[:, 1]
        for idx, prob in zip(va_list, probs_va):
            oof_probs[idx] = float(prob)
            oof_actions[idx] = decide_prob_action(float(prob), td, tr)

    in_idx = [i for i, st in enumerate(statuts) if st == "dans_le_champ"]
    hc_idx = [i for i, st in enumerate(statuts) if st == "hors_champ"]
    dt_idx = [i for i, st in enumerate(statuts) if st == "doute"]
    fr_pct = 100.0 * sum(oof_actions[i] != "repondre" for i in in_idx) / max(1, len(in_idx))
    hc_pct = 100.0 * sum(oof_actions[i] != "repondre" for i in hc_idx) / max(1, len(hc_idx))
    dt_pct = 100.0 * sum(oof_actions[i] != "repondre" for i in dt_idx) / max(1, len(dt_idx))

    bin_idx = in_idx + hc_idx
    auc_val = 0.0
    if in_idx and hc_idx:
        y_true = np.array([1 if statuts[i] == "hors_champ" else 0 for i in bin_idx], dtype=int)
        y_score = np.array([oof_probs[i] for i in bin_idx], dtype=float)
        auc_val = float(roc_auc_score(y_true, y_score))

    return {
        "refus_hors_champ_oof_pct": round(hc_pct, 1),
        "faux_refus_oof_pct": round(fr_pct, 1),
        "prudence_doute_oof_pct": round(dt_pct, 1),
        "auc_roc_oof": round(auc_val, 3),
    }


__all__ = [
    "evaluate_stage1_oof",
    "extract_validation_signals",
    "fit_and_calibrate_stage1_pipeline",
    "resolve_validation_folds",
]
