"""Recalibrage hors-pli optimisé du filtre amont de refus sur les plis du J4 (Jalon J6).

Amélioration motivée par l'analyse des erreurs du J5 : sur ``test.json``, 4 des 8 faux refus
provenaient du filtre amont (``Stage1RefusalFilter``) alors que le bon article était trouvé
(rang 1 pour 3 d'entre eux), tandis que les 4 autres provenaient du LLM sur des questions dont
l'article principal manquait dans le top-15 (0 faux refus LLM lorsque le bon article est fourni).

Justification de la cible amont à 5 % (vs 10 % pour la cascade complète) :
- Le protocole (``docs/protocole_evaluation.md``) fixe un plafond global de **<= 10 % de faux
  refus pour la cascade complète** (filtre amont + vérificateur LLM).
- Les faux refus des deux étages s'additionnent : toute question refusée au filtre amont n'est
  jamais transmise au LLM, et le LLM génère une part incompressible d'environ 5 à 7 % de refus
  sur les questions dont l'article attendu est absent du top-15 (4/60 = 6,7 % au J5).
- Allouer un budget de **<= 5 % de faux refus au filtre amont** réserve donc ~5 points de marge
  au 2e étage LLM pour maintenir la cascade sous le plafond des 10 %, tandis que les quelques
  questions hors champ supplémentaires transférées au LLM sont rattrapées par ce dernier
  (13/15 = 86,7 % de refus hors champ en cascade au J5).

Conformément au protocole anti-fuite (Séance 7, section 7), tout recalibrage est effectué
**exclusivement sur ``validation.json``** en utilisant les 5 plis ``StratifiedGroupKFold``
du J4, avec :
- mise en cache des entraînements par couple ``(C, class_weight)`` sur les 5 plis ;
- bootstrap apparié 100 % vectorisé par blocs ``famille_id`` (``B = 10 000``) ;
- publication des coûts (durée CV, latence par question, nombre de paramètres) et du Brier score ;
- diagnostic des questions sauvées (faux refus évités) et des ``hors_champ`` transférés au LLM.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_config"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.constants import (
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
)
from src.common.io import atomic_write_text
from src.common.paths import DEFAULT_VALIDATION_PATH, FIGURES_DIR, assert_not_test_dataset
from src.evaluation.metriques_refus import bootstrap_refus
from src.retrieval.base import BaseRetriever
from src.retrieval.evaluation import build_group_ids, get_validation_folds, read_field
from src.retrieval.refusal_benchmark import (
    _calibrate_prob_thresholds,
    _statut_champ,
    decide_prob_action,
)
from src.retrieval.representations import extract_question_text
from src.retrieval.schemas import load_validation_questions_dto
from src.retrieval.selected_pipeline import extract_stage1_refusal_features

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.02, 0.04, 0.05, 0.06, 0.08, 0.10)
DEFAULT_C_GRID: tuple[float, ...] = (0.1,)
DEFAULT_BOOTSTRAP_ITERATIONS: int = 10_000
# Budget de faux refus alloué au filtre amont (5 %) pour conserver ~5 pts de marge
# pour le 2e étage LLM face au plafond de 10 % fixé par le protocole pour la cascade.
DEFAULT_STAGE1_TARGET_MAX_FAUX_REFUS_PCT: float = 5.0
# Seuil recalibré figé au J6 après lecture des IC 95 % sur validation.json
# (réduction significative de -5,0 pts, IC [-8,9 ; -1,5], borne haute 3,6 % <= 5,0 %).
SELECTED_STAGE1_MAX_FALSE_REFUSAL_RATE: float = 0.04


@dataclass(frozen=True, slots=True)
class RecalibrationCandidate:
    """Configuration candidate du filtre amont à évaluer en validation croisée."""

    label: str
    max_false_refusal_rate: float
    c_reg: float = 0.1
    class_weight: str | None = "balanced"


@dataclass(frozen=True, slots=True)
class _FoldModelCache:
    """Probabilités pré-calculées sur les 5 plis pour un couple (C, class_weight)."""

    train_probs_by_fold: tuple[np.ndarray, ...]
    train_statuts_by_fold: tuple[tuple[str, ...], ...]
    val_indices_by_fold: tuple[tuple[int, ...], ...]
    val_probs_by_fold: tuple[np.ndarray, ...]
    oof_probs: np.ndarray
    fit_ms: float
    n_params: int


@dataclass(frozen=True, slots=True)
class RecalibrationRow:
    """Résultat hors-pli (OOF) avec IC 95 % bootstrap et coûts d'une configuration."""

    label: str
    max_false_refusal_rate: float
    c_reg: float
    class_weight: str | None
    n_dans_le_champ: int
    n_hors_champ: int
    n_doute: int
    refus_hors_champ_pct: float
    refus_hors_champ_ic95_bas: float | None
    refus_hors_champ_ic95_haut: float | None
    faux_refus_pct: float
    faux_refus_ic95_bas: float | None
    faux_refus_ic95_haut: float | None
    prudence_doute_pct: float
    clarif_doute_pct: float
    auc_roc: float | None
    auc_roc_ic95_bas: float | None
    auc_roc_ic95_haut: float | None
    brier_score_oof: float | None
    tau_doute_med: float
    tau_refus_med: float
    duree_ms: float
    latence_par_question_ms: float
    n_parametres: int
    delta_faux_refus_vs_ref_pts: float | None = None
    delta_faux_refus_ic95_bas: float | None = None
    delta_faux_refus_ic95_haut: float | None = None
    delta_refus_hc_vs_ref_pts: float | None = None
    delta_refus_hc_ic95_bas: float | None = None
    delta_refus_hc_ic95_haut: float | None = None


@dataclass(frozen=True)
class RecalibrationReport:
    """Bilan complet du recalibrage hors-pli sur les plis du J4."""

    n_total: int
    n_splits: int
    random_state: int
    bootstrap_iterations: int
    reference_label: str
    selected_label: str
    target_max_faux_refus_pct: float
    rows: tuple[RecalibrationRow, ...]
    oof_decisions_by_label: dict[str, tuple[str, ...]]
    oof_probs_by_label: dict[str, tuple[float, ...]]
    faux_refus_evites_ids: tuple[str, ...] = ()
    faux_refus_ajoutes_ids: tuple[str, ...] = ()
    hors_champ_transferes_llm_ids: tuple[str, ...] = ()
    figure_path: Path | None = None


def build_default_recalibration_grid(
    alphas: Sequence[float] = DEFAULT_ALPHA_GRID,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    class_weights: Sequence[str | None] = ("balanced",),
) -> list[RecalibrationCandidate]:
    """Construit la grille de candidats autour de la référence J5 (alpha=0.10, C=0.1)."""
    candidates: list[RecalibrationCandidate] = []
    for cw in class_weights:
        cw_tag = "bal" if cw == "balanced" else "none"
        for c_val in c_values:
            for alpha in alphas:
                is_ref = (
                    abs(alpha - DEFAULT_MAX_FALSE_REFUSAL_RATE) < 1e-9
                    and abs(c_val - 0.1) < 1e-9
                    and cw == "balanced"
                )
                base = f"alpha={alpha:.2f}, C={c_val:g}, w={cw_tag}"
                label = f"Ref J5 ({base})" if is_ref else f"Recalibre ({base})"
                candidates.append(
                    RecalibrationCandidate(
                        label=label,
                        max_false_refusal_rate=float(alpha),
                        c_reg=float(c_val),
                        class_weight=cw,
                    )
                )
    return candidates


def compute_stage1_features_matrix(
    validation_items: Sequence[Any],
    dense_retriever: BaseRetriever,
    bm25_retriever: BaseRetriever,
    rerank_retriever: BaseRetriever,
    *,
    features_cache_path: Path | None = None,
    release_dense_before_rerank: bool = True,
) -> np.ndarray:
    """Extrait la matrice (N, 6) des signaux du filtre amont avec cache disque optionnel.

    Pour éviter de conserver simultanément ``e5-large`` (~2,2 Go VRAM) et le Cross-Encoder
    ``jina`` (~1,1 Go VRAM) en mémoire vidéo, les scores ``dense`` et ``BM25`` sont calculés
    en premier, ``dense_retriever.release()`` est appelé s'il existe (les vecteurs encodés
    restent dans ``_query_cache`` en RAM), puis ``rerank_retriever`` est exécuté seul.
    """
    if not validation_items:
        raise ValueError("validation_items ne peut pas être vide.")

    cache_sig = hashlib.sha256(
        json.dumps(
            {
                "ids": [str(read_field(it, "id")) for it in validation_items],
                "dense": getattr(dense_retriever, "name", type(dense_retriever).__name__),
                "bm25": getattr(bm25_retriever, "name", type(bm25_retriever).__name__),
                "rerank": getattr(rerank_retriever, "name", type(rerank_retriever).__name__),
                "candidate_k": getattr(rerank_retriever, "candidate_k", None),
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    if features_cache_path is not None and features_cache_path.exists():
        try:
            cached = json.loads(features_cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("signature") == cache_sig
                and isinstance(cached.get("features"), list)
                and len(cached["features"]) == len(validation_items)
            ):
                return np.asarray(cached["features"], dtype=float)
        except Exception:
            pass

    q_texts = [extract_question_text(item) for item in validation_items]
    dense_scores_list = [dense_retriever.score_all(q_text)[1] for q_text in q_texts]
    bm25_scores_list = [bm25_retriever.score_all(q_text)[1] for q_text in q_texts]

    if release_dense_before_rerank:
        release_fn = getattr(dense_retriever, "release", None)
        if callable(release_fn):
            release_fn()

    rerank_scores_list = [rerank_retriever.score_all(q_text)[1] for q_text in q_texts]

    rows = [
        extract_stage1_refusal_features(d_scores, b_scores, c_scores)
        for d_scores, b_scores, c_scores in zip(
            dense_scores_list, bm25_scores_list, rerank_scores_list
        )
    ]
    matrix = np.vstack(rows)

    if features_cache_path is not None:
        atomic_write_text(
            features_cache_path,
            json.dumps(
                {"signature": cache_sig, "features": matrix.tolist()},
                ensure_ascii=False,
            ),
        )
    return matrix


def _build_logistic_pipeline(
    c_reg: float,
    class_weight: str | None,
    random_state: int,
) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(c_reg),
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=int(random_state),
                ),
            ),
        ]
    )


def _fit_fold_models_cached(
    features: np.ndarray,
    statuts: Sequence[str],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    c_reg: float,
    class_weight: str | None,
    random_state: int,
) -> _FoldModelCache:
    """Entraîne la régression logistique 1 seule fois par (C, class_weight) sur les 5 plis."""
    t0 = time.perf_counter()
    n = len(statuts)
    oof_probs = np.zeros(n, dtype=float)
    tr_probs_all: list[np.ndarray] = []
    tr_statuts_all: list[tuple[str, ...]] = []
    va_indices_all: list[tuple[int, ...]] = []
    va_probs_all: list[np.ndarray] = []

    for train_idx, val_idx in folds:
        tr_indices = [int(i) for i in train_idx]
        va_indices = [int(i) for i in val_idx]

        fit_pos = [i for i in tr_indices if statuts[i] in ("dans_le_champ", "hors_champ")]
        y_fit = np.array([1 if statuts[i] == "hors_champ" else 0 for i in fit_pos], dtype=int)
        if len(np.unique(y_fit)) < 2:
            raise ValueError(
                "Un pli d'entraînement ne contient pas les deux classes dans_le_champ et hors_champ."
            )

        n_inner = min(5, int(np.bincount(y_fit).min()))
        if n_inner >= 2:
            inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
            inner_probs = cross_val_predict(
                _build_logistic_pipeline(c_reg, class_weight, random_state),
                features[fit_pos],
                y_fit,
                cv=inner_cv,
                method="predict_proba",
            )[:, 1]
        else:
            tmp = _build_logistic_pipeline(c_reg, class_weight, random_state)
            tmp.fit(features[fit_pos], y_fit)
            inner_probs = tmp.predict_proba(features[fit_pos])[:, 1]

        clf = _build_logistic_pipeline(c_reg, class_weight, random_state)
        clf.fit(features[fit_pos], y_fit)

        prob_map = {idx: float(p) for idx, p in zip(fit_pos, inner_probs)}
        p_train = np.array(
            [
                prob_map[i]
                if i in prob_map
                else float(clf.predict_proba(features[i : i + 1])[0, 1])
                for i in tr_indices
            ],
            dtype=float,
        )
        val_probs = np.clip(clf.predict_proba(features[va_indices])[:, 1], 0.0, 1.0)
        for idx, prob in zip(va_indices, val_probs):
            oof_probs[idx] = float(prob)

        tr_probs_all.append(p_train)
        tr_statuts_all.append(tuple(statuts[i] for i in tr_indices))
        va_indices_all.append(tuple(va_indices))
        va_probs_all.append(val_probs)

    fit_ms = (time.perf_counter() - t0) * 1000.0
    n_params = int(features.shape[1]) + 1  # poids + biais
    return _FoldModelCache(
        train_probs_by_fold=tuple(tr_probs_all),
        train_statuts_by_fold=tuple(tr_statuts_all),
        val_indices_by_fold=tuple(va_indices_all),
        val_probs_by_fold=tuple(va_probs_all),
        oof_probs=oof_probs,
        fit_ms=fit_ms,
        n_params=n_params,
    )


def _apply_threshold_calibration_oof(
    cache: _FoldModelCache,
    max_false_refusal_rate: float,
) -> tuple[list[str], list[float], float, float, float]:
    """Calibre uniquement (tau_doute, tau_refus) par pli à partir des probabilités en cache."""
    t0 = time.perf_counter()
    n = len(cache.oof_probs)
    oof_actions: list[str] = ["repondre"] * n
    tau_doutes: list[float] = []
    tau_refus_list: list[float] = []

    for p_train, st_train, va_indices, val_probs in zip(
        cache.train_probs_by_fold,
        cache.train_statuts_by_fold,
        cache.val_indices_by_fold,
        cache.val_probs_by_fold,
    ):
        tau_doute, tau_refus = _calibrate_prob_thresholds(
            p_train,
            st_train,
            max_false_refusal_rate,
        )
        tau_doutes.append(tau_doute)
        tau_refus_list.append(tau_refus)
        for idx, prob in zip(va_indices, val_probs):
            oof_actions[idx] = decide_prob_action(float(prob), tau_doute, tau_refus)

    calib_ms = (time.perf_counter() - t0) * 1000.0
    return (
        oof_actions,
        [float(p) for p in cache.oof_probs],
        round(float(np.median(tau_doutes)), 4),
        round(float(np.median(tau_refus_list)), 4),
        round(cache.fit_ms + calib_ms, 2),
    )


def _to_refusal_lines(
    validation_items: Sequence[Any],
    system_name: str,
    actions: Sequence[str],
    probs: Sequence[float],
) -> list[dict[str, Any]]:
    """Convertit les décisions OOF au format attendu par ``src.evaluation.metriques_refus``."""
    lines: list[dict[str, Any]] = []
    for item, action, prob in zip(validation_items, actions, probs):
        st = _statut_champ(item)
        lines.append(
            {
                "id_question": str(read_field(item, "id")),
                "famille_id": read_field(item, "famille_id") or None,
                "origine": str(read_field(item, "origine", "aveugle")),
                "hors_champ": 1 if st == "hors_champ" else 0,
                "doute": 1 if st == "doute" else 0,
                "systeme": system_name,
                "score_refus": float(prob),
                "decision_refus": action,
            }
        )
    return lines


def paired_bootstrap_refusal_delta(
    validation_items: Sequence[Any],
    cand_actions: Sequence[str],
    ref_actions: Sequence[str],
    *,
    n_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, float | None]:
    """Bootstrap apparié vectorisé par ``famille_id`` des écarts (candidat - référence) en pts."""
    statuts = [_statut_champ(it) for it in validation_items]
    est_hc = np.array([st == "hors_champ" for st in statuts], dtype=bool)
    est_in = np.array([st == "dans_le_champ" for st in statuts], dtype=bool)
    cand_ref = np.array([a != "repondre" for a in cand_actions], dtype=float)
    ref_ref = np.array([a != "repondre" for a in ref_actions], dtype=float)

    fiches = [
        {"id": str(read_field(it, "id")), "famille_id": read_field(it, "famille_id") or None}
        for it in validation_items
    ]
    groupes = build_group_ids(fiches)
    familles = sorted(set(groupes))
    n_fam = len(familles)

    # Agrégation exacte par famille pour vectoriser les B tirages multinomiaux
    fam_n_in = np.zeros(n_fam, dtype=float)
    fam_n_hc = np.zeros(n_fam, dtype=float)
    fam_diff_in = np.zeros(n_fam, dtype=float)
    fam_diff_hc = np.zeros(n_fam, dtype=float)

    fam_to_idx = {fam: i for i, fam in enumerate(familles)}
    for i, g in enumerate(groupes):
        fi = fam_to_idx[g]
        if est_in[i]:
            fam_n_in[fi] += 1.0
            fam_diff_in[fi] += cand_ref[i] - ref_ref[i]
        elif est_hc[i]:
            fam_n_hc[fi] += 1.0
            fam_diff_hc[fi] += cand_ref[i] - ref_ref[i]

    rng = np.random.default_rng(random_state)
    # Matrice de poids (B, n_fam) : nombre de fois où chaque famille est tirée
    weights = rng.multinomial(n_fam, np.full(n_fam, 1.0 / n_fam), size=n_iterations)

    tot_in = weights @ fam_n_in
    tot_hc = weights @ fam_n_hc
    d_fr = np.where(tot_in > 0, (weights @ fam_diff_in) / np.where(tot_in > 0, tot_in, 1.0), np.nan)
    d_hc = np.where(tot_hc > 0, (weights @ fam_diff_hc) / np.where(tot_hc > 0, tot_hc, 1.0), np.nan)

    def _summarize(
        arr: np.ndarray,
        observed: float | None,
    ) -> tuple[float | None, float | None, float | None]:
        if observed is None or np.isnan(arr).all():
            return None, None, None
        bas, haut = np.nanpercentile(arr, [2.5, 97.5])
        return (
            round(100.0 * observed, 1),
            round(100.0 * float(bas), 1),
            round(100.0 * float(haut), 1),
        )

    obs_fr = (
        float(cand_ref[est_in].mean() - ref_ref[est_in].mean()) if est_in.any() else None
    )
    obs_hc = (
        float(cand_ref[est_hc].mean() - ref_ref[est_hc].mean()) if est_hc.any() else None
    )
    fr_pts, fr_lo, fr_hi = _summarize(d_fr, obs_fr)
    hc_pts, hc_lo, hc_hi = _summarize(d_hc, obs_hc)

    return {
        "delta_faux_refus_pts": fr_pts,
        "delta_faux_refus_ic95_bas": fr_lo,
        "delta_faux_refus_ic95_haut": fr_hi,
        "delta_refus_hc_pts": hc_pts,
        "delta_refus_hc_ic95_bas": hc_lo,
        "delta_refus_hc_ic95_haut": hc_hi,
    }


def _compute_brier_oof(statuts: Sequence[str], probs: Sequence[float]) -> float | None:
    """Calcule le Brier score OOF sur (dans_le_champ=0, hors_champ=1)."""
    y_true = [1 if st == "hors_champ" else 0 for st in statuts if st in ("dans_le_champ", "hors_champ")]
    y_prob = [float(p) for st, p in zip(statuts, probs) if st in ("dans_le_champ", "hors_champ")]
    if len(set(y_true)) < 2:
        return None
    return round(float(brier_score_loss(y_true, y_prob)), 4)


def _select_best_recalibration(
    rows: Sequence[RecalibrationRow],
    target_max_faux_refus_pct: float,
) -> str:
    """Sélectionne la configuration respectant la cible faux refus (borne haute IC 95 % prioritaire).

    Privilégie les candidats dont la borne haute de l'IC 95 % sur les faux refus reste
    <= ``target_max_faux_refus_pct`` (ex. ``alpha=0.04`` avec IC haut à 3,6 % <= 5,0 %),
    puis se replie sur le critère ponctuel si aucun candidat ne satisfait la borne haute.
    Parmi les candidats éligibles, maximise le refus hors champ amont.
    """
    feasible_ic = [
        r
        for r in rows
        if r.faux_refus_ic95_haut is not None
        and r.faux_refus_ic95_haut <= target_max_faux_refus_pct + 1e-9
    ]
    feasible_pt = [r for r in rows if r.faux_refus_pct <= target_max_faux_refus_pct + 1e-9]
    pool = feasible_ic if feasible_ic else (feasible_pt if feasible_pt else list(rows))
    best = max(
        pool,
        key=lambda r: (
            r.refus_hors_champ_pct,
            -r.faux_refus_pct,
            r.prudence_doute_pct,
            r.auc_roc or 0.0,
        ),
    )
    return best.label


def plot_recalibrage_refus(
    report: RecalibrationReport,
    output_path: Path | None = None,
) -> Path:
    """Trace les taux de faux refus et de refus hors champ OOF avec IC 95 % et étiquettes."""
    sns.set_theme(style="whitegrid", context="notebook")
    out = output_path or (FIGURES_DIR / "fig_j6_recalibrage_refus_cv.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = report.rows
    x = np.arange(len(rows))
    labels = [r.label.replace("Recalibre ", "").replace("Ref J5 ", "Ref ") for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fig.suptitle(
        f"Recalibrage hors-pli du filtre amont (plis J4, n={report.n_total}) — IC 95 % bootstrap",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    fr_vals = [r.faux_refus_pct for r in rows]
    fr_err_lo = [
        max(0.0, r.faux_refus_pct - (r.faux_refus_ic95_bas if r.faux_refus_ic95_bas is not None else r.faux_refus_pct))
        for r in rows
    ]
    fr_err_hi = [
        max(0.0, (r.faux_refus_ic95_haut if r.faux_refus_ic95_haut is not None else r.faux_refus_pct) - r.faux_refus_pct)
        for r in rows
    ]
    colors_fr = [
        "#2f855a" if r.label == report.selected_label else ("#4a5568" if r.label == report.reference_label else "#dd6b20")
        for r in rows
    ]
    bars1 = ax1.bar(x, fr_vals, color=colors_fr, width=0.58, yerr=[fr_err_lo, fr_err_hi], capsize=4)
    for bar, val, hi in zip(bars1, fr_vals, fr_err_hi):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi + 0.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.axhline(
        report.target_max_faux_refus_pct,
        color="#c53030",
        linestyle="--",
        linewidth=1.2,
        label=f"Cible faux refus ≤ {report.target_max_faux_refus_pct:.1f} %",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.3)
    ax1.set_ylabel("Faux refus OOF (%)")
    ax1.set_ylim(0, max([v + h for v, h in zip(fr_vals, fr_err_hi)] + [report.target_max_faux_refus_pct + 5.0]) * 1.22)
    ax1.set_title("1. Faux refus dans le champ (vert = retenu, gris = Ref J5)")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    hc_vals = [r.refus_hors_champ_pct for r in rows]
    hc_err_lo = [
        max(0.0, r.refus_hors_champ_pct - (r.refus_hors_champ_ic95_bas if r.refus_hors_champ_ic95_bas is not None else r.refus_hors_champ_pct))
        for r in rows
    ]
    hc_err_hi = [
        max(0.0, (r.refus_hors_champ_ic95_haut if r.refus_hors_champ_ic95_haut is not None else r.refus_hors_champ_pct) - r.refus_hors_champ_pct)
        for r in rows
    ]
    colors_hc = [
        "#2f855a" if r.label == report.selected_label else ("#4a5568" if r.label == report.reference_label else "#2b6cb0")
        for r in rows
    ]
    bars2 = ax2.bar(x, hc_vals, color=colors_hc, width=0.58, yerr=[hc_err_lo, hc_err_hi], capsize=4)
    for bar, val, hi in zip(bars2, hc_vals, hc_err_hi):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            min(101.0, val + hi + 1.5),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.axhline(80.0, color="#1a365d", linestyle="--", linewidth=1.2, label="Cible cascade ≥ 80 %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.3)
    ax2.set_ylabel("Refus hors champ OOF (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title("2. Refus hors champ amont (plus haut = mieux)")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def run_recalibrage_refus_cv(
    features: np.ndarray,
    validation_items: Sequence[Any],
    *,
    candidates: Sequence[RecalibrationCandidate] | None = None,
    reference_label: str | None = None,
    target_max_faux_refus_pct: float = DEFAULT_STAGE1_TARGET_MAX_FAUX_REFUS_PCT,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    figure_path: Path | None = None,
    save_figure: bool = True,
    source_path: Path | None = None,
) -> RecalibrationReport:
    """Recalibre le filtre amont en CV (plis J4) avec cache par (C, class_weight) et IC 95 %."""
    if source_path is not None:
        assert_not_test_dataset(source_path)
    if len(features) != len(validation_items):
        raise ValueError(
            f"Nombre de lignes de features ({len(features)}) != validation_items ({len(validation_items)})."
        )
    if not validation_items:
        raise ValueError("validation_items ne peut pas être vide.")

    cands = list(candidates) if candidates is not None else build_default_recalibration_grid()
    if not cands:
        raise ValueError("La liste des candidats ne peut pas être vide.")

    statuts = [_statut_champ(it) for it in validation_items]
    folds = get_validation_folds(validation_items, n_splits=n_splits, random_state=random_state)

    # Optimisation : un seul entraînement CV par couple (c_reg, class_weight)
    model_cache: dict[tuple[float, str | None], _FoldModelCache] = {}
    oof_actions_map: dict[str, tuple[str, ...]] = {}
    oof_probs_map: dict[str, tuple[float, ...]] = {}
    raw_stats: dict[str, tuple[float, float, float, int]] = {}

    for cand in cands:
        mkey = (cand.c_reg, cand.class_weight)
        if mkey not in model_cache:
            model_cache[mkey] = _fit_fold_models_cached(
                features,
                statuts,
                folds,
                c_reg=cand.c_reg,
                class_weight=cand.class_weight,
                random_state=random_state,
            )
        cached_model = model_cache[mkey]
        actions, probs, tau_d_med, tau_r_med, duree_ms = _apply_threshold_calibration_oof(
            cached_model,
            cand.max_false_refusal_rate,
        )
        oof_actions_map[cand.label] = tuple(actions)
        oof_probs_map[cand.label] = tuple(probs)
        raw_stats[cand.label] = (tau_d_med, tau_r_med, duree_ms, cached_model.n_params)

    ref_label = reference_label
    if ref_label is None:
        ref_matches = [c.label for c in cands if c.label.startswith("Ref J5")]
        ref_label = ref_matches[0] if ref_matches else cands[-1].label
    if ref_label not in oof_actions_map:
        raise ValueError(f"reference_label={ref_label!r} introuvable dans les candidats.")

    ref_actions = oof_actions_map[ref_label]
    n_in = sum(1 for st in statuts if st == "dans_le_champ")
    n_hc = sum(1 for st in statuts if st == "hors_champ")
    n_dt = sum(1 for st in statuts if st == "doute")

    rows: list[RecalibrationRow] = []
    for cand in cands:
        actions = oof_actions_map[cand.label]
        probs = oof_probs_map[cand.label]
        tau_d_med, tau_r_med, duree_ms, n_params = raw_stats[cand.label]

        lines = _to_refusal_lines(validation_items, cand.label, actions, probs)
        boot = bootstrap_refus(
            lines,
            systeme=cand.label,
            sens="hors_sujet_haut",
            n_iterations=bootstrap_iterations,
            graine=random_state,
        )
        clarif_dt = sum(
            1 for st, act in zip(statuts, actions) if st == "doute" and act == "demander_clarification"
        )
        prud_dt = sum(1 for st, act in zip(statuts, actions) if st == "doute" and act != "repondre")
        brier = _compute_brier_oof(statuts, probs)

        if cand.label == ref_label:
            delta = {
                "delta_faux_refus_pts": 0.0,
                "delta_faux_refus_ic95_bas": 0.0,
                "delta_faux_refus_ic95_haut": 0.0,
                "delta_refus_hc_pts": 0.0,
                "delta_refus_hc_ic95_bas": 0.0,
                "delta_refus_hc_ic95_haut": 0.0,
            }
        else:
            delta = paired_bootstrap_refusal_delta(
                validation_items,
                actions,
                ref_actions,
                n_iterations=bootstrap_iterations,
                random_state=random_state,
            )

        rows.append(
            RecalibrationRow(
                label=cand.label,
                max_false_refusal_rate=cand.max_false_refusal_rate,
                c_reg=cand.c_reg,
                class_weight=cand.class_weight,
                n_dans_le_champ=n_in,
                n_hors_champ=n_hc,
                n_doute=n_dt,
                refus_hors_champ_pct=float(boot["refus_hors_champ_pct"]),
                refus_hors_champ_ic95_bas=boot["refus_hors_champ_ic95_bas"],
                refus_hors_champ_ic95_haut=boot["refus_hors_champ_ic95_haut"],
                faux_refus_pct=float(boot["faux_refus_pct"]),
                faux_refus_ic95_bas=boot["faux_refus_ic95_bas"],
                faux_refus_ic95_haut=boot["faux_refus_ic95_haut"],
                prudence_doute_pct=round(100.0 * prud_dt / max(1, n_dt), 1),
                clarif_doute_pct=round(100.0 * clarif_dt / max(1, n_dt), 1),
                auc_roc=boot["auc_roc"],
                auc_roc_ic95_bas=boot["auc_roc_ic95_bas"],
                auc_roc_ic95_haut=boot["auc_roc_ic95_haut"],
                brier_score_oof=brier,
                tau_doute_med=tau_d_med,
                tau_refus_med=tau_r_med,
                duree_ms=duree_ms,
                latence_par_question_ms=round(duree_ms / max(1, len(validation_items)), 4),
                n_parametres=n_params,
                delta_faux_refus_vs_ref_pts=delta["delta_faux_refus_pts"],
                delta_faux_refus_ic95_bas=delta["delta_faux_refus_ic95_bas"],
                delta_faux_refus_ic95_haut=delta["delta_faux_refus_ic95_haut"],
                delta_refus_hc_vs_ref_pts=delta["delta_refus_hc_pts"],
                delta_refus_hc_ic95_bas=delta["delta_refus_hc_ic95_bas"],
                delta_refus_hc_ic95_haut=delta["delta_refus_hc_ic95_haut"],
            )
        )

    selected_label = _select_best_recalibration(rows, target_max_faux_refus_pct)
    sel_actions = oof_actions_map[selected_label]

    # Diagnostic concret des questions qui changent de décision entre Ref J5 et la config retenue
    faux_refus_evites: list[str] = []
    faux_refus_ajoutes: list[str] = []
    hc_transferes: list[str] = []
    for item, st, act_ref, act_sel in zip(validation_items, statuts, ref_actions, sel_actions):
        qid = str(read_field(item, "id"))
        if st == "dans_le_champ":
            if act_ref != "repondre" and act_sel == "repondre":
                faux_refus_evites.append(qid)
            elif act_ref == "repondre" and act_sel != "repondre":
                faux_refus_ajoutes.append(qid)
        elif st == "hors_champ":
            if act_ref != "repondre" and act_sel == "repondre":
                hc_transferes.append(qid)

    report = RecalibrationReport(
        n_total=len(validation_items),
        n_splits=n_splits,
        random_state=random_state,
        bootstrap_iterations=bootstrap_iterations,
        reference_label=ref_label,
        selected_label=selected_label,
        target_max_faux_refus_pct=target_max_faux_refus_pct,
        rows=tuple(rows),
        oof_decisions_by_label=oof_actions_map,
        oof_probs_by_label=oof_probs_map,
        faux_refus_evites_ids=tuple(faux_refus_evites),
        faux_refus_ajoutes_ids=tuple(faux_refus_ajoutes),
        hors_champ_transferes_llm_ids=tuple(hc_transferes),
    )

    if save_figure:
        saved = plot_recalibrage_refus(report, output_path=figure_path)
        report = RecalibrationReport(
            n_total=report.n_total,
            n_splits=report.n_splits,
            random_state=report.random_state,
            bootstrap_iterations=report.bootstrap_iterations,
            reference_label=report.reference_label,
            selected_label=report.selected_label,
            target_max_faux_refus_pct=report.target_max_faux_refus_pct,
            rows=report.rows,
            oof_decisions_by_label=report.oof_decisions_by_label,
            oof_probs_by_label=report.oof_probs_by_label,
            faux_refus_evites_ids=report.faux_refus_evites_ids,
            faux_refus_ajoutes_ids=report.faux_refus_ajoutes_ids,
            hors_champ_transferes_llm_ids=report.hors_champ_transferes_llm_ids,
            figure_path=saved,
        )
    return report


def run_recalibrage_from_retrievers(
    dense_retriever: BaseRetriever,
    bm25_retriever: BaseRetriever,
    rerank_retriever: BaseRetriever,
    validation_path: Path = DEFAULT_VALIDATION_PATH,
    *,
    features_cache_path: Path | None = None,
    **kwargs: Any,
) -> RecalibrationReport:
    """Charge ``validation.json`` (garde-fou anti-test), extrait les 6 signaux et recalibre."""
    assert_not_test_dataset(validation_path)
    val_items = load_validation_questions_dto(validation_path)
    features = compute_stage1_features_matrix(
        val_items,
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        rerank_retriever=rerank_retriever,
        features_cache_path=features_cache_path,
    )
    return run_recalibrage_refus_cv(
        features,
        val_items,
        source_path=validation_path,
        **kwargs,
    )


def format_recalibration_records(report: RecalibrationReport) -> list[dict[str, Any]]:
    """Formate le rapport en lignes prêtes pour un DataFrame ou le tableau comparatif J6."""
    records: list[dict[str, Any]] = []
    for r in report.rows:
        records.append(
            {
                "configuration": r.label,
                "retenue": r.label == report.selected_label,
                "alpha_train": r.max_false_refusal_rate,
                "C": r.c_reg,
                "faux_refus_oof_pct": r.faux_refus_pct,
                "faux_refus_ic95": f"[{r.faux_refus_ic95_bas} ; {r.faux_refus_ic95_haut}]",
                "refus_hc_oof_pct": r.refus_hors_champ_pct,
                "refus_hc_ic95": f"[{r.refus_hors_champ_ic95_bas} ; {r.refus_hors_champ_ic95_haut}]",
                "delta_faux_refus_pts": r.delta_faux_refus_vs_ref_pts,
                "delta_faux_refus_ic95": f"[{r.delta_faux_refus_ic95_bas} ; {r.delta_faux_refus_ic95_haut}]",
                "delta_refus_hc_pts": r.delta_refus_hc_vs_ref_pts,
                "delta_refus_hc_ic95": f"[{r.delta_refus_hc_ic95_bas} ; {r.delta_refus_hc_ic95_haut}]",
                "prudence_doute_pct": r.prudence_doute_pct,
                "auc_roc": r.auc_roc,
                "brier_oof": r.brier_score_oof,
                "tau_doute_med": r.tau_doute_med,
                "tau_refus_med": r.tau_refus_med,
                "n_params": r.n_parametres,
                "duree_ms": r.duree_ms,
                "latence_q_ms": r.latence_par_question_ms,
            }
        )
    return records


__all__ = [
    "DEFAULT_ALPHA_GRID",
    "DEFAULT_BOOTSTRAP_ITERATIONS",
    "DEFAULT_C_GRID",
    "DEFAULT_STAGE1_TARGET_MAX_FAUX_REFUS_PCT",
    "SELECTED_STAGE1_MAX_FALSE_REFUSAL_RATE",
    "RecalibrationCandidate",
    "RecalibrationReport",
    "RecalibrationRow",
    "build_default_recalibration_grid",
    "compute_stage1_features_matrix",
    "format_recalibration_records",
    "paired_bootstrap_refusal_delta",
    "plot_recalibrage_refus",
    "run_recalibrage_from_retrievers",
    "run_recalibrage_refus_cv",
]
