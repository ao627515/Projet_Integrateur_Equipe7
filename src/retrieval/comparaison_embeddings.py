"""Coordination de la comparaison des modèles de plongements pré-entraînés contre BM25.

Ce module coordonne l'évaluation sur ``validation.json`` (5 plis groupés par famille,
sans jamais accéder à ``test.json``), les intervalles de confiance à 95 % par bootstrap
apparié tiré par famille et la mesure des coûts (latences et taille en cache).
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_HYBRID_BM25_WEIGHT,
    DEFAULT_HYBRID_DENSE_WEIGHT,
    DEFAULT_LATENCY_ALERT_MS,
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RERANKER_CANDIDATES,
    DEFAULT_TOP_K,
)
from src.common.io import atomic_write_text
from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_CSV_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_MD_PATH,
    DEFAULT_VALIDATION_PATH,
    EMBEDDING_CACHE_DIR,
    assert_not_test_dataset,
)
from src.retrieval.benchmark_catalog import (
    E5_LARGE_MODEL_ID,
    JINA_RERANKER_ID,
    METHODOLOGICAL_JUSTIFICATION,
    MINILM_MODEL_ID,
    MODEL_CARDS,
    MPNET_MODEL_ID,
    REFERENCE_DENSE_ID,
    REFERENCE_LEXICAL_ID,
    BenchmarkCandidate,
    ModelCardInfo,
    build_default_benchmark_candidates,
    measure_cache_size_mb,
)
from src.retrieval.benchmark_reporting import (
    BenchmarkSystemResult,
    render_csv,
    render_markdown_report,
)
from src.retrieval.embeddings import resolve_onnx_providers
from src.retrieval.evaluation import (
    build_group_ids,
    get_validation_folds,
    read_field,
    score_question_top_k,
    summarize_from_item_scores,
)
from src.retrieval.representations import extract_question_text
from src.retrieval.schemas import (
    CVSummaryDTO,
    load_articles_dto,
    load_validation_questions_dto,
)

ProgressCallback = Callable[[int, int, str, str, float | None], None]


@dataclass(frozen=True, slots=True)
class EmbeddingBenchmarkConfig:
    """Paramètres d'exécution de la comparaison des modèles de plongements."""

    corpus_path: Path = DEFAULT_CORPUS_PATH
    validation_path: Path = DEFAULT_VALIDATION_PATH
    cache_dir: Path = EMBEDDING_CACHE_DIR
    output_csv_path: Path = DEFAULT_EMBEDDING_BENCHMARK_CSV_PATH
    output_json_path: Path = DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH
    output_md_path: Path = DEFAULT_EMBEDDING_BENCHMARK_MD_PATH
    n_splits: int = DEFAULT_N_SPLITS
    top_k: int = DEFAULT_TOP_K
    random_state: int = DEFAULT_RANDOM_STATE
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS
    latency_alert_ms: float = DEFAULT_LATENCY_ALERT_MS
    device: str = DEFAULT_EMBEDDING_DEVICE
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    bm25_weight: float = DEFAULT_HYBRID_BM25_WEIGHT
    dense_weight: float = DEFAULT_HYBRID_DENSE_WEIGHT
    reranker_candidates: int = DEFAULT_RERANKER_CANDIDATES
    include_reranker: bool = True
    selected_systems: tuple[str, ...] | None = None


def validate_config(cfg: EmbeddingBenchmarkConfig) -> None:
    """Valide l'isolation de test.json, les bornes numériques et l'existence des fichiers."""
    assert_not_test_dataset(cfg.validation_path)
    resolve_onnx_providers(cfg.device)
    if cfg.bootstrap_iterations < 1:
        raise ValueError(f"bootstrap_iterations doit être >= 1 (reçu : {cfg.bootstrap_iterations}).")
    if cfg.n_splits < 2:
        raise ValueError(f"n_splits doit être >= 2 (reçu : {cfg.n_splits}).")
    if cfg.top_k < 1:
        raise ValueError(f"top_k doit être >= 1 (reçu : {cfg.top_k}).")
    if not cfg.corpus_path.exists():
        raise FileNotFoundError(f"Fichier corpus introuvable : {cfg.corpus_path}")
    if not cfg.validation_path.exists():
        raise FileNotFoundError(f"Fichier de validation introuvable : {cfg.validation_path}")


def _group_aveugle_indices(
    items: Sequence[Any], scores_by_idx: Mapping[int, tuple[float, float]]
) -> tuple[list[int], list[str]]:
    all_groups = build_group_ids(items)
    indices, groups = [], []
    for idx in sorted(scores_by_idx.keys()):
        it = items[idx]
        if read_field(it, "statut_champ") == "dans_le_champ" and read_field(it, "origine") == "aveugle":
            indices.append(idx)
            groups.append(all_groups[idx])
    return indices, groups


def _family_bootstrap_samples(
    values: np.ndarray, group_ids: Sequence[str], n_iterations: int, seed: int
) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(0, dtype=float)
    familles: dict[str, list[int]] = {}
    for pos, gid in enumerate(group_ids):
        familles.setdefault(gid, []).append(pos)
    arrays = [np.asarray(positions, dtype=int) for positions in familles.values()]
    sums = np.asarray([float(values[arr].sum()) for arr in arrays], dtype=float)
    counts = np.asarray([len(arr) for arr in arrays], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(arrays), size=(n_iterations, len(arrays)))
    return 100.0 * (sums[draws].sum(axis=1) / counts[draws].sum(axis=1))


def bootstrap_metric_ci(
    scores_by_idx: Mapping[int, tuple[float, float]],
    items: Sequence[Any],
    metric_pos: int = 0,
    n_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_RANDOM_STATE,
) -> tuple[float, float, float]:
    """Calcule (moyenne_pct, ic95_bas, ic95_haut) par bootstrap tiré par famille sur aveugle."""
    indices, groups = _group_aveugle_indices(items, scores_by_idx)
    if not indices:
        return 0.0, 0.0, 0.0
    vals = np.asarray([scores_by_idx[i][metric_pos] for i in indices], dtype=float)
    samples = _family_bootstrap_samples(vals, groups, n_iterations=n_iterations, seed=seed)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return round(float(vals.mean() * 100.0), 1), round(float(lo), 1), round(float(hi), 1)


def bootstrap_paired_delta(
    sys_scores: Mapping[int, tuple[float, float]],
    ref_scores: Mapping[int, tuple[float, float]],
    items: Sequence[Any],
    metric_pos: int = 0,
    n_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Calcule l'écart apparié (sys - ref) et son IC 95 % tiré par famille sur aveugle."""
    common = {k: sys_scores[k] for k in (set(sys_scores.keys()) & set(ref_scores.keys()))}
    indices, groups = _group_aveugle_indices(items, common)
    if not indices:
        return {"ecart_pts": 0.0, "ic95_bas": 0.0, "ic95_haut": 0.0, "gain_etabli": False}
    diffs = np.asarray([sys_scores[i][metric_pos] - ref_scores[i][metric_pos] for i in indices], dtype=float)
    samples = _family_bootstrap_samples(diffs, groups, n_iterations=n_iterations, seed=seed)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    lo_r, hi_r = round(float(lo), 1), round(float(hi), 1)
    return {
        "ecart_pts": round(float(diffs.mean() * 100.0), 1),
        "ic95_bas": lo_r,
        "ic95_haut": hi_r,
        "gain_etabli": bool(lo_r > 0.0),
    }


def _clear_active_query_caches(retriever: Any) -> None:
    backend = getattr(retriever, "backend", None)
    if backend is not None and hasattr(backend, "_model") and getattr(backend, "_model") is None:
        return
    q_cache = getattr(retriever, "_query_cache", None)
    if isinstance(q_cache, dict):
        q_cache.clear()
    for sub in getattr(retriever, "retrievers", ()) or ():
        _clear_active_query_caches(sub)
    base_ret = getattr(retriever, "base_retriever", None)
    if base_ret is not None:
        _clear_active_query_caches(base_ret)


def _detect_retriever_device(retriever: Any) -> str:
    direct = getattr(retriever, "active_device", None)
    if isinstance(direct, str) and direct:
        return direct
    for sub in reversed(getattr(retriever, "retrievers", ()) or ()):
        dev = _detect_retriever_device(sub)
        if dev != "cpu":
            return dev
    base_ret = getattr(retriever, "base_retriever", None)
    return _detect_retriever_device(base_ret) if base_ret is not None else "cpu"


def evaluate_single_candidate(
    candidate: BenchmarkCandidate,
    articles: Sequence[Any],
    val_items: Sequence[Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    top_k: int = DEFAULT_TOP_K,
    inherited_index_s: float = 0.0,
    latency_alert_ms: float = DEFAULT_LATENCY_ALERT_MS,
) -> tuple[dict[int, tuple[float, float]], CVSummaryDTO, dict[str, Any]]:
    """Indexe un candidat, mesure la latence par question sans cache et résume la CV."""
    t_idx = time.perf_counter()
    candidate.retriever.index(articles)
    backend = getattr(candidate.retriever, "backend", None)
    if backend is not None:
        fn = getattr(backend, "score_pairs" if hasattr(candidate.retriever, "candidate_k") else "encode_queries", None)
        if callable(fn):
            fn("durée préavis licenciement", ["Article test préavis"]) if hasattr(candidate.retriever, "candidate_k") else fn(["durée préavis licenciement"])
    total_index_s = round((time.perf_counter() - t_idx) + inherited_index_s, 3)

    _clear_active_query_caches(candidate.retriever)
    in_scope = [(idx, it) for idx, it in enumerate(val_items) if read_field(it, "statut_champ") == "dans_le_champ"]
    pairs_iter: Any = in_scope
    if hasattr(candidate.retriever, "candidate_k") and len(in_scope) > 10:
        try:
            from tqdm.auto import tqdm
            pairs_iter = tqdm(in_scope, total=len(in_scope), desc=f"Évaluation {candidate.card.system_id}", leave=False)
        except ImportError:
            pass

    scores_by_idx: dict[int, tuple[float, float]] = {}
    latencies_ms: list[float] = []
    for idx, it in pairs_iter:
        t0 = time.perf_counter()
        res = candidate.retriever.search(extract_question_text(it), top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        scores_by_idx[idx] = score_question_top_k(it, res.top_numeros)

    summary = summarize_from_item_scores(val_items, scores_by_idx, folds)
    lat_arr = np.asarray(latencies_ms, dtype=float) if latencies_ms else np.zeros(1, dtype=float)
    timing = {
        "temps_indexation_s": total_index_s,
        "latence_moy_ms": round(float(lat_arr.mean()), 2),
        "latence_mediane_ms": round(float(np.median(lat_arr)), 2),
        "latence_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "latence_max_ms": round(float(lat_arr.max()), 2),
        "part_gt_10s_pct": round(float((lat_arr > latency_alert_ms).mean() * 100.0), 1),
        "device_actif": _detect_retriever_device(candidate.retriever),
    }
    for obj in candidate.release_after:
        rel = getattr(obj, "release", None)
        if callable(rel):
            rel()
    return scores_by_idx, summary, timing


def _build_system_result(
    cand: BenchmarkCandidate,
    scores: Mapping[int, tuple[float, float]],
    summary: CVSummaryDTO,
    timing: Mapping[str, Any],
    ref_bm25: Mapping[int, tuple[float, float]] | None,
    ref_e5: Mapping[int, tuple[float, float]] | None,
    val_items: Sequence[Any],
    cfg: EmbeddingBenchmarkConfig,
    n_aveugle: int,
    n_in_scope: int,
) -> BenchmarkSystemResult:
    card, sid = cand.card, cand.card.system_id
    s5_m, s5_lo, s5_hi = bootstrap_metric_ci(scores, val_items, 0, cfg.bootstrap_iterations, cfg.random_state)
    r5_m, r5_lo, r5_hi = bootstrap_metric_ci(scores, val_items, 1, cfg.bootstrap_iterations, cfg.random_state)
    d_bm25_s5 = bootstrap_paired_delta(scores, ref_bm25, val_items, 0, cfg.bootstrap_iterations, cfg.random_state) if ref_bm25 and sid != REFERENCE_LEXICAL_ID else {"ecart_pts": None, "ic95_bas": None, "ic95_haut": None, "gain_etabli": None}
    d_bm25_r5 = bootstrap_paired_delta(scores, ref_bm25, val_items, 1, cfg.bootstrap_iterations, cfg.random_state) if ref_bm25 and sid != REFERENCE_LEXICAL_ID else {"ecart_pts": None, "ic95_bas": None, "ic95_haut": None}
    d_e5_s5 = bootstrap_paired_delta(scores, ref_e5, val_items, 0, cfg.bootstrap_iterations, cfg.random_state) if ref_e5 and sid != REFERENCE_DENSE_ID else {"ecart_pts": None, "ic95_bas": None, "ic95_haut": None}

    return BenchmarkSystemResult(
        system_id=sid, label=card.label, category=card.category, model_id=card.model_id,
        licence=card.licence, usage_commercial=card.usage_commercial, dimension=card.dimension,
        taille_go_reference=card.taille_go_reference,
        taille_cache_mo=measure_cache_size_mb(cfg.cache_dir, card.cache_patterns),
        device_actif=str(timing["device_actif"]), n_aveugle=n_aveugle, n_global=n_in_scope,
        succes5_aveugle=s5_m, succes5_aveugle_std=summary.succes5_aveugle_std,
        ic95_succes5_aveugle_bas=s5_lo, ic95_succes5_aveugle_haut=s5_hi,
        rappel5_aveugle=r5_m, rappel5_aveugle_std=summary.rappel5_aveugle_std,
        ic95_rappel5_aveugle_bas=r5_lo, ic95_rappel5_aveugle_haut=r5_hi,
        succes5_global=summary.succes5_global_mean, rappel5_global=summary.rappel5_global_mean,
        delta_bm25_enrichi_s5=d_bm25_s5["ecart_pts"], ic95_delta_bm25_s5_bas=d_bm25_s5["ic95_bas"],
        ic95_delta_bm25_s5_haut=d_bm25_s5["ic95_haut"], gain_bm25_s5_etabli=d_bm25_s5["gain_etabli"],
        delta_bm25_enrichi_r5=d_bm25_r5["ecart_pts"], ic95_delta_bm25_r5_bas=d_bm25_r5["ic95_bas"],
        ic95_delta_bm25_r5_haut=d_bm25_r5["ic95_haut"], delta_e5_large_s5=d_e5_s5["ecart_pts"],
        ic95_delta_e5_s5_bas=d_e5_s5["ic95_bas"], ic95_delta_e5_s5_haut=d_e5_s5["ic95_haut"],
        temps_indexation_s=float(timing["temps_indexation_s"]), latence_moy_ms=float(timing["latence_moy_ms"]),
        latence_mediane_ms=float(timing["latence_mediane_ms"]), latence_p95_ms=float(timing["latence_p95_ms"]),
        latence_max_ms=float(timing["latence_max_ms"]), part_gt_10s_pct=float(timing["part_gt_10s_pct"]),
        pretraitement=card.pretraitement, source_citation=card.source_citation, notes=card.notes,
    )


def run_embedding_benchmark(
    config: EmbeddingBenchmarkConfig | None = None,
    candidates: Sequence[BenchmarkCandidate] | None = None,
    write_outputs: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Exécute la comparaison des plongements sur validation.json et écrit CSV, JSON et Markdown."""
    cfg = config or EmbeddingBenchmarkConfig()
    validate_config(cfg)

    articles = load_articles_dto(cfg.corpus_path)
    val_items = load_validation_questions_dto(cfg.validation_path)
    folds = get_validation_folds(val_items, n_splits=cfg.n_splits, random_state=cfg.random_state)
    eval_candidates = list(candidates) if candidates is not None else build_default_benchmark_candidates(cfg)

    scores_map: dict[str, dict[int, tuple[float, float]]] = {}
    summaries: dict[str, CVSummaryDTO] = {}
    timings: dict[str, dict[str, Any]] = {}
    idx_times: dict[str, float] = {}
    total_cands = len(eval_candidates)

    for step, cand in enumerate(eval_candidates, 1):
        sid = cand.card.system_id
        if progress_callback:
            progress_callback(step, total_cands, sid, "start", None)
        t_step = time.perf_counter()
        inherited_s = idx_times.get(cand.shared_semantic_id, 0.0) if cand.shared_semantic_id else 0.0
        scores_by_idx, summary, timing = evaluate_single_candidate(
            cand, articles, val_items, folds, cfg.top_k, inherited_s, cfg.latency_alert_ms
        )
        scores_map[sid], summaries[sid], timings[sid] = scores_by_idx, summary, timing
        idx_times[sid] = float(timing["temps_indexation_s"])
        if progress_callback:
            progress_callback(step, total_cands, sid, "done", time.perf_counter() - t_step)

    n_aveugle = sum(1 for it in val_items if read_field(it, "statut_champ") == "dans_le_champ" and read_field(it, "origine") == "aveugle")
    n_in_scope = sum(1 for it in val_items if read_field(it, "statut_champ") == "dans_le_champ")
    ref_bm25, ref_e5 = scores_map.get(REFERENCE_LEXICAL_ID), scores_map.get(REFERENCE_DENSE_ID)
    results = [
        _build_system_result(c, scores_map[c.card.system_id], summaries[c.card.system_id], timings[c.card.system_id], ref_bm25, ref_e5, val_items, cfg, n_aveugle, n_in_scope)
        for c in eval_candidates
    ]

    metadata: dict[str, Any] = {
        "n_articles": len(articles), "n_validation_total": len(val_items),
        "n_in_scope": n_in_scope, "n_aveugle": n_aveugle, "n_splits": cfg.n_splits,
        "top_k": cfg.top_k, "random_state": cfg.random_state,
        "bootstrap_iterations": cfg.bootstrap_iterations,
        "hardware": f"{platform.system()} {platform.machine()} ({platform.processor() or 'CPU'})",
        "device_demande": cfg.device, "reference_lexicale": REFERENCE_LEXICAL_ID, "reference_dense": REFERENCE_DENSE_ID,
    }
    payload = {"metadata": metadata, "justification_methodologique": METHODOLOGICAL_JUSTIFICATION, "results": [asdict(r) for r in results]}

    if write_outputs:
        atomic_write_text(cfg.output_csv_path, render_csv(results))
        atomic_write_text(cfg.output_json_path, json.dumps(payload, ensure_ascii=False, indent=2))
        atomic_write_text(cfg.output_md_path, render_markdown_report(results, metadata))
    return payload


__all__ = [
    "BenchmarkCandidate",
    "BenchmarkSystemResult",
    "E5_LARGE_MODEL_ID",
    "EmbeddingBenchmarkConfig",
    "JINA_RERANKER_ID",
    "METHODOLOGICAL_JUSTIFICATION",
    "MINILM_MODEL_ID",
    "MODEL_CARDS",
    "MPNET_MODEL_ID",
    "ModelCardInfo",
    "ProgressCallback",
    "bootstrap_metric_ci",
    "bootstrap_paired_delta",
    "build_default_benchmark_candidates",
    "evaluate_single_candidate",
    "measure_cache_size_mb",
    "render_csv",
    "render_markdown_report",
    "run_embedding_benchmark",
    "validate_config",
]
