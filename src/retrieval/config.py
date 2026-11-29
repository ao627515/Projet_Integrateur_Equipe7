"""Configuration typée des expériences de recherche, hyperparamètres et sorties."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_B_GRID,
    DEFAULT_BM25_K1,
    DEFAULT_BM25_K1_GRID,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_BENCHMARK_MODELS,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_HYBRID_WEIGHTS_GRID,
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    DEFAULT_RERANKER_CANDIDATES,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    DEFAULT_RRF_K_GRID,
    DEFAULT_TOP_K,
)
from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_JOURNAL_PATH,
    DEFAULT_VALIDATION_PATH,
    EMBEDDING_CACHE_DIR,
    FIGURES_DIR,
)


@dataclass(frozen=True, slots=True)
class RetrievalExperimentConfig:
    """Paramètres d'exécution de la comparaison des moteurs sur le jeu de validation."""

    corpus_path: Path = DEFAULT_CORPUS_PATH
    validation_path: Path = DEFAULT_VALIDATION_PATH
    journal_path: Path = DEFAULT_JOURNAL_PATH
    figures_dir: Path = FIGURES_DIR
    author: str | None = None
    append_journal: bool = True

    random_state: int = DEFAULT_RANDOM_STATE
    n_splits: int = DEFAULT_N_SPLITS
    top_k: int = DEFAULT_TOP_K

    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    rrf_k: int = DEFAULT_RRF_K

    max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE
    rappel_refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD
    rappel_acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD

    bm25_k1_grid: tuple[float, ...] = DEFAULT_BM25_K1_GRID
    bm25_b_grid: tuple[float, ...] = DEFAULT_BM25_B_GRID
    rrf_k_grid: tuple[int, ...] = DEFAULT_RRF_K_GRID
    hybrid_weights_grid: tuple[float, ...] = DEFAULT_HYBRID_WEIGHTS_GRID

    enable_semantic: bool = True
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_benchmark_models: tuple[str, ...] = DEFAULT_EMBEDDING_BENCHMARK_MODELS
    embedding_device: str = DEFAULT_EMBEDDING_DEVICE
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    embedding_cache_dir: Path = EMBEDDING_CACHE_DIR
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_candidates: int = DEFAULT_RERANKER_CANDIDATES
