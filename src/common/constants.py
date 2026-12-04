"""Constantes métier et hyperparamètres par défaut partagés entre les étapes du pipeline."""

from __future__ import annotations

EXPECTED_ARTICLE_COUNT: int = 441
EXPECTED_DATASET_TOTAL: int = 270

DEFAULT_RANDOM_STATE: int = 42
DEFAULT_TOP_K: int = 5
DEFAULT_N_SPLITS: int = 5

DEFAULT_BM25_K1: float = 1.5
DEFAULT_BM25_B: float = 0.75
DEFAULT_RRF_K: int = 60

DEFAULT_RAPPEL_REFUSAL_THRESHOLD: float = 0.40
DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD: float = 0.80
DEFAULT_MAX_FALSE_REFUSAL_RATE: float = 0.10

DEFAULT_BM25_K1_GRID: tuple[float, ...] = (0.9, 1.2, 1.5, 1.8, 2.1)
DEFAULT_BM25_B_GRID: tuple[float, ...] = (0.4, 0.6, 0.75, 0.9)
DEFAULT_RRF_K_GRID: tuple[int, ...] = (20, 40, 60)
DEFAULT_HYBRID_WEIGHTS_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)

DEFAULT_EMBEDDING_MODEL: str = "intfloat/multilingual-e5-large"
DEFAULT_EMBEDDING_BENCHMARK_MODELS: tuple[str, ...] = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-large",
)
DEFAULT_EMBEDDING_DEVICE: str = "auto"
DEFAULT_EMBEDDING_BATCH_SIZE: int = 32
DEFAULT_RERANKER_MODEL: str = "jinaai/jina-reranker-v2-base-multilingual"
DEFAULT_RERANKER_CANDIDATES: int = 15

DEFAULT_HYBRID_BM25_WEIGHT: float = 0.1
DEFAULT_HYBRID_DENSE_WEIGHT: float = 0.9
DEFAULT_BOOTSTRAP_ITERATIONS: int = 10_000
DEFAULT_LATENCY_ALERT_MS: float = 10_000.0

MIN_QUESTION_LENGTH: int = 5
MAX_QUESTION_LENGTH: int = 2000
