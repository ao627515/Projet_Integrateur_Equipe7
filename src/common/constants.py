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

DEFAULT_FINETUNE_MODEL: str = "intfloat/multilingual-e5-small"
DEFAULT_FINETUNE_EPOCHS: int = 5
DEFAULT_FINETUNE_BATCH_SIZE: int = 16
DEFAULT_FINETUNE_LR: float = 2e-5
DEFAULT_FINETUNE_HEAD_LR: float = 1e-3
DEFAULT_FINETUNE_WEIGHT_DECAY: float = 0.01
DEFAULT_FINETUNE_WARMUP_RATIO: float = 0.1
DEFAULT_FINETUNE_PATIENCE: int = 2
DEFAULT_FINETUNE_PARTIAL_LAYERS: int = 2
DEFAULT_FINETUNE_DROPOUT: float = 0.1
DEFAULT_FINETUNE_MAX_DURATION_S: int = 10_800

MIN_QUESTION_LENGTH: int = 5
MAX_QUESTION_LENGTH: int = 2000

# Hypothèse de référence pour un ordinateur portable ordinaire :
# cette puissance n'a pas été mesurée sur la machine utilisée pour les tests.
DEFAULT_CPU_REF_POWER_W: float = 45.0
NOTE_PUISSANCE_REFERENCE: str = (
    "Hypothèse de 45 W pour un ordinateur portable ordinaire, "
    "non mesurée sur la machine utilisée pour les tests."
)
DEFAULT_API_RATE_LIMIT_PER_MINUTE: int = 30
DEFAULT_API_RATE_LIMIT_WINDOW_S: float = 60.0

DEFAULT_LOG_RETENTION_DAYS: int = 30
DEFAULT_UI_MIN_RELEVANCE_SCORE: float = 0.25
DEFAULT_UI_MIN_RELATIVE_SCORE_RATIO: float = 0.50
