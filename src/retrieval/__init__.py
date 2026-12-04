"""Moteurs de recherche documentaire, représentations textuelles, DTO et évaluation."""

from src.common.paths import assert_not_test_dataset
from src.retrieval.base import (
    BaseRetriever,
    QueryInput,
    ScoredArticle,
    SearchResult,
    build_search_result,
)
from src.retrieval.benchmark_catalog import (
    BenchmarkCandidate,
    MODEL_CARDS,
    ModelCardInfo,
    build_default_benchmark_candidates,
    measure_cache_size_mb,
)
from src.retrieval.benchmark_reporting import (
    BenchmarkSystemResult,
    render_csv,
    render_markdown_report,
)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.catalog import (
    ExperimentSpec,
    TuningSpec,
    build_default_experiments,
    build_default_tuning_specs,
    build_semantic_retriever,
)
from src.retrieval.comparaison_embeddings import (
    EmbeddingBenchmarkConfig,
    bootstrap_metric_ci,
    bootstrap_paired_delta,
    run_embedding_benchmark,
)
from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.embeddings import (
    EmbeddingBackend,
    FastEmbedBackend,
    resolve_onnx_providers,
)
from src.retrieval.evaluation import (
    CASE_6_LABELS,
    build_group_ids,
    classify_case_6,
    compute_all_item_scores,
    evaluate_retriever_cv,
    get_validation_folds,
    score_question_top_k,
    summarize_from_item_scores,
)
from src.retrieval.fusion import FusionStrategy, RRFFusion, WeightedMinMaxFusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.journal import (
    ExperienceJournal,
    build_experiment_row,
    build_stamp,
    get_git_commit,
    resolve_author,
    write_journal_csv,
)
from src.retrieval.pipeline import RetrievalExperimentPipeline
from src.retrieval.plotting import (
    generate_validation_figures,
    plot_aveugle_vs_equipe,
    plot_matrix_and_refusal,
    plot_model_comparison,
    plot_refusal_benchmark,
    plot_tuning_surfaces,
)
from src.retrieval.refusal import (
    RefusalThresholds,
    calibrate_thresholds,
    decide_action,
    evaluate_refusal_oof,
)
from src.retrieval.refusal_benchmark import RefusalBenchmarkRow, run_refusal_ablation_oof
from src.retrieval.reranker import (
    FastEmbedRerankerBackend,
    RerankRetriever,
    RerankerBackend,
)
from src.retrieval.representations import (
    RepresentationConfig,
    build_article_text,
    extract_question_text,
    get_variables_audit_table,
    normalize_french_numbers,
    preprocess_text,
    preprocess_tokens,
    stem_tokens,
)
from src.retrieval.schemas import (
    ArticleDTO,
    CVSummaryDTO,
    ExperimentRowDTO,
    JOURNAL_COLUMNS,
    RefusalReportDTO,
    ValidationQuestionDTO,
    load_articles_dto,
    load_validation_questions_dto,
)
from src.retrieval.semantic import SemanticRetriever
from src.retrieval.tfidf import TfidfRetriever
from src.retrieval.tuning import TuningResult, tune_candidates_oof

__all__ = [
    "ArticleDTO",
    "BM25Retriever",
    "BaseRetriever",
    "BenchmarkCandidate",
    "BenchmarkSystemResult",
    "CASE_6_LABELS",
    "CVSummaryDTO",
    "EmbeddingBackend",
    "EmbeddingBenchmarkConfig",
    "ExperienceJournal",
    "ExperimentRowDTO",
    "ExperimentSpec",
    "FastEmbedBackend",
    "FastEmbedRerankerBackend",
    "FusionStrategy",
    "HybridRetriever",
    "JOURNAL_COLUMNS",
    "MODEL_CARDS",
    "ModelCardInfo",
    "QueryInput",
    "RRFFusion",
    "RefusalBenchmarkRow",
    "RefusalReportDTO",
    "RefusalThresholds",
    "RepresentationConfig",
    "RerankRetriever",
    "RerankerBackend",
    "RetrievalExperimentConfig",
    "RetrievalExperimentPipeline",
    "ScoredArticle",
    "SearchResult",
    "SemanticRetriever",
    "TfidfRetriever",
    "TuningResult",
    "TuningSpec",
    "ValidationQuestionDTO",
    "WeightedMinMaxFusion",
    "assert_not_test_dataset",
    "bootstrap_metric_ci",
    "bootstrap_paired_delta",
    "build_article_text",
    "build_default_benchmark_candidates",
    "build_default_experiments",
    "build_default_tuning_specs",
    "build_experiment_row",
    "build_group_ids",
    "build_search_result",
    "build_semantic_retriever",
    "build_stamp",
    "calibrate_thresholds",
    "classify_case_6",
    "compute_all_item_scores",
    "decide_action",
    "evaluate_refusal_oof",
    "evaluate_retriever_cv",
    "extract_question_text",
    "generate_validation_figures",
    "get_git_commit",
    "get_validation_folds",
    "get_variables_audit_table",
    "load_articles_dto",
    "load_validation_questions_dto",
    "measure_cache_size_mb",
    "normalize_french_numbers",
    "plot_aveugle_vs_equipe",
    "plot_matrix_and_refusal",
    "plot_model_comparison",
    "plot_refusal_benchmark",
    "plot_tuning_surfaces",
    "preprocess_text",
    "preprocess_tokens",
    "render_csv",
    "render_markdown_report",
    "resolve_author",
    "resolve_onnx_providers",
    "run_embedding_benchmark",
    "run_refusal_ablation_oof",
    "score_question_top_k",
    "stem_tokens",
    "summarize_from_item_scores",
    "tune_candidates_oof",
    "write_journal_csv",
]
