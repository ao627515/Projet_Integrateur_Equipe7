"""Chemins standards du dépôt calculés dynamiquement et garde-fou d'isolation du jeu de test."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
SCRATCH_DIR: Path = PROJECT_ROOT / "scratch"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
CONFIG_DIR: Path = PROJECT_ROOT / "config"
MODELS_DIR: Path = PROJECT_ROOT / "models"
EMBEDDING_CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "fastembed"

DEFAULT_PROTOTYPE_CONFIG_PATH: Path = CONFIG_DIR / "prototype_config.json"
DEFAULT_ARTICLES_INDEX_PATH: Path = MODELS_DIR / "articles_index.npz"
DEFAULT_STAGE1_MODEL_PATH: Path = MODELS_DIR / "stage1_refusal.json"
DEFAULT_MODEL_CARD_PATH: Path = MODELS_DIR / "fiche_modele.json"
DEFAULT_APP_LOG_PATH: Path = LOGS_DIR / "app.jsonl"

DEFAULT_PDF_ADOBE_PATH: Path = RAW_DATA_DIR / "decret_no2026-0613_code_du_travail_new.pdf"
DEFAULT_PDF_SCAN_PATH: Path = (
    RAW_DATA_DIR
    / "LOI_2026_decret_2026_0613 pf_promulguant_loi_n°013-2026_alp_code_travail_Burkina_Faso_cp.pdf"
)
DEFAULT_OVERRIDES_PATH: Path = DATA_DIR / "overrides_articles.json"

DEFAULT_CORPUS_PATH: Path = PROCESSED_DATA_DIR / "code_travail_2026_articles_verifies.json"
DEFAULT_CORPUS_CSV_PATH: Path = PROCESSED_DATA_DIR / "code_travail_2026_articles_verifies.csv"
DEFAULT_QUESTIONS_PATH: Path = PROCESSED_DATA_DIR / "jeu_evaluation_270.json"
DEFAULT_VALIDATION_PATH: Path = PROCESSED_DATA_DIR / "validation.json"
DEFAULT_TEST_PATH: Path = PROCESSED_DATA_DIR / "test.json"
DEFAULT_JOURNAL_PATH: Path = REPORTS_DIR / "journal_experiences.csv"
DEFAULT_STAGE2_VALIDATION_CACHE_PATH: Path = REPORTS_DIR / "stage2_validation_cache.jsonl"
DEFAULT_TEST_RAW_RESULTS_PATH: Path = REPORTS_DIR / "resultats_bruts_test.json"
DEFAULT_STAGE1_FEATURES_CACHE_PATH: Path = SCRATCH_DIR / "stage1_validation_features_cache.json"
DEFAULT_LLM_AUDIT_PATH: Path = REPORTS_DIR / "llm_audit.jsonl"
DEFAULT_LLM_LOG_PATH: Path = LOGS_DIR / "llm.log"
DEFAULT_QA_REPORT_PATH: Path = SCRATCH_DIR / "rapport_qa.md"
DEFAULT_EMBEDDING_BENCHMARK_CSV_PATH: Path = REPORTS_DIR / "comparaison_embeddings.csv"
DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH: Path = REPORTS_DIR / "comparaison_embeddings.json"
DEFAULT_EMBEDDING_BENCHMARK_MD_PATH: Path = REPORTS_DIR / "comparaison_embeddings.md"
DEFAULT_AFFINAGE_CSV_PATH: Path = REPORTS_DIR / "affinage_embeddings.csv"
DEFAULT_AFFINAGE_JSON_PATH: Path = REPORTS_DIR / "affinage_embeddings.json"
DEFAULT_AFFINAGE_MD_PATH: Path = REPORTS_DIR / "affinage_embeddings.md"
DEFAULT_AFFINAGE_FIG_PATH: Path = FIGURES_DIR / "affinage_courbes_perte.png"
DEFAULT_AFFINAGE_CHECKPOINTS_DIR: Path = PROJECT_ROOT / "models" / "checkpoints_affinage"


def assert_not_test_dataset(path: Path) -> None:
    """Interdit tout chargement du jeu de test verrouillé pendant la validation et les réglages."""
    resolved = path.resolve()
    if resolved == DEFAULT_TEST_PATH.resolve() or resolved.name.lower() == "test.json":
        raise PermissionError(
            f"Accès refusé pendant la validation : '{path}' pointe vers le jeu de test verrouillé."
        )
