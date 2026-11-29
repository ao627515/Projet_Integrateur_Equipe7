"""Configuration typée du pipeline d'extraction PDF et OCR local."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.paths import (
    DEFAULT_OVERRIDES_PATH,
    DEFAULT_PDF_ADOBE_PATH,
    DEFAULT_PDF_SCAN_PATH,
    PROCESSED_DATA_DIR,
    SCRATCH_DIR,
)


@dataclass(frozen=True)
class ExtractionConfig:
    """Paramètres d'exécution de l'extraction PDF, OCR, parsing et comparaison."""

    pdf_adobe: Path = DEFAULT_PDF_ADOBE_PATH
    pdf_scan: Path = DEFAULT_PDF_SCAN_PATH
    scratch_dir: Path = SCRATCH_DIR
    out_dir: Path = PROCESSED_DATA_DIR
    overrides_path: Path = DEFAULT_OVERRIDES_PATH

    run_adobe_ocr: bool = False
    run_scan_ocr: bool = False
    ocr_engine: str = "rapidocr"      # Nom enregistré dans le registre d'extracteurs
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    dpi: int = 200
    ocr_profile_tag: str = "rapidocr_latin_ppocrv5"
    png_render_dpi: int = 150
    max_ocr_pages: int | None = None
    workers: int = 4
    gpu_render_threads: int = 2
    max_inflight_gpu_pages: int = 4
    gc_every_n_pages: int = 20
    checkpoint_every_n_pages: int = 5
    ocr_retries_per_page: int = 2
    force: bool = False

    min_article_num: int = 1
    max_article_num: int = 450
    max_article_jump: int = 10
    min_article_text_len: int = 15
    diff_similarity_threshold: float = 0.90
    report_max_suspects: int = 50
    report_max_divergences: int = 80

    render_pages: str = ""
    render_source: str = "adobe"  # "adobe" | "scan"
    render_only: bool = False
