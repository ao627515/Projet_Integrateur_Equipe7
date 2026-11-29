"""Journalisation horodatée et atomique des expériences dans journal_experiences.csv."""

from __future__ import annotations

import csv
import io
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Sequence

from src.common.io import atomic_write_text
from src.retrieval.schemas import (
    CVSummaryDTO,
    ExperimentRowDTO,
    JOURNAL_COLUMNS,
    RefusalReportDTO,
)


def get_git_commit(root: Path) -> str:
    """Retourne le hash Git court, suivi de '-dirty' si des modifications locales existent."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not sha:
            return "uncommitted"
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "uncommitted"


def resolve_author(root: Path, configured: str | None) -> str:
    """Résout le nom de l'auteur depuis la config, sinon `git config user.name`, sinon 'local'."""
    if configured is not None and configured.strip():
        return configured.strip()
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "config", "user.name"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if out.strip():
            return out.strip()
    except Exception:
        pass
    return "local"


def build_stamp(root: Path, configured_author: str | None) -> str:
    """Formate l'horodatage complet et l'auteur : 'YYYY-MM-DD HH:MM:SS, <auteur>'."""
    author_label = resolve_author(root, configured_author)
    return f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, {author_label}"


def format_ms(mean_val: float, std_val: float) -> str:
    """Formate un couple moyenne et écart-type au format CSV du journal."""
    return f"{mean_val:.1f} (± {std_val:.1f})"


def build_experiment_row(
    stamp: str,
    commit_sha: str,
    modele: str,
    variables: str,
    reglages_protocole: str,
    summary: CVSummaryDTO,
    refusal: RefusalReportDTO,
    seed: int,
    commentaire: str,
) -> ExperimentRowDTO:
    """Convertit un résumé CV et un rapport de refus en ligne validée ExperimentRowDTO."""
    return ExperimentRowDTO(
        date_auteur=stamp,
        commit=commit_sha,
        modele=modele,
        variables=variables,
        reglages_protocole=reglages_protocole,
        succes5_aveugle_moy_std=format_ms(summary.succes5_aveugle_mean, summary.succes5_aveugle_std),
        rappel5_aveugle_moy_std=format_ms(summary.rappel5_aveugle_mean, summary.rappel5_aveugle_std),
        succes5_equipe_moy_std=format_ms(summary.succes5_equipe_mean, summary.succes5_equipe_std),
        rappel5_equipe_moy_std=format_ms(summary.rappel5_equipe_mean, summary.rappel5_equipe_std),
        succes5_global_moy_std=format_ms(summary.succes5_global_mean, summary.succes5_global_std),
        rappel5_global_moy_std=format_ms(summary.rappel5_global_mean, summary.rappel5_global_std),
        couverture_insuffisante_pct=f"{summary.couverture_insuffisante_pct:.1f}",
        refus_hors_champ_oof_pct=f"{refusal.refus_hors_champ_oof_pct:.1f}",
        faux_refus_oof_pct=f"{refusal.faux_refus_oof_pct:.1f}",
        graine=str(seed),
        commentaire=commentaire,
    )


def write_journal_csv(
    journal_path: Path,
    new_rows: Sequence[ExperimentRowDTO],
    append: bool = True,
) -> int:
    """Écrit le journal CSV de manière atomique (en ajout par défaut) et retourne le total de lignes."""
    existing_dicts: list[dict[str, str]] = []
    if append and journal_path.exists():
        raw = journal_path.read_text(encoding="utf-8")
        if raw.strip():
            reader = csv.DictReader(io.StringIO(raw))
            for row in reader:
                if any(str(v).strip() for v in row.values() if v is not None):
                    existing_dicts.append({col: str(row.get(col, "")) for col in JOURNAL_COLUMNS})

    all_dicts = existing_dicts + [row.to_csv_dict() for row in new_rows]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(JOURNAL_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row_dict in all_dicts:
        writer.writerow(row_dict)
    atomic_write_text(journal_path, buf.getvalue(), encoding="utf-8")
    return len(all_dicts)


class ExperienceJournal:
    """Service de journalisation des expériences vers un fichier CSV horodaté."""

    def __init__(self, journal_path: Path, append: bool = True) -> None:
        self.journal_path = journal_path
        self.append = append

    def record(self, rows: Sequence[ExperimentRowDTO]) -> int:
        """Persiste les nouvelles lignes et retourne le nombre total d'entrées."""
        return write_journal_csv(self.journal_path, rows, append=self.append)


__all__ = [
    "ExperienceJournal",
    "build_experiment_row",
    "build_stamp",
    "format_ms",
    "get_git_commit",
    "resolve_author",
    "write_journal_csv",
]
