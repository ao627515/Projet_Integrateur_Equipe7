"""DTO Pydantic immuables pour la validation des données aux frontières du module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.common.paths import assert_not_test_dataset
from src.retrieval.base import QueryInput

JOURNAL_COLUMNS: tuple[str, ...] = (
    "date_auteur",
    "commit",
    "modele",
    "variables",
    "reglages_protocole",
    "succes5_aveugle_moy_std",
    "rappel5_aveugle_moy_std",
    "succes5_equipe_moy_std",
    "rappel5_equipe_moy_std",
    "succes5_global_moy_std",
    "rappel5_global_moy_std",
    "couverture_insuffisante_pct",
    "refus_hors_champ_oof_pct",
    "faux_refus_oof_pct",
    "graine",
    "commentaire",
)


class ArticleDTO(BaseModel):
    """Contrat d'entrée d'un article officiel du Code du travail."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    numero: int = Field(ge=1)
    titre: str = Field(min_length=1)
    chapitre: str = Field(min_length=1)
    section: str = Field(min_length=1)
    texte: str = Field(min_length=1)
    source_pdf: str = Field(min_length=1)
    pages_pdf: list[str] = Field(min_length=1)


class ValidationQuestionDTO(BaseModel):
    """Contrat d'entrée d'une question du jeu de validation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    origine: Literal["aveugle", "equipe"]
    statut_champ: Literal["dans_le_champ", "hors_champ", "doute"]
    renvoi_externe: Literal["oui", "non", "na"]
    strate: str = Field(min_length=1)
    type_question: str | None = None
    registre: str | None = None
    famille_id: str | None = None
    article_principal: int | None = Field(default=None, ge=1)
    articles_complementaires: list[int] = Field(default_factory=list)

    def to_query_input(self) -> QueryInput:
        """Convertit vers le DTO interne pur ne contenant aucune annotation d'évaluation."""
        return QueryInput(id=self.id, text=self.question.strip())


class CVSummaryDTO(BaseModel):
    """Bilan agrégé en validation croisée (moyenne, écart-type et matrice 6 cas)."""

    model_config = ConfigDict(frozen=True)

    n_in_scope: int = Field(ge=0)
    succes5_aveugle_mean: float = Field(ge=0.0, le=100.0)
    succes5_aveugle_std: float = Field(ge=0.0, le=100.0)
    rappel5_aveugle_mean: float = Field(ge=0.0, le=100.0)
    rappel5_aveugle_std: float = Field(ge=0.0, le=100.0)
    succes5_equipe_mean: float = Field(ge=0.0, le=100.0)
    succes5_equipe_std: float = Field(ge=0.0, le=100.0)
    rappel5_equipe_mean: float = Field(ge=0.0, le=100.0)
    rappel5_equipe_std: float = Field(ge=0.0, le=100.0)
    succes5_global_mean: float = Field(ge=0.0, le=100.0)
    succes5_global_std: float = Field(ge=0.0, le=100.0)
    rappel5_global_mean: float = Field(ge=0.0, le=100.0)
    rappel5_global_std: float = Field(ge=0.0, le=100.0)
    succes5_renvoi_mean: float = Field(ge=0.0, le=100.0)
    succes5_renvoi_std: float = Field(ge=0.0, le=100.0)
    rappel5_renvoi_mean: float = Field(ge=0.0, le=100.0)
    rappel5_renvoi_std: float = Field(ge=0.0, le=100.0)
    case_6_counts: dict[str, int]
    couverture_insuffisante_pct: float = Field(ge=0.0, le=100.0)


class RefusalReportDTO(BaseModel):
    """Bilan hors-pli de la calibration des seuils de refus et de doute."""

    model_config = ConfigDict(frozen=True)

    refus_hors_champ_oof_pct: float = Field(ge=0.0, le=100.0)
    faux_refus_oof_pct: float = Field(ge=0.0, le=100.0)
    clarif_doute_oof_pct: float = Field(ge=0.0, le=100.0)
    prudence_doute_oof_pct: float = Field(ge=0.0, le=100.0)
    tau_score_med: float
    tau_haut_med: float
    tau_marge_med: float
    fold_metrics: list[dict[str, float]]


class ExperimentRowDTO(BaseModel):
    """Ligne validée et sérialisable pour reports/journal_experiences.csv."""

    model_config = ConfigDict(frozen=True)

    date_auteur: str
    commit: str
    modele: str
    variables: str
    reglages_protocole: str
    succes5_aveugle_moy_std: str
    rappel5_aveugle_moy_std: str
    succes5_equipe_moy_std: str
    rappel5_equipe_moy_std: str
    succes5_global_moy_std: str
    rappel5_global_moy_std: str
    couverture_insuffisante_pct: str
    refus_hors_champ_oof_pct: str
    faux_refus_oof_pct: str
    graine: str
    commentaire: str

    def to_csv_dict(self) -> dict[str, str]:
        """Exporte la ligne dans l'ordre exact des colonnes attendues par le journal CSV."""
        data = self.model_dump()
        return {col: str(data[col]) for col in JOURNAL_COLUMNS}


_ARTICLES_ADAPTER = TypeAdapter(list[ArticleDTO])
_QUESTIONS_ADAPTER = TypeAdapter(list[ValidationQuestionDTO])


def load_articles_dto(path: Path) -> list[ArticleDTO]:
    """Charge et valide le corpus des articles officiels à la frontière."""
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    return _ARTICLES_ADAPTER.validate_python(raw)


def load_validation_questions_dto(path: Path) -> list[ValidationQuestionDTO]:
    """Charge et valide le jeu de validation à la frontière en bloquant test.json."""
    assert_not_test_dataset(path)
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    return _QUESTIONS_ADAPTER.validate_python(raw)
