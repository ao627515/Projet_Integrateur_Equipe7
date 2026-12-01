"""Lecteur dédié au jeu de test verrouillé conservant toutes les métadonnées d'analyse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.common.paths import DEFAULT_TEST_PATH
from src.retrieval.base import QueryInput


class TestQuestionDTO(BaseModel):
    """Contrat d'entrée complet d'une question pour l'évaluation finale et l'analyse d'erreurs."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    origine: Literal["aveugle", "equipe"]
    statut_champ: Literal["dans_le_champ", "hors_champ", "doute"]
    renvoi_externe: Literal["oui", "non", "na"]
    strate: str = Field(min_length=1)
    persona: str | None = None
    registre: str | None = None
    forme: str | None = None
    type_question: str | None = None
    famille_id: str | None = None
    difficulte: str | None = None
    comportement_attendu: str | None = None
    theme_titre: str | None = None
    source_pdf: str | None = None
    pages_pdf: list[str] = Field(default_factory=list)
    article_principal: int | None = Field(default=None, ge=1)
    articles_complementaires: list[int] = Field(default_factory=list)
    roles_articles_complementaires: list[Any] = Field(default_factory=list)
    nombres_cles: list[Any] = Field(default_factory=list)
    points_cles: list[dict[str, Any]] = Field(default_factory=list)
    variantes_acceptables: list[str] = Field(default_factory=list)

    def to_query_input(self) -> QueryInput:
        """Convertit vers QueryInput pur sans aucune métadonnée d'évaluation."""
        return QueryInput(id=self.id, text=self.question.strip())


_TEST_QUESTIONS_ADAPTER = TypeAdapter(list[TestQuestionDTO])


def load_test_questions_dto(
    path: Path = DEFAULT_TEST_PATH,
    *,
    allow_test_dataset: bool = False,
) -> list[TestQuestionDTO]:
    """Charge le jeu de test uniquement sur déverrouillage explicite."""
    if not allow_test_dataset:
        raise PermissionError(
            "Chargement de test.json bloqué par défaut. Passer allow_test_dataset=True "
            "uniquement lors du passage unique final."
        )
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    return _TEST_QUESTIONS_ADAPTER.validate_python(raw)


__all__ = ["TestQuestionDTO", "load_test_questions_dto"]
