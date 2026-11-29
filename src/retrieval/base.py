"""Contrats et DTO internes purs (immuables, légers) pour la recherche d'articles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class QueryInput:
    """Requête interne réduite à l'identifiant et à l'énoncé brut (zéro champ annoté)."""

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class ScoredArticle:
    """Article classé avec son score de pertinence."""

    numero: int
    score: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Résultat d'une requête : top-k ordonné et signaux de confiance (s1, s2, Δ12)."""

    top_articles: tuple[ScoredArticle, ...]
    s1: float
    s2: float
    delta_12: float

    @property
    def top_numeros(self) -> list[int]:
        """Retourne les numéros d'articles classés dans l'ordre décroissant."""
        return [item.numero for item in self.top_articles]


@runtime_checkable
class BaseRetriever(Protocol):
    """Contrat commun à tous les moteurs de recherche (BM25, TF-IDF, sémantique, hybride)."""

    name: str

    def index(self, articles: Sequence[Any]) -> None:
        """Construit l'index uniquement à partir du corpus officiel des 441 articles."""
        ...

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Retourne (numeros_articles_ordonnes, scores_alignes) pour une question brute."""
        ...

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        """Retourne les top_k articles pertinents ainsi que s1, s2 et delta_12."""
        ...


def build_search_result(
    art_nums: list[int],
    scores: np.ndarray,
    top_k: int = 5,
) -> SearchResult:
    """Trie de façon déterministe (-score, numero) et construit le SearchResult interne."""
    if len(art_nums) == 0 or len(scores) == 0:
        return SearchResult(top_articles=(), s1=0.0, s2=0.0, delta_12=0.0)

    order = sorted(
        range(len(art_nums)),
        key=lambda idx: (-float(scores[idx]), int(art_nums[idx])),
    )
    ranked = tuple(
        ScoredArticle(numero=int(art_nums[idx]), score=float(scores[idx]))
        for idx in order[:top_k]
    )
    s1 = float(scores[order[0]])
    s2 = float(scores[order[1]]) if len(order) > 1 else s1
    return SearchResult(
        top_articles=ranked,
        s1=s1,
        s2=s2,
        delta_12=s1 - s2,
    )
