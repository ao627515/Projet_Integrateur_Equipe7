"""Moteur de recherche lexical BM25Okapi conforme au contrat BaseRetriever."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.common.constants import DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_TOP_K
from src.retrieval.base import SearchResult, build_search_result
from src.retrieval.representations import (
    RepresentationConfig,
    build_article_text,
    preprocess_tokens,
)


def _article_numero(art: Any) -> int:
    return int(art["numero"] if isinstance(art, Mapping) else art.numero)


class BM25Retriever:
    """Recherche lexicale BM25 sur les 441 articles entiers."""

    def __init__(
        self,
        name: str = "BM25",
        rep_config: RepresentationConfig | None = None,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        normalize_by_query_len: bool = False,
    ) -> None:
        self.name = name
        self.rep_config = rep_config or RepresentationConfig()
        self.k1 = float(k1)
        self.b = float(b)
        self.normalize_by_query_len = bool(normalize_by_query_len)
        self._art_nums: list[int] = []
        self._bm25: BM25Okapi | None = None

    def index(self, articles: Sequence[Any]) -> None:
        """Indexe le corpus des articles triés par numéro croissant."""
        ordered = sorted(articles, key=_article_numero)
        self._art_nums = [_article_numero(art) for art in ordered]
        corpus_tokens = [
            preprocess_tokens(
                build_article_text(art, include_metadata=self.rep_config.include_metadata),
                self.rep_config,
            )
            for art in ordered
        ]
        self._bm25 = BM25Okapi(corpus_tokens, k1=self.k1, b=self.b)

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Calcule les scores BM25 alignés sur les numéros d'articles."""
        if self._bm25 is None:
            raise RuntimeError("Le moteur BM25 doit être indexé via .index(articles) avant .search().")
        q_tokens = preprocess_tokens(question, self.rep_config)
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
        if self.normalize_by_query_len and len(q_tokens) > 0:
            scores = scores / float(len(q_tokens))
        return self._art_nums, scores

    def search(self, question: str, top_k: int = DEFAULT_TOP_K) -> SearchResult:
        """Retourne les top_k articles classés par score BM25 décroissant."""
        art_nums, scores = self.score_all(question)
        return build_search_result(art_nums, scores, top_k=top_k)
