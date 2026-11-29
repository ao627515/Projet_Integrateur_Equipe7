"""Moteur vectoriel TF-IDF cosinus (mots et n-grammes de caractères) conforme à BaseRetriever."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.retrieval.base import SearchResult, build_search_result
from src.retrieval.representations import (
    RepresentationConfig,
    build_article_text,
    preprocess_text,
)


def _article_numero(art: Any) -> int:
    return int(art["numero"] if isinstance(art, Mapping) else art.numero)


class TfidfRetriever:
    """Recherche vectorielle par similarité cosinus TF-IDF sur les 441 articles."""

    def __init__(
        self,
        name: str = "TF-IDF",
        rep_config: RepresentationConfig | None = None,
        analyzer: str = "word",
        ngram_range: tuple[int, int] = (1, 1),
        sublinear_tf: bool = False,
        min_df: int = 1,
    ) -> None:
        self.name = name
        self.rep_config = rep_config or RepresentationConfig()
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.sublinear_tf = bool(sublinear_tf)
        self.min_df = int(min_df)
        self._art_nums: list[int] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None

    def index(self, articles: Sequence[Any]) -> None:
        """Ajuste le TfidfVectorizer uniquement sur le corpus officiel des articles."""
        ordered = sorted(articles, key=_article_numero)
        self._art_nums = [_article_numero(art) for art in ordered]
        docs = [
            preprocess_text(
                build_article_text(art, include_metadata=self.rep_config.include_metadata),
                self.rep_config,
            )
            for art in ordered
        ]
        self._vectorizer = TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
            min_df=self.min_df,
            lowercase=False,
            norm="l2",
        )
        self._matrix = self._vectorizer.fit_transform(docs)

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Calcule la similarité cosinus (produit scalaire L2) entre la question et chaque article."""
        if self._vectorizer is None or self._matrix is None:
            raise RuntimeError("Le moteur TF-IDF doit être indexé via .index(articles) avant .search().")
        q_text = preprocess_text(question, self.rep_config)
        q_vec = self._vectorizer.transform([q_text])
        scores = (self._matrix @ q_vec.T).toarray().ravel().astype(float)
        return self._art_nums, scores

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        """Retourne les top_k articles classés par similarité cosinus décroissante."""
        art_nums, scores = self.score_all(question)
        return build_search_result(art_nums, scores, top_k=top_k)
