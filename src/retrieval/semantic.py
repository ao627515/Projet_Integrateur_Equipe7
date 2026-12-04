"""Moteur de recherche sémantique dense conforme au contrat BaseRetriever."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.common.constants import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from src.common.paths import EMBEDDING_CACHE_DIR
from src.retrieval.base import SearchResult, build_search_result
from src.retrieval.embeddings import EmbeddingBackend, FastEmbedBackend
from src.retrieval.representations import build_article_text


def _article_numero(art: Any) -> int:
    return int(art["numero"] if isinstance(art, Mapping) else art.numero)


class SemanticRetriever:
    """Moteur dense par similarité cosinus avec cache corpus/requêtes et bascule GPU/CPU."""

    def __init__(
        self,
        name: str = "Modele 6 : Embeddings denses",
        backend: EmbeddingBackend | None = None,
        include_metadata: bool = True,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        self.name = name
        self.include_metadata = include_metadata
        self.backend: EmbeddingBackend = (
            backend
            if backend is not None
            else FastEmbedBackend(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                cache_dir=cache_dir,
            )
        )
        self._art_nums: list[int] = []
        self._doc_matrix: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}

    @property
    def active_device(self) -> str:
        """Retourne le périphérique actif du backend ('cuda' ou 'cpu')."""
        return self.backend.active_device

    def index(self, articles: Sequence[Any]) -> None:
        """Encode les articles du corpus officiel (en réutilisant l'index si inchangé)."""
        ordered = sorted(articles, key=_article_numero)
        art_nums = [_article_numero(art) for art in ordered]
        if self._doc_matrix is not None and self._art_nums == art_nums:
            return
        texts = [build_article_text(art, include_metadata=self.include_metadata) for art in ordered]
        self._art_nums = art_nums
        self._doc_matrix = self.backend.encode_documents(texts)

    def _encode_query(self, question: str) -> np.ndarray:
        q_text = question.strip()
        cached = self._query_cache.get(q_text)
        if cached is not None:
            return cached
        vec = self.backend.encode_queries([q_text])[0]
        self._query_cache[q_text] = vec
        return vec

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Calcule la similarité cosinus entre la question et les 441 articles."""
        if self._doc_matrix is None:
            raise RuntimeError("SemanticRetriever doit être indexé via .index(articles) avant .search().")
        q_vec = self._encode_query(question)
        scores = np.asarray(self._doc_matrix @ q_vec, dtype=float)
        return self._art_nums, scores

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        """Retourne les top_k articles sémantiquement les plus proches."""
        art_nums, scores = self.score_all(question)
        return build_search_result(art_nums, scores, top_k=top_k)

    def release(self) -> None:
        """Libère la session ONNX du backend en conservant les vecteurs déjà encodés."""
        rel = getattr(self.backend, "release", None)
        if callable(rel):
            rel()

    def export_embeddings(self) -> tuple[list[int], np.ndarray]:
        """Exporte les numéros d'articles et la matrice d'embeddings encodée."""
        if self._doc_matrix is None:
            raise RuntimeError(
                "SemanticRetriever ne contient aucun embedding : appelez .index(articles) d'abord."
            )
        return list(self._art_nums), np.array(self._doc_matrix, dtype=np.float32, copy=True)

    def load_precomputed_embeddings(
        self, art_nums: Sequence[int], doc_matrix: np.ndarray
    ) -> None:
        """Charge une matrice d'embeddings pré-calculée sans ré-encoder les articles."""
        matrix = np.asarray(doc_matrix, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("La matrice d'embeddings pré-calculée doit être 2D et non vide.")
        if len(art_nums) != int(matrix.shape[0]):
            raise ValueError(
                f"Incohérence d'index : {len(art_nums)} numéros pour {matrix.shape[0]} vecteurs."
            )
        self._art_nums = [int(n) for n in art_nums]
        self._doc_matrix = matrix
        self._query_cache.clear()


__all__ = ["SemanticRetriever"]
