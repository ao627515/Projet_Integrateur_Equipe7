"""Reclassement Cross-Encoder ONNX multi-GPU / CPU conforme au contrat BaseRetriever."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from src.common.constants import (
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_RERANKER_CANDIDATES,
    DEFAULT_RERANKER_MODEL,
)
from src.common.paths import EMBEDDING_CACHE_DIR
from src.retrieval.base import BaseRetriever, SearchResult, build_search_result
from src.retrieval.embeddings import (
    load_fastembed_session,
    resolve_onnx_providers,
)
from src.retrieval.representations import build_article_text


def _article_numero(art: Any) -> int:
    return int(art["numero"] if isinstance(art, Mapping) else art.numero)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Convertit des logits bruts de cross-encoder en scores bornés dans ]0, 1[."""
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


@runtime_checkable
class RerankerBackend(Protocol):
    """Contrat injectable de reclassement conjoint (question, passages)."""

    @property
    def model_name(self) -> str:
        """Identifiant du modèle Cross-Encoder."""
        ...

    @property
    def active_device(self) -> str:
        """Périphérique actif ('cuda', 'rocm', 'dml', 'coreml' ou 'cpu')."""
        ...

    def score_pairs(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Retourne un vecteur de scores dans [0, 1] aligné avec documents."""
        ...


class FastEmbedRerankerBackend:
    """Reclasseur ONNX FastEmbed multi-GPU avec repli CPU automatique."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        batch_size: int = 16,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        show_progress: bool = True,
    ) -> None:
        self._model_name = model_name
        self.requested_device = device
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.show_progress = show_progress
        effective_device = (
            "cpu" if device.strip().lower() == "auto" and "int8" in model_name.lower() else device
        )
        self._providers, self._active_device = resolve_onnx_providers(effective_device)
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """Retourne l'identifiant du modèle configuré."""
        return self._model_name

    @property
    def active_device(self) -> str:
        """Retourne le périphérique sélectionné ou actif."""
        return self._active_device

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model, self._providers, self._active_device = load_fastembed_session(
            TextCrossEncoder,
            model_name=self._model_name,
            cache_dir=self.cache_dir,
            providers=self._providers,
            active_device=self._active_device,
            kind_label="Cross-Encoder",
            show_progress=self.show_progress,
        )
        return self._model

    def score_pairs(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Calcule les scores sigmoïdes pour chaque paire (query, document)."""
        if not documents:
            return np.zeros(0, dtype=np.float32)
        model = self._ensure_model()
        raw_scores = list(model.rerank(query, list(documents), batch_size=self.batch_size))
        return sigmoid(np.asarray(raw_scores, dtype=np.float64))

    def release(self) -> None:
        """Libère la session ONNX de la mémoire vidéo/système."""
        self._model = None
        gc.collect()


class RerankRetriever:
    """Moteur en 2 étapes : présélection par base_retriever puis reclassement Cross-Encoder."""

    def __init__(
        self,
        name: str,
        base_retriever: BaseRetriever,
        backend: RerankerBackend | None = None,
        candidate_k: int = DEFAULT_RERANKER_CANDIDATES,
        include_metadata: bool = True,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        batch_size: int = 16,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        self.name = name
        self.base_retriever = base_retriever
        self.candidate_k = max(1, int(candidate_k))
        self.include_metadata = include_metadata
        self.backend: RerankerBackend = (
            backend
            if backend is not None
            else FastEmbedRerankerBackend(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                cache_dir=cache_dir,
            )
        )
        self._art_nums: list[int] = []
        self._article_texts: dict[int, str] = {}
        self._query_cache: dict[str, np.ndarray] = {}

    @property
    def active_device(self) -> str:
        """Retourne le périphérique actif du backend Cross-Encoder."""
        return self.backend.active_device

    def index(self, articles: Sequence[Any]) -> None:
        """Indexe base_retriever et mémorise les textes officiels pour le reclassement."""
        ordered = sorted(articles, key=_article_numero)
        art_nums = [_article_numero(art) for art in ordered]
        if self._art_nums != art_nums:
            self._art_nums = art_nums
            self._article_texts = {
                _article_numero(art): build_article_text(art, include_metadata=self.include_metadata)
                for art in ordered
            }
            self._query_cache.clear()
        self.base_retriever.index(ordered)

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Reclasse les candidate_k premiers articles puis retourne les scores sur tout le corpus."""
        if not self._art_nums:
            raise RuntimeError("RerankRetriever doit être indexé via .index(articles) avant .search().")
        q_text = question.strip()
        cached = self._query_cache.get(q_text)
        if cached is not None:
            return self._art_nums, cached

        art_nums, base_scores = self.base_retriever.score_all(q_text)
        order = sorted(
            range(len(art_nums)),
            key=lambda idx: (-float(base_scores[idx]), int(art_nums[idx])),
        )
        top_indices = order[: self.candidate_k]
        docs = [self._article_texts[art_nums[idx]] for idx in top_indices]
        ce_scores = self.backend.score_pairs(q_text, docs)

        merged = np.zeros(len(art_nums), dtype=float)
        for idx, sc in zip(top_indices, ce_scores):
            merged[idx] = float(sc)
        self._query_cache[q_text] = merged
        return self._art_nums, merged

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        """Retourne le top_k reclassé avec s1, s2 et delta_12 issus du Cross-Encoder."""
        art_nums, scores = self.score_all(question)
        return build_search_result(art_nums, scores, top_k=top_k)

    def release(self) -> None:
        """Libère la session ONNX du backend en conservant les scores en cache."""
        rel = getattr(self.backend, "release", None)
        if callable(rel):
            rel()


__all__ = [
    "FastEmbedRerankerBackend",
    "RerankRetriever",
    "RerankerBackend",
    "sigmoid",
]
