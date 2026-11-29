"""Moteur hybride combinant plusieurs moteurs BaseRetriever via stratégie injectable."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.retrieval.base import BaseRetriever, SearchResult, build_search_result
from src.retrieval.fusion import FusionStrategy, RRFFusion, WeightedMinMaxFusion


def _article_numero(art: Any) -> int:
    return int(art["numero"] if isinstance(art, Mapping) else art.numero)


class HybridRetriever:
    """Fusionne plusieurs moteurs BaseRetriever via une FusionStrategy injectable."""

    def __init__(
        self,
        name: str,
        retrievers: Sequence[BaseRetriever],
        fusion_strategy: FusionStrategy | None = None,
        mode: str = "rrf",
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        confidence_retriever_idx: int | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever nécessite au moins un moteur.")
        self.name = name
        self.retrievers = list(retrievers)
        if fusion_strategy is not None:
            self.fusion_strategy: FusionStrategy = fusion_strategy
        elif mode == "rrf":
            self.fusion_strategy = RRFFusion(rrf_k=rrf_k)
        elif mode == "weighted":
            self.fusion_strategy = WeightedMinMaxFusion()
        else:
            raise ValueError(f"Mode hybride non supporté : {mode}")

        if weights is None:
            self.weights = [1.0 / len(self.retrievers)] * len(self.retrievers)
        else:
            if len(weights) != len(self.retrievers):
                raise ValueError("Le nombre de poids doit correspondre au nombre de moteurs.")
            total = float(sum(weights))
            self.weights = (
                [float(w) / total for w in weights]
                if total > 0
                else [1.0 / len(self.retrievers)] * len(self.retrievers)
            )
        self.confidence_retriever_idx = confidence_retriever_idx
        self._art_nums: list[int] = []

    def index(self, articles: Sequence[Any]) -> None:
        """Indexe chaque moteur composant sur les mêmes articles."""
        ordered = sorted(articles, key=_article_numero)
        self._art_nums = [_article_numero(art) for art in ordered]
        for ret in self.retrievers:
            ret.index(ordered)

    def score_all(self, question: str) -> tuple[list[int], np.ndarray]:
        """Délègue la combinaison des vecteurs de scores à fusion_strategy."""
        if not self._art_nums:
            raise RuntimeError("HybridRetriever doit être indexé via .index(articles) avant .search().")

        score_arrays: list[np.ndarray] = []
        for ret in self.retrievers:
            nums, scores = ret.score_all(question)
            if nums != self._art_nums:
                raise RuntimeError("Désalignement des numéros d'articles entre moteurs hybrides.")
            score_arrays.append(scores)

        fused = self.fusion_strategy.fuse(self._art_nums, score_arrays, self.weights)
        return self._art_nums, fused

    def search(self, question: str, top_k: int = 5) -> SearchResult:
        """Retourne le top_k fusionné ; utilise confidence_retriever_idx pour s1/Δ12 si défini."""
        art_nums, fused_scores = self.score_all(question)
        result = build_search_result(art_nums, fused_scores, top_k=top_k)

        if self.confidence_retriever_idx is not None:
            _, conf_scores = self.retrievers[self.confidence_retriever_idx].score_all(question)
            top_conf = sorted((float(s) for s in conf_scores), reverse=True)
            s1 = top_conf[0] if top_conf else 0.0
            s2 = top_conf[1] if len(top_conf) > 1 else s1
            return SearchResult(
                top_articles=result.top_articles,
                s1=s1,
                s2=s2,
                delta_12=s1 - s2,
            )
        return result
