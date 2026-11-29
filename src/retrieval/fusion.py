"""Stratégies de fusion injectables pour la recherche hybride (principe Ouvert/Fermé)."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from src.common.constants import DEFAULT_RRF_K


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min <= 1e-12:
        return np.zeros_like(scores, dtype=float)
    return (scores - s_min) / (s_max - s_min)


@runtime_checkable
class FusionStrategy(Protocol):
    """Contrat d'une stratégie de combinaison de classements ou de scores."""

    def fuse(
        self,
        art_nums: Sequence[int],
        score_arrays: Sequence[np.ndarray],
        weights: Sequence[float],
    ) -> np.ndarray:
        """Retourne le vecteur de scores fusionnés aligné sur art_nums."""
        ...


class RRFFusion:
    """Fusion par rangs réciproques (Reciprocal Rank Fusion)."""

    def __init__(self, rrf_k: int = DEFAULT_RRF_K) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k doit être strictement positif.")
        self.rrf_k = int(rrf_k)

    def fuse(
        self,
        art_nums: Sequence[int],
        score_arrays: Sequence[np.ndarray],
        weights: Sequence[float],
    ) -> np.ndarray:
        fused = np.zeros(len(art_nums), dtype=float)
        for weight, scores in zip(weights, score_arrays):
            order = sorted(
                range(len(art_nums)),
                key=lambda idx: (-float(scores[idx]), int(art_nums[idx])),
            )
            ranks = np.empty(len(art_nums), dtype=float)
            for rank_pos, idx in enumerate(order, start=1):
                ranks[idx] = float(rank_pos)
            fused += weight * (1.0 / (float(self.rrf_k) + ranks))
        return fused


class WeightedMinMaxFusion:
    """Somme pondérée après normalisation min-max par requête."""

    def fuse(
        self,
        art_nums: Sequence[int],
        score_arrays: Sequence[np.ndarray],
        weights: Sequence[float],
    ) -> np.ndarray:
        fused = np.zeros(len(art_nums), dtype=float)
        for weight, scores in zip(weights, score_arrays):
            fused += weight * _minmax_normalize(scores)
        return fused
