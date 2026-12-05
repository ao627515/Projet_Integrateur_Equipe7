"""Configuration applicative centralisée et fabrique de moteurs par profil."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_RERANKER_CANDIDATES,
)
from src.common.paths import DEFAULT_PROTOTYPE_CONFIG_PATH, EMBEDDING_CACHE_DIR
from src.retrieval.base import BaseRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.catalog import _build_rep_configs
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import RerankRetriever
from src.retrieval.semantic import SemanticRetriever

RetrievalMode = Literal["bm25_only", "hybrid_dense"]
FeatureSchema = Literal[
    "2_signals_bm25_only",
    "3_signals_hybrid_only",
    "6_signals_with_reranker",
]

_DEFAULT_METADATA_FALLBACK: dict[str, dict[str, Any]] = {
    "intfloat/multilingual-e5-large": {
        "licence": "MIT",
        "taille_go": 2.24,
        "dimension": 1024,
    },
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": {
        "licence": "Apache-2.0",
        "taille_go": 1.00,
        "dimension": 768,
    },
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "licence": "Apache-2.0",
        "taille_go": 0.22,
        "dimension": 384,
    },
    "jinaai/jina-reranker-v2-base-multilingual": {
        "licence": "CC-BY-NC-4.0",
        "taille_go": 1.10,
        "usage_note": "Usage non commercial uniquement",
    },
}


class ProfileConfig(BaseModel):
    """Paramètres immuables d'un profil d'exécution (standard, light ou personnalisé)."""

    model_config = ConfigDict(frozen=True)

    retrieval_mode: RetrievalMode = "hybrid_dense"
    embedding_model: str | None = None
    bm25_weight: float = Field(default=0.1, ge=0.0)
    dense_weight: float = Field(default=0.9, ge=0.0)
    use_reranker: bool = False
    reranker_model: str | None = None
    reranker_candidates: int = Field(default=DEFAULT_RERANKER_CANDIDATES, ge=1, le=50)
    stage1_max_false_refusal_rate: float = Field(default=0.04, gt=0.0, le=0.5)
    stage1_c_reg: float = Field(default=0.1, gt=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_coherent_pipeline(self) -> ProfileConfig:
        if self.retrieval_mode == "hybrid_dense":
            if not self.embedding_model or not self.embedding_model.strip():
                raise ValueError(
                    "Un profil en mode 'hybrid_dense' doit définir 'embedding_model'."
                )
            if (self.bm25_weight + self.dense_weight) <= 0.0:
                raise ValueError(
                    "La somme 'bm25_weight + dense_weight' doit être strictement positive."
                )
        if self.use_reranker:
            if self.retrieval_mode != "hybrid_dense":
                raise ValueError(
                    "'use_reranker=true' requiert 'retrieval_mode=\"hybrid_dense\"'."
                )
            if not self.reranker_model or not self.reranker_model.strip():
                raise ValueError(
                    "'use_reranker=true' requiert un identifiant 'reranker_model' valide."
                )
        return self

    @property
    def feature_schema(self) -> FeatureSchema:
        """Schéma exact des signaux extraits pour le filtre amont selon le profil."""
        if self.retrieval_mode == "bm25_only":
            return "2_signals_bm25_only"
        if self.use_reranker:
            return "6_signals_with_reranker"
        return "3_signals_hybrid_only"


class PrototypeConfig(BaseModel):
    """Configuration racine chargée depuis config/prototype_config.json."""

    model_config = ConfigDict(frozen=True)

    default_profile: str = Field(min_length=1)
    profiles: dict[str, ProfileConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_default_exists(self) -> PrototypeConfig:
        if self.default_profile not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            raise ValueError(
                f"default_profile='{self.default_profile}' absent des profils ({available})."
            )
        return self

    def get_profile(self, name: str | None = None) -> tuple[str, ProfileConfig]:
        """Résout un profil par nom (ou le profil par défaut) avec message d'erreur clair."""
        target = self.default_profile if name is None or not name.strip() else name.strip()
        if target not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            raise ValueError(
                f"Profil inconnu : '{target}'. Profils disponibles : {available}."
            )
        return target, self.profiles[target]


@dataclass(frozen=True, slots=True)
class RetrieverBundle:
    """Chaîne de recherche instanciée dynamiquement depuis un ProfileConfig."""

    profile_name: str
    profile: ProfileConfig
    bm25_retriever: BM25Retriever
    dense_retriever: SemanticRetriever | None
    hybrid_retriever: HybridRetriever | None
    rerank_retriever: RerankRetriever | None
    active_retriever: BaseRetriever


def load_prototype_config(
    path: Path = DEFAULT_PROTOTYPE_CONFIG_PATH,
) -> PrototypeConfig:
    """Charge et valide config/prototype_config.json."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {cfg_path}"
        )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return PrototypeConfig.model_validate(raw)


def _lookup_catalog_card(model_id: str) -> dict[str, Any]:
    """Lit les métadonnées depuis benchmark_catalog.MODEL_CARDS si présent, sinon repli interne."""
    try:
        from src.retrieval.benchmark_catalog import MODEL_CARDS

        for card in MODEL_CARDS.values():
            if getattr(card, "model_id", None) == model_id:
                return {
                    "licence": getattr(card, "licence", "Non spécifiée"),
                    "taille_go": getattr(
                        card, "taille_go_reference", getattr(card, "size_gb", None)
                    ),
                    "dimension": getattr(card, "dimension", None),
                    "usage_note": getattr(card, "notes", getattr(card, "usage_note", "")),
                }
    except Exception:
        pass
    return dict(_DEFAULT_METADATA_FALLBACK.get(model_id, {}))


def resolve_model_metadata(profile: ProfileConfig) -> dict[str, Any]:
    """Construit les métadonnées descriptives (modèle, licence, taille) sans noms en dur."""
    if profile.retrieval_mode == "bm25_only":
        return {
            "retrieval_mode": "bm25_only",
            "embedding_model": None,
            "licence": "Interne (BM25Okapi)",
            "taille_go": 0.0,
            "reranker_model": None,
            "reranker_licence": None,
            "usage_note": "Mode lexical pur sans téléchargement ONNX.",
        }

    emb_id = profile.embedding_model or ""
    emb_info = _lookup_catalog_card(emb_id)
    rerank_info = (
        _lookup_catalog_card(profile.reranker_model)
        if profile.use_reranker and profile.reranker_model
        else {}
    )
    emb_size = float(emb_info.get("taille_go") or 0.0)
    rerank_size = float(rerank_info.get("taille_go") or 0.0)
    return {
        "retrieval_mode": profile.retrieval_mode,
        "embedding_model": emb_id,
        "licence": emb_info.get("licence", "Non spécifiée"),
        "taille_go": round(emb_size + rerank_size, 2) if (emb_size or rerank_size) else None,
        "taille_embedding_go": round(emb_size, 2) if emb_size else None,
        "dimension": emb_info.get("dimension"),
        "reranker_model": profile.reranker_model if profile.use_reranker else None,
        "reranker_licence": rerank_info.get("licence") if profile.use_reranker else None,
        "taille_reranker_go": round(rerank_size, 2) if (profile.use_reranker and rerank_size) else None,
        "usage_note": rerank_info.get("usage_note") or emb_info.get("usage_note", ""),
    }


def build_retriever_from_profile(
    profile_name: str,
    profile: ProfileConfig,
    *,
    device: str = DEFAULT_EMBEDDING_DEVICE,
    embedding_backend: Any = None,
    reranker_backend: Any = None,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
) -> RetrieverBundle:
    """Fabrique le bundle de moteurs à partir d'un profil sans logique figée."""
    _, enriched_cfg, _ = _build_rep_configs()
    bm25_ret = BM25Retriever(
        name="BM25 enrichi",
        rep_config=enriched_cfg,
        k1=DEFAULT_BM25_K1,
        b=DEFAULT_BM25_B,
    )
    if profile.retrieval_mode == "bm25_only":
        return RetrieverBundle(
            profile_name=profile_name,
            profile=profile,
            bm25_retriever=bm25_ret,
            dense_retriever=None,
            hybrid_retriever=None,
            rerank_retriever=None,
            active_retriever=bm25_ret,
        )

    emb_id = profile.embedding_model or ""
    dense_ret = SemanticRetriever(
        name=f"Embeddings ({emb_id.rsplit('/', 1)[-1]})",
        backend=embedding_backend,
        include_metadata=True,
        model_name=emb_id,
        device=device,
        batch_size=DEFAULT_EMBEDDING_BATCH_SIZE,
        cache_dir=cache_dir,
    )
    hybrid_ret = HybridRetriever(
        name=f"Hybride BM25 + {emb_id.rsplit('/', 1)[-1]}",
        retrievers=[bm25_ret, dense_ret],
        mode="weighted",
        weights=[profile.bm25_weight, profile.dense_weight],
        confidence_retriever_idx=1,
    )
    if not profile.use_reranker:
        return RetrieverBundle(
            profile_name=profile_name,
            profile=profile,
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
            hybrid_retriever=hybrid_ret,
            rerank_retriever=None,
            active_retriever=hybrid_ret,
        )

    rerank_id = profile.reranker_model or ""
    rerank_ret = RerankRetriever(
        name=f"Hybride + {rerank_id.rsplit('/', 1)[-1]}",
        base_retriever=hybrid_ret,
        backend=reranker_backend,
        model_name=rerank_id,
        device=device,
        candidate_k=profile.reranker_candidates,
        include_metadata=True,
        cache_dir=cache_dir,
    )
    return RetrieverBundle(
        profile_name=profile_name,
        profile=profile,
        bm25_retriever=bm25_ret,
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        rerank_retriever=rerank_ret,
        active_retriever=rerank_ret,
    )


__all__ = [
    "FeatureSchema",
    "ProfileConfig",
    "PrototypeConfig",
    "RetrievalMode",
    "RetrieverBundle",
    "build_retriever_from_profile",
    "load_prototype_config",
    "resolve_model_metadata",
]
