"""Catalogue des configurations d'expériences et des grilles de réglage hors-pli."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.retrieval.base import BaseRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.fusion import FusionStrategy, RRFFusion, WeightedMinMaxFusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.representations import RepresentationConfig
from src.retrieval.semantic import SemanticRetriever
from src.retrieval.tfidf import TfidfRetriever


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """Description d'une expérience d'évaluation sur un moteur BaseRetriever."""

    name: str
    variables_desc: str
    protocol_desc: str
    retriever: BaseRetriever
    comment: str


@dataclass(frozen=True, slots=True)
class TuningSpec:
    """Description d'une grille de réglage hors-pli injectée dans le pipeline."""

    name: str
    variables_desc: str
    grid_desc: str
    candidates: tuple[tuple[str, Callable[[], BaseRetriever]], ...]


def build_rep_configs() -> tuple[RepresentationConfig, RepresentationConfig, RepresentationConfig]:
    """Construit les trois profils de représentation lexicale partagés."""
    raw_cfg = RepresentationConfig(
        include_metadata=False,
        remove_stop=False,
        use_stemming=False,
        normalize_numbers=False,
    )
    enriched_cfg = RepresentationConfig(
        include_metadata=True,
        remove_stop=True,
        use_stemming=True,
        normalize_numbers=True,
    )
    char_cfg = RepresentationConfig(
        include_metadata=True,
        remove_stop=False,
        use_stemming=False,
        normalize_numbers=True,
    )
    return raw_cfg, enriched_cfg, char_cfg


def _short_model_name(model_name: str) -> str:
    return model_name.rsplit("/", 1)[-1]


def build_semantic_retriever(config: RetrievalExperimentConfig | None = None) -> SemanticRetriever:
    """Instancie le moteur sémantique configuré (GPU/CPU avec cache en mémoire)."""
    cfg = config or RetrievalExperimentConfig()
    short = _short_model_name(cfg.embedding_model)
    return SemanticRetriever(
        name=f"Modele 6 : Embeddings ({short})",
        include_metadata=True,
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
        cache_dir=cfg.embedding_cache_dir,
    )


def _make_hybrid_char(
    name: str,
    enriched_cfg: RepresentationConfig,
    char_cfg: RepresentationConfig,
    k1: float,
    b: float,
    strategy: FusionStrategy,
    weights: list[float],
) -> HybridRetriever:
    """Assemble un moteur hybride BM25 enrichi + TF-IDF caractères (3-5)."""
    return HybridRetriever(
        name,
        retrievers=[
            BM25Retriever("BM25_sub", rep_config=enriched_cfg, k1=k1, b=b),
            TfidfRetriever(
                "TFIDF_char_sub",
                rep_config=char_cfg,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            ),
        ],
        fusion_strategy=strategy,
        weights=weights,
        confidence_retriever_idx=1,
    )


def make_hybrid_semantic(
    name: str,
    enriched_cfg: RepresentationConfig,
    k1: float,
    b: float,
    sem_ret: BaseRetriever,
    strategy: FusionStrategy,
    weights: list[float],
) -> HybridRetriever:
    """Assemble un moteur hybride BM25 enrichi + Embeddings avec confiance cosinus dense."""
    return HybridRetriever(
        name,
        retrievers=[
            BM25Retriever("BM25_sub", rep_config=enriched_cfg, k1=k1, b=b),
            sem_ret,
        ],
        fusion_strategy=strategy,
        weights=weights,
        confidence_retriever_idx=1,
    )


def build_default_experiments(
    config: RetrievalExperimentConfig | None = None,
    semantic_retriever: BaseRetriever | None = None,
) -> list[ExperimentSpec]:
    """Construit la suite standard à partir des hyperparamètres centralisés dans config."""
    cfg = config or RetrievalExperimentConfig()
    k1, b, rrf_k, n_splits = cfg.bm25_k1, cfg.bm25_b, cfg.rrf_k, cfg.n_splits
    raw_cfg, enriched_cfg, char_cfg = _build_rep_configs()

    specs = [
        ExperimentSpec(
            name="Ref 1 : TF-IDF brut",
            variables_desc="texte seul, mots bruts sans stemming",
            protocol_desc=f"TfidfVectorizer(word, (1,1)); StratifiedGroupKFold(k={n_splits})",
            retriever=TfidfRetriever(
                "Ref 1 : TF-IDF brut", rep_config=raw_cfg, analyzer="word", ngram_range=(1, 1)
            ),
            comment="Première référence lexicale élémentaire",
        ),
        ExperimentSpec(
            name="Ref 2 : BM25 brut (baseline officielle)",
            variables_desc="texte seul, tokenisation simple sans stopwords",
            protocol_desc=f"BM25Okapi(k1={k1}, b={b}); StratifiedGroupKFold(k={n_splits})",
            retriever=BM25Retriever("Ref 2 : BM25 brut", rep_config=raw_cfg, k1=k1, b=b),
            comment="Référence lexicale initiale à dépasser",
        ),
        ExperimentSpec(
            name="Modele 1 : BM25 enrichi",
            variables_desc="titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres",
            protocol_desc=f"BM25Okapi(k1={k1}, b={b}); StratifiedGroupKFold(k={n_splits})",
            retriever=BM25Retriever("Modele 1 : BM25 enrichi", rep_config=enriched_cfg, k1=k1, b=b),
            comment="Test de l'apport des métadonnées et du prétraitement français",
        ),
        ExperimentSpec(
            name="Modele 2 : TF-IDF n-grammes enrichi",
            variables_desc="titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres",
            protocol_desc=f"TfidfVectorizer(word, (1,2), sublinear_tf=True); StratifiedGroupKFold(k={n_splits})",
            retriever=TfidfRetriever(
                "Modele 2 : TF-IDF n-grammes enrichi",
                rep_config=enriched_cfg,
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
            ),
            comment="Modèle vectoriel unigrammes+bigrammes avec pondération sous-linéaire",
        ),
        ExperimentSpec(
            name="Modele 3 : TF-IDF caracteres (3-5)",
            variables_desc="titre+chapitre+section+texte, nombres normalisés, sous-mots 3-5",
            protocol_desc=f"TfidfVectorizer(char_wb, (3,5), sublinear_tf=True); StratifiedGroupKFold(k={n_splits})",
            retriever=TfidfRetriever(
                "Modele 3 : TF-IDF caracteres (3-5)",
                rep_config=char_cfg,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            ),
            comment="Capture morphologique et tolérance aux variantes orthographiques",
        ),
        ExperimentSpec(
            name="Modele 4 : Hybride RRF (BM25 enrichi + TF-IDF ngram)",
            variables_desc="représentation enrichie combinée",
            protocol_desc=f"HybridRetriever(mode='rrf', k={rrf_k}, w=0.5/0.5); StratifiedGroupKFold(k={n_splits})",
            retriever=HybridRetriever(
                "Modele 4 : Hybride RRF (BM25 + TF-IDF ngram)",
                retrievers=[
                    BM25Retriever("BM25_sub", rep_config=enriched_cfg, k1=k1, b=b),
                    TfidfRetriever(
                        "TFIDF_sub",
                        rep_config=enriched_cfg,
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ],
                fusion_strategy=RRFFusion(rrf_k=rrf_k),
                weights=[0.5, 0.5],
                confidence_retriever_idx=1,
            ),
            comment="Fusion de rangs RRF avec confiance cosinus TF-IDF",
        ),
        ExperimentSpec(
            name="Modele 5 : Hybride RRF (BM25 enrichi + TF-IDF char)",
            variables_desc="représentation enrichie + sous-mots 3-5",
            protocol_desc=f"HybridRetriever(mode='rrf', k={rrf_k}, w=0.5/0.5); StratifiedGroupKFold(k={n_splits})",
            retriever=_make_hybrid_char(
                "Modele 5 : Hybride RRF (BM25 + TF-IDF char)",
                enriched_cfg=enriched_cfg,
                char_cfg=char_cfg,
                k1=k1,
                b=b,
                strategy=RRFFusion(rrf_k=rrf_k),
                weights=[0.5, 0.5],
            ),
            comment="Fusion de rangs RRF BM25 enrichi + sous-mots caractères",
        ),
    ]

    if cfg.enable_semantic:
        sem_ret = semantic_retriever if semantic_retriever is not None else build_semantic_retriever(cfg)
        for idx, model_name in enumerate(cfg.embedding_benchmark_models):
            suffix = chr(ord("a") + idx)
            short_m = _short_model_name(model_name)
            spec_name = f"Modele 6{suffix} : Embeddings ({short_m})"
            ret = (
                sem_ret
                if model_name == cfg.embedding_model
                else SemanticRetriever(
                    name=spec_name,
                    include_metadata=True,
                    model_name=model_name,
                    device=cfg.embedding_device,
                    batch_size=cfg.embedding_batch_size,
                    cache_dir=cfg.embedding_cache_dir,
                )
            )
            specs.append(
                ExperimentSpec(
                    name=spec_name,
                    variables_desc="titre+chapitre+section+texte, vecteurs denses L2",
                    protocol_desc=f"SemanticRetriever({short_m}, device={cfg.embedding_device}); StratifiedGroupKFold(k={n_splits})",
                    retriever=ret,
                    comment=f"Comparaison dense au sein de la catégorie embeddings ({short_m})",
                )
            )
        specs.append(
            ExperimentSpec(
                name="Modele 7 : Hybride RRF (BM25 enrichi + Embeddings)",
                variables_desc="représentation lexicale enrichie + plongements denses",
                protocol_desc=f"HybridRetriever(mode='rrf', k={rrf_k}, w=0.5/0.5); StratifiedGroupKFold(k={n_splits})",
                retriever=_make_hybrid_semantic(
                    "Modele 7 : Hybride RRF (BM25 + Embeddings)",
                    enriched_cfg=enriched_cfg,
                    k1=k1,
                    b=b,
                    sem_ret=sem_ret,
                    strategy=RRFFusion(rrf_k=rrf_k),
                    weights=[0.5, 0.5],
                ),
                comment="Fusion lexicale + sémantique avec confiance cosinus dense",
            )
        )

    return specs


def build_default_tuning_specs(
    config: RetrievalExperimentConfig | None = None,
    semantic_retriever: BaseRetriever | None = None,
) -> list[TuningSpec]:
    """Construit les grilles de réglage hors-pli à partir des paramètres de config."""
    cfg = config or RetrievalExperimentConfig()
    _, enriched_cfg, char_cfg = _build_rep_configs()

    bm25_candidates = tuple(
        (
            f"k1={k1}, b={b}",
            lambda k1=k1, b=b: BM25Retriever(
                f"BM25(k1={k1},b={b})", rep_config=enriched_cfg, k1=k1, b=b
            ),
        )
        for k1 in cfg.bm25_k1_grid
        for b in cfg.bm25_b_grid
    )

    hybrid_char_candidates = tuple(
        (
            f"mode=rrf, k={rk}, w_bm25={wb}",
            lambda rk=rk, wb=wb: _make_hybrid_char(
                f"Hyb(rrf,k={rk},w={wb})",
                enriched_cfg=enriched_cfg,
                char_cfg=char_cfg,
                k1=cfg.bm25_k1,
                b=cfg.bm25_b,
                strategy=RRFFusion(rrf_k=rk),
                weights=[wb, round(1.0 - wb, 2)],
            ),
        )
        for rk in cfg.rrf_k_grid
        for wb in cfg.hybrid_weights_grid
    ) + tuple(
        (
            f"mode=weighted, w_bm25={wb}",
            lambda wb=wb: _make_hybrid_char(
                f"Hyb(weighted,w={wb})",
                enriched_cfg=enriched_cfg,
                char_cfg=char_cfg,
                k1=cfg.bm25_k1,
                b=cfg.bm25_b,
                strategy=WeightedMinMaxFusion(),
                weights=[wb, round(1.0 - wb, 2)],
            ),
        )
        for wb in cfg.hybrid_weights_grid
    )

    specs = [
        TuningSpec(
            name="Reglage OOF : BM25 enrichi",
            variables_desc="titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres",
            grid_desc=f"Grille {len(bm25_candidates)} comb. (k1,b) hors-pli StratifiedGroupKFold(k={cfg.n_splits})",
            candidates=bm25_candidates,
        ),
        TuningSpec(
            name="Reglage OOF : Hybride (BM25 + TF-IDF char)",
            variables_desc="représentation enrichie + sous-mots 3-5",
            grid_desc=f"Grille {len(hybrid_char_candidates)} comb. (mode, rrf_k, w) hors-pli StratifiedGroupKFold(k={cfg.n_splits})",
            candidates=hybrid_char_candidates,
        ),
    ]

    if cfg.enable_semantic:
        sem_ret = semantic_retriever if semantic_retriever is not None else build_semantic_retriever(cfg)
        hybrid_sem_candidates = tuple(
            (
                f"mode=rrf, k={rk}, w_bm25={wb}",
                lambda rk=rk, wb=wb: _make_hybrid_semantic(
                    f"HybSem(rrf,k={rk},w={wb})",
                    enriched_cfg=enriched_cfg,
                    k1=cfg.bm25_k1,
                    b=cfg.bm25_b,
                    sem_ret=sem_ret,
                    strategy=RRFFusion(rrf_k=rk),
                    weights=[wb, round(1.0 - wb, 2)],
                ),
            )
            for rk in cfg.rrf_k_grid
            for wb in cfg.hybrid_weights_grid
        ) + tuple(
            (
                f"mode=weighted, w_bm25={wb}",
                lambda wb=wb: _make_hybrid_semantic(
                    f"HybSem(weighted,w={wb})",
                    enriched_cfg=enriched_cfg,
                    k1=cfg.bm25_k1,
                    b=cfg.bm25_b,
                    sem_ret=sem_ret,
                    strategy=WeightedMinMaxFusion(),
                    weights=[wb, round(1.0 - wb, 2)],
                ),
            )
            for wb in cfg.hybrid_weights_grid
        )
        specs.append(
            TuningSpec(
                name="Reglage OOF : Hybride (BM25 + Embeddings)",
                variables_desc="représentation lexicale enrichie + plongements denses",
                grid_desc=f"Grille {len(hybrid_sem_candidates)} comb. (mode, rrf_k, w) hors-pli StratifiedGroupKFold(k={cfg.n_splits})",
                candidates=hybrid_sem_candidates,
            )
        )

    return specs


_build_rep_configs = build_rep_configs
_make_hybrid_semantic = make_hybrid_semantic


__all__ = [
    "ExperimentSpec",
    "TuningSpec",
    "build_default_experiments",
    "build_default_tuning_specs",
    "build_rep_configs",
    "build_semantic_retriever",
    "make_hybrid_semantic",
]
