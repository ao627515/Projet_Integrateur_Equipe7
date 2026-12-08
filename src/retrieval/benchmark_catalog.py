"""Catalogue des systèmes comparés, fiches descriptives et fabrique des candidats."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_BENCHMARK_MODELS,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_FINETUNE_MODEL,
    DEFAULT_HYBRID_BM25_WEIGHT,
    DEFAULT_HYBRID_DENSE_WEIGHT,
    DEFAULT_RERANKER_CANDIDATES,
    DEFAULT_RERANKER_MODEL,
)
from src.common.paths import EMBEDDING_CACHE_DIR
from src.retrieval.base import BaseRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.fusion import WeightedMinMaxFusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.representations import RepresentationConfig
from src.retrieval.reranker import RerankRetriever
from src.retrieval.semantic import SemanticRetriever

REFERENCE_LEXICAL_ID = "bm25_enrichi"
REFERENCE_DENSE_ID = "emb_e5_large"
REFERENCE_HYBRID_ID = "hybride_e5_large"
REFERENCE_RERANK_ID = "hybride_e5_jina"

MINILM_MODEL_ID, MPNET_MODEL_ID, E5_LARGE_MODEL_ID = DEFAULT_EMBEDDING_BENCHMARK_MODELS
E5_SMALL_MODEL_ID = DEFAULT_FINETUNE_MODEL
JINA_RERANKER_ID = DEFAULT_RERANKER_MODEL

METHODOLOGICAL_JUSTIFICATION: dict[str, str] = {
    "pas_d_affinage_profond": (
        "Nous conservons d'abord les bi-encodeurs pré-entraînés gelés pour une comparaison directe "
        "en performance, coût et latence, puis évaluons scientifiquement le transfert progressif "
        "(extracteur gelé, tête légère seule, affinage partiel des 2 dernières couches et affinage complet) "
        "dans src/retrieval/affinage.py (reports/affinage_embeddings.md) sur les 5 plis groupés par famille "
        "(environ 112 questions dans_le_champ par pli d'entraînement contre 441 articles) afin de mesurer "
        "le compromis réel entre gain bootstrap et risque de surapprentissage."
    ),
    "exclusion_camembert_brut": (
        "Nous avons écarté camembert-base brut (pré-entraîné pour prédire des mots masqués) en "
        "extracteur gelé, car son espace vectoriel n'est pas adapté à la recherche asymétrique "
        "(question courte vers article long) sans des milliers de paires d'entraînement, à la "
        "différence des modèles de plongements multilingues entraînés par apprentissage contrastif."
    ),
    "protocole_validation_stricte": (
        "Toutes les mesures de qualité et de latence sont réalisées exclusivement sur "
        "validation.json (5 plis StratifiedGroupKFold groupés par famille_id, graine 42), "
        "sans aucun accès à test.json. Les intervalles de confiance à 95 % sont estimés par "
        "bootstrap apparié tiré par famille (10 000 tirages) face à BM25 enrichi."
    ),
}


@dataclass(frozen=True, slots=True)
class ModelCardInfo:
    """Fiche descriptive d'un système évalué (données d'entraînement, licence, taille, prétraitement, source)."""

    system_id: str
    label: str
    category: str
    model_id: str
    licence: str
    usage_commercial: bool
    taille_go_reference: float
    dimension: int | None
    pretraitement: str
    source_citation: str
    cache_patterns: tuple[str, ...] = ()
    notes: str = ""
    donnees_entrainement: str = ""
    parametres: str = ""
    version_legere: str = ""
    model_card_url: str = ""


@dataclass(frozen=True, slots=True)
class BenchmarkCandidate:
    """Association entre une fiche descriptive de modèle et son moteur BaseRetriever."""

    card: ModelCardInfo
    retriever: BaseRetriever
    shared_semantic_id: str | None = None
    release_after: tuple[Any, ...] = ()


MODEL_CARDS: dict[str, ModelCardInfo] = {
    "bm25_brut": ModelCardInfo(
        system_id="bm25_brut",
        label="Ref 2 : BM25 brut",
        category="lexical",
        model_id="rank-bm25 (BM25Okapi)",
        licence="Apache-2.0",
        usage_commercial=True,
        taille_go_reference=0.001,
        dimension=None,
        pretraitement="Texte seul, tokenisation simple sans stopwords ni stemming",
        source_citation="Robertson & Zaragoza (2009), BM25",
        notes="Référence lexicale initiale sans prétraitement",
        donnees_entrainement="Aucun pré-entraînement externe (statistiques IDF calculées uniquement sur les 441 articles du Code)",
        parametres="0 paramètre neuronal (< 1 Mo en mémoire)",
        version_legere="Déjà minimal (< 1 Mo, CPU uniquement)",
        model_card_url="https://github.com/dorianbrown/rank_bm25",
    ),
    "bm25_enrichi": ModelCardInfo(
        system_id="bm25_enrichi",
        label="Modele 1 : BM25 enrichi",
        category="lexical",
        model_id="rank-bm25 (BM25Okapi enrichi)",
        licence="Apache-2.0",
        usage_commercial=True,
        taille_go_reference=0.001,
        dimension=None,
        pretraitement="Titre+chapitre+section+texte, stopwords FR, SnowballStemmer, nombres normalisés",
        source_citation="Robertson & Zaragoza (2009), BM25 + prétraitement FR",
        notes="Meilleure référence lexicale réglée (référence principale pour le calcul des écarts)",
        donnees_entrainement="Aucun pré-entraînement externe (statistiques IDF sur les 441 articles + règles linguistiques FR)",
        parametres="0 paramètre neuronal (< 1 Mo en mémoire)",
        version_legere="Déjà minimal (< 1 Mo, CPU uniquement)",
        model_card_url="https://github.com/dorianbrown/rank_bm25",
    ),
    "emb_minilm": ModelCardInfo(
        system_id="emb_minilm",
        label="Embeddings : paraphrase-multilingual-MiniLM-L12-v2",
        category="embedding",
        model_id=MINILM_MODEL_ID,
        licence="Apache-2.0",
        usage_commercial=True,
        taille_go_reference=0.22,
        dimension=384,
        pretraitement="Titre+chapitre+section+texte, encodage ONNX quantifié, normalisation L2 (sans préfixe)",
        source_citation="Reimers & Gurevych (2020), Making Monolingual Sentence Embeddings Multilingual",
        cache_patterns=("paraphrase-multilingual-MiniLM-L12-v2",),
        notes="Modèle multilingue très léger (10x plus petit que e5-large)",
        donnees_entrainement="Distillation multilingue sur données parallèles et paires de paraphrases (~50 langues dont le français)",
        parametres="118 M paramètres (encodeur MiniLM 12 couches, dim. 384)",
        version_legere="Version ONNX quantifiée (int8) via FastEmbed (~240 Mo en cache)",
        model_card_url="https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ),
    "hybride_minilm": ModelCardInfo(
        system_id="hybride_minilm",
        label="Hybride léger (BM25 enrichi + MiniLM-L12-v2)",
        category="hybride",
        model_id=f"BM25 enrichi + {MINILM_MODEL_ID}",
        licence="Apache-2.0",
        usage_commercial=True,
        taille_go_reference=0.22,
        dimension=384,
        pretraitement="Fusion pondérée Min-Max (0.1 BM25 + 0.9 MiniLM-L12-v2) ; texte enrichi côté BM25 et dense",
        source_citation="BM25 + Reimers & Gurevych (2020)",
        cache_patterns=("paraphrase-multilingual-MiniLM-L12-v2",),
        notes="Variante hybride ultra-légère et 100 % commerciale pour mode contraint",
        donnees_entrainement="Identique à MiniLM-L12-v2 (~50 langues parallèles/paraphrases) + statistiques lexicales locales",
        parametres="118 M paramètres (MiniLM-L12-v2) + index BM25 (< 1 Mo)",
        version_legere="Déjà basé sur MiniLM-L12-v2 quantifié ONNX (~240 Mo)",
        model_card_url="https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ),
    "emb_mpnet": ModelCardInfo(
        system_id="emb_mpnet",
        label="Embeddings : paraphrase-multilingual-mpnet-base-v2",
        category="embedding",
        model_id=MPNET_MODEL_ID,
        licence="Apache-2.0",
        usage_commercial=True,
        taille_go_reference=1.00,
        dimension=768,
        pretraitement="Titre+chapitre+section+texte, encodage ONNX, normalisation L2 (sans préfixe)",
        source_citation="Reimers & Gurevych (2020), Sentence-Transformers",
        cache_patterns=("paraphrase-multilingual-mpnet-base-v2",),
        notes="Modèle multilingue intermédiaire (compromis taille/capacité)",
        donnees_entrainement="Distillation multilingue sur données parallèles et paires de paraphrases (~50 langues dont le français)",
        parametres="278 M paramètres (XLM-RoBERTa base distillé depuis MPNet, dim. 768)",
        version_legere="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (118 M, dim. 384)",
        model_card_url="https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    ),
    "emb_e5_small": ModelCardInfo(
        system_id="emb_e5_small",
        label="Embeddings : multilingual-e5-small",
        category="embedding",
        model_id=E5_SMALL_MODEL_ID,
        licence="MIT",
        usage_commercial=True,
        taille_go_reference=0.47,
        dimension=384,
        pretraitement="Titre+chapitre+section+texte, préfixes asymétriques obligatoires query:/passage:, normalisation L2",
        source_citation="Wang et al. (2024), Multilingual E5 Text Embeddings",
        cache_patterns=("multilingual-e5-small",),
        notes="Version légère de la famille E5 utilisée pour l'expérience de transfert progressif",
        donnees_entrainement="Pré-entraînement contrastif sur ~1 milliard de paires multilingues + affinage supervisé NLI/QA/recherche (~100 langues dont le français)",
        parametres="118 M paramètres (12 couches, dim. 384)",
        version_legere="Déjà la version légère de multilingual-e5-large (560 M) ; exportable en ONNX int8",
        model_card_url="https://huggingface.co/intfloat/multilingual-e5-small",
    ),
    "emb_e5_large": ModelCardInfo(
        system_id="emb_e5_large",
        label="Embeddings : multilingual-e5-large",
        category="embedding",
        model_id=E5_LARGE_MODEL_ID,
        licence="MIT",
        usage_commercial=True,
        taille_go_reference=2.24,
        dimension=1024,
        pretraitement="Titre+chapitre+section+texte, préfixes asymétriques obligatoires query:/passage:, normalisation L2",
        source_citation="Wang et al. (2024), Multilingual E5 Text Embeddings",
        cache_patterns=("multilingual-e5-large",),
        notes="Modèle dense lourd actuel, entraîné pour la recherche asymétrique",
        donnees_entrainement="Pré-entraînement contrastif sur ~1 milliard de paires multilingues + affinage supervisé NLI/QA/recherche (~100 langues dont le français)",
        parametres="560 M paramètres (XLM-RoBERTa large, dim. 1024)",
        version_legere="intfloat/multilingual-e5-small (118 M, dim. 384) ou intfloat/multilingual-e5-base (278 M, dim. 768)",
        model_card_url="https://huggingface.co/intfloat/multilingual-e5-large",
    ),
    "hybride_e5_large": ModelCardInfo(
        system_id="hybride_e5_large",
        label="Hybride sans Cross-Encoder (BM25 enrichi + e5-large)",
        category="hybride",
        model_id=f"BM25 enrichi + {E5_LARGE_MODEL_ID}",
        licence="MIT",
        usage_commercial=True,
        taille_go_reference=2.24,
        dimension=1024,
        pretraitement="Fusion pondérée Min-Max (0.1 BM25 + 0.9 e5-large) ; préfixes query:/passage: côté E5",
        source_citation="BM25 + Wang et al. (2024)",
        cache_patterns=("multilingual-e5-large",),
        notes="Chaîne hybride sans jina : licence 100 % commerciale, latence réduite",
        donnees_entrainement="Identique à multilingual-e5-large (~1 milliard de paires multilingues) + statistiques lexicales locales",
        parametres="560 M paramètres (e5-large) + index BM25 (< 1 Mo)",
        version_legere="Hybride léger BM25 enrichi + paraphrase-multilingual-MiniLM-L12-v2 (ou multilingual-e5-small)",
        model_card_url="https://huggingface.co/intfloat/multilingual-e5-large",
    ),
    "hybride_e5_jina": ModelCardInfo(
        system_id="hybride_e5_jina",
        label="Chaîne complète (Hybride BM25+e5-large + Cross-Encoder jina)",
        category="hybride_rerank",
        model_id=f"BM25 enrichi + {E5_LARGE_MODEL_ID} + {JINA_RERANKER_ID}",
        licence="CC-BY-NC-4.0 (jina) / MIT (e5-large)",
        usage_commercial=False,
        taille_go_reference=3.34,
        dimension=1024,
        pretraitement="Hybride top-15 (préfixes query:/passage: E5) puis reclassement conjoint Cross-Encoder (sigmoïde)",
        source_citation="Wang et al. (2024) + Jina AI (2024), jina-reranker-v2",
        cache_patterns=("multilingual-e5-large", "jina-reranker-v2-base-multilingual"),
        notes="Chaîne complète avec reclassement : licence non commerciale due à jina-reranker-v2",
        donnees_entrainement="e5-large (~1 milliard de paires) + jina-reranker-v2 entraîné sur MS MARCO, paires QA multilingues et données synthétiques (~100 langues)",
        parametres="560 M (e5-large) + 278 M (jina-reranker-v2-base-multilingual) = 838 M paramètres",
        version_legere="Hybride sans Cross-Encoder (BM25 + e5-large) ou Hybride léger (BM25 + MiniLM-L12-v2) ; sinon BAAI/bge-reranker-v2-m3 (Apache-2.0/MIT)",
        model_card_url="https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual",
    ),
}


def measure_cache_size_mb(cache_dir: Path, patterns: Sequence[str]) -> float | None:
    """Mesure la taille disque réelle (en Mo) des dossiers correspondants dans cache_dir."""
    if not patterns or not cache_dir.exists():
        return None
    matched = [
        entry
        for entry in cache_dir.iterdir()
        if entry.is_dir() and any(pat.lower() in entry.name.lower() for pat in patterns)
    ]
    if not matched:
        return None
    total_bytes = 0
    for directory in matched:
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                try:
                    total_bytes += file_path.stat().st_size
                except OSError:
                    continue
    return round(total_bytes / (1024.0 * 1024.0), 1) if total_bytes > 0 else None


def _build_hybrid_candidate(
    label: str,
    enriched_cfg: RepresentationConfig,
    k1: float,
    b: float,
    sem_ret: SemanticRetriever,
    weights: list[float],
) -> HybridRetriever:
    return HybridRetriever(
        label,
        retrievers=[BM25Retriever("BM25_sub", rep_config=enriched_cfg, k1=k1, b=b), sem_ret],
        fusion_strategy=WeightedMinMaxFusion(),
        weights=weights,
        confidence_retriever_idx=1,
    )


def build_default_benchmark_candidates(
    config: Any | None = None,
    selected_systems: Sequence[str] | None = None,
) -> list[BenchmarkCandidate]:
    """Construit la suite ordonnée des candidats filtrée par selected_systems si fourni."""
    device = getattr(config, "device", DEFAULT_EMBEDDING_DEVICE)
    batch_size = getattr(config, "batch_size", DEFAULT_EMBEDDING_BATCH_SIZE)
    cache_dir = Path(getattr(config, "cache_dir", EMBEDDING_CACHE_DIR))
    bm25_k1 = getattr(config, "bm25_k1", DEFAULT_BM25_K1)
    bm25_b = getattr(config, "bm25_b", DEFAULT_BM25_B)
    weights = [
        getattr(config, "bm25_weight", DEFAULT_HYBRID_BM25_WEIGHT),
        getattr(config, "dense_weight", DEFAULT_HYBRID_DENSE_WEIGHT),
    ]
    reranker_candidates = getattr(config, "reranker_candidates", DEFAULT_RERANKER_CANDIDATES)
    include_reranker = bool(getattr(config, "include_reranker", True))
    cfg_selected = getattr(config, "selected_systems", None)
    requested = list(selected_systems if selected_systems is not None else (cfg_selected or ()))

    if requested:
        unknown = [sid for sid in requested if sid not in MODEL_CARDS]
        if unknown:
            valid = ", ".join(MODEL_CARDS.keys())
            raise ValueError(f"Système(s) inconnu(s) : {unknown}. Choix valides : {valid}.")
        wanted = set(requested)
    else:
        wanted = set(MODEL_CARDS.keys())
        wanted.discard("emb_e5_small")
        if not include_reranker:
            wanted.discard("hybride_e5_jina")

    raw_cfg = RepresentationConfig(
        include_metadata=False, remove_stop=False, use_stemming=False, normalize_numbers=False
    )
    enriched_cfg = RepresentationConfig(
        include_metadata=True, remove_stop=True, use_stemming=True, normalize_numbers=True
    )

    candidates: list[BenchmarkCandidate] = []
    if "bm25_brut" in wanted:
        candidates.append(
            BenchmarkCandidate(
                card=MODEL_CARDS["bm25_brut"],
                retriever=BM25Retriever(
                    MODEL_CARDS["bm25_brut"].label, rep_config=raw_cfg, k1=bm25_k1, b=bm25_b
                ),
            )
        )
    if "bm25_enrichi" in wanted:
        candidates.append(
            BenchmarkCandidate(
                card=MODEL_CARDS["bm25_enrichi"],
                retriever=BM25Retriever(
                    MODEL_CARDS["bm25_enrichi"].label, rep_config=enriched_cfg, k1=bm25_k1, b=bm25_b
                ),
            )
        )

    need_minilm = bool({"emb_minilm", "hybride_minilm"} & wanted)
    if need_minilm:
        minilm_ret = SemanticRetriever(
            name=MODEL_CARDS["emb_minilm"].label,
            include_metadata=True,
            model_name=MINILM_MODEL_ID,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        if "emb_minilm" in wanted:
            candidates.append(
                BenchmarkCandidate(
                    card=MODEL_CARDS["emb_minilm"],
                    retriever=minilm_ret,
                    release_after=() if "hybride_minilm" in wanted else (minilm_ret,),
                )
            )
        if "hybride_minilm" in wanted:
            hyb_minilm = _build_hybrid_candidate(
                MODEL_CARDS["hybride_minilm"].label,
                enriched_cfg,
                bm25_k1,
                bm25_b,
                minilm_ret,
                weights,
            )
            candidates.append(
                BenchmarkCandidate(
                    card=MODEL_CARDS["hybride_minilm"],
                    retriever=hyb_minilm,
                    shared_semantic_id="emb_minilm" if "emb_minilm" in wanted else None,
                    release_after=(minilm_ret,),
                )
            )

    if "emb_mpnet" in wanted:
        mpnet_ret = SemanticRetriever(
            name=MODEL_CARDS["emb_mpnet"].label,
            include_metadata=True,
            model_name=MPNET_MODEL_ID,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        candidates.append(
            BenchmarkCandidate(
                card=MODEL_CARDS["emb_mpnet"],
                retriever=mpnet_ret,
                release_after=(mpnet_ret,),
            )
        )

    if "emb_e5_small" in wanted:
        e5_small_ret = SemanticRetriever(
            name=MODEL_CARDS["emb_e5_small"].label,
            include_metadata=True,
            model_name=E5_SMALL_MODEL_ID,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        candidates.append(
            BenchmarkCandidate(
                card=MODEL_CARDS["emb_e5_small"],
                retriever=e5_small_ret,
                release_after=(e5_small_ret,),
            )
        )

    need_e5 = bool({"emb_e5_large", "hybride_e5_large", "hybride_e5_jina"} & wanted)
    if need_e5:
        e5_ret = SemanticRetriever(
            name=MODEL_CARDS["emb_e5_large"].label,
            include_metadata=True,
            model_name=E5_LARGE_MODEL_ID,
            device=device,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        hyb_e5 = _build_hybrid_candidate(
            MODEL_CARDS["hybride_e5_large"].label, enriched_cfg, bm25_k1, bm25_b, e5_ret, weights
        )
        e5_users = [sid for sid in ("emb_e5_large", "hybride_e5_large") if sid in wanted]
        last_e5_owner = e5_users[-1] if e5_users else None
        shared_ref = "emb_e5_large" if "emb_e5_large" in wanted else None

        if "emb_e5_large" in wanted:
            candidates.append(
                BenchmarkCandidate(
                    card=MODEL_CARDS["emb_e5_large"],
                    retriever=e5_ret,
                    release_after=(e5_ret,) if last_e5_owner == "emb_e5_large" else (),
                )
            )
        if "hybride_e5_large" in wanted:
            candidates.append(
                BenchmarkCandidate(
                    card=MODEL_CARDS["hybride_e5_large"],
                    retriever=hyb_e5,
                    shared_semantic_id=shared_ref,
                    release_after=(e5_ret,) if last_e5_owner == "hybride_e5_large" else (),
                )
            )
        if "hybride_e5_jina" in wanted and include_reranker:
            rerank_ret = RerankRetriever(
                name=MODEL_CARDS["hybride_e5_jina"].label,
                base_retriever=hyb_e5,
                candidate_k=reranker_candidates,
                include_metadata=True,
                model_name=JINA_RERANKER_ID,
                device=device,
                cache_dir=cache_dir,
            )
            candidates.append(
                BenchmarkCandidate(
                    card=MODEL_CARDS["hybride_e5_jina"],
                    retriever=rerank_ret,
                    shared_semantic_id=shared_ref or ("hybride_e5_large" if "hybride_e5_large" in wanted else None),
                    release_after=(rerank_ret, e5_ret),
                )
            )

    return candidates


__all__ = [
    "BenchmarkCandidate",
    "E5_LARGE_MODEL_ID",
    "E5_SMALL_MODEL_ID",
    "JINA_RERANKER_ID",
    "METHODOLOGICAL_JUSTIFICATION",
    "MINILM_MODEL_ID",
    "MODEL_CARDS",
    "MPNET_MODEL_ID",
    "ModelCardInfo",
    "REFERENCE_DENSE_ID",
    "REFERENCE_HYBRID_ID",
    "REFERENCE_LEXICAL_ID",
    "REFERENCE_RERANK_ID",
    "build_default_benchmark_candidates",
    "measure_cache_size_mb",
]
