"""Assemblage réutilisable du système de recherche retenu et de son 1er filtre de refus."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RERANKER_CANDIDATES,
    DEFAULT_TOP_K,
)
from src.common.io import atomic_write_text
from src.generation.cascade import CascadeAssistant
from src.generation.schemas import ActionType, GenerationRequestDTO
from src.retrieval.base import BaseRetriever, QueryInput, build_search_result
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.catalog import (
    build_rep_configs,
    build_semantic_retriever,
    make_hybrid_semantic,
)
from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.evaluation import read_field
from src.retrieval.fusion import WeightedMinMaxFusion
from src.retrieval.refusal_benchmark import (
    calibrate_prob_thresholds,
    decide_prob_action,
    distribution_stats,
    extract_statut_champ,
)
from src.retrieval.representations import extract_question_text
from src.retrieval.reranker import RerankerBackend, RerankRetriever
from src.retrieval.schemas import ArticleDTO
from src.retrieval.tfidf import TfidfRetriever


@dataclass(frozen=True, slots=True)
class SelectedRetrievalConfig:
    """Hyperparamètres figés de la chaîne de recherche et du filtre amont multi-signaux."""

    model_label: str = "Chaine retenue (Hybride BM25+E5 + Cross-Encoder)"
    bm25_weight: float = 0.1
    dense_weight: float = 0.9
    candidate_k: int = DEFAULT_RERANKER_CANDIDATES
    top_k: int = DEFAULT_TOP_K
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    refusal_option: str = "filtre_amont_multisignaux_cross_encoder"
    max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE
    random_state: int = DEFAULT_RANDOM_STATE
    stage1_features_cache_path: Path | None = None


@dataclass(frozen=True, slots=True)
class Stage1RefusalDecision:
    """Décision amont du 1er filtre chiffré (avant tout appel au 2e filtre LLM)."""

    action: ActionType
    prob_hors_champ: float
    tau_doute: float
    tau_refus: float
    features: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SelectedQueryResult:
    """Sortie complète d'une requête avec relevé sans et avec 2e filtre."""

    question_id: str
    stage1_top15_numeros: tuple[int, ...]
    stage1_top15_scores: tuple[float, ...]
    top5_numeros: tuple[int, ...]
    top5_scores: tuple[float, ...]
    stage1_action: ActionType
    stage1_prob_hc: float
    stage1_tau_doute: float
    stage1_tau_refus: float
    retrieval_latency_ms: float
    final_action: ActionType
    decided_by: str
    total_latency_ms: float
    llm_model_used: str | None = None
    llm_error_message: str | None = None
    llm_articles_cites: tuple[int, ...] = ()
    llm_citations_valides: bool | None = None
    llm_renvoi_externe_detecte: bool | None = None
    llm_prompt_tokens: int | None = None
    llm_completion_tokens: int | None = None


def extract_stage1_refusal_features(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    rerank_scores: np.ndarray,
) -> np.ndarray:
    """Extrait les 6 indicateurs numériques du filtre amont (dense, BM25 et Cross-Encoder)."""
    d_s1, _, _, _, _, d_z1 = distribution_stats(dense_scores)
    _, _, _, _, _, b_z1 = distribution_stats(bm25_scores)

    c_arr = np.asarray(rerank_scores, dtype=float)
    pos_c = np.sort(c_arr[c_arr > 0.0])[::-1] if np.any(c_arr > 0.0) else np.zeros(1)
    pos_c_clip = np.clip(pos_c, 1e-6, 1.0 - 1e-6)
    ce_logits = np.log(pos_c_clip / (1.0 - pos_c_clip))
    c_l1 = float(ce_logits[0])
    c_l2 = float(ce_logits[1]) if len(ce_logits) > 1 else c_l1
    c_lm5 = float(ce_logits[:5].mean())
    return np.asarray([d_s1, d_z1, b_z1, c_l1, c_l1 - c_l2, c_lm5], dtype=float)


class Stage1RefusalFilter:
    """Filtre amont multi-signaux (Cross-Encoder + dense + BM25) calibré sur validation."""

    def __init__(
        self,
        *,
        max_false_refusal_rate: float = DEFAULT_MAX_FALSE_REFUSAL_RATE,
        random_state: int = DEFAULT_RANDOM_STATE,
        features_cache_path: Path | None = None,
    ) -> None:
        self.max_false_refusal_rate = float(max_false_refusal_rate)
        self.random_state = int(random_state)
        self.features_cache_path = features_cache_path
        self._clf: Pipeline | None = None
        self.tau_doute_: float | None = None
        self.tau_refus_: float | None = None
        self.loaded_features_from_cache_: bool = False

    @property
    def is_fitted(self) -> bool:
        """Indique si le classifieur et les seuils ont été calibrés sur validation."""
        return (
            self._clf is not None
            and self.tau_doute_ is not None
            and self.tau_refus_ is not None
        )

    def _build_classifier(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def fit(
        self,
        validation_items: Sequence[Any],
        dense_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        rerank_retriever: BaseRetriever,
        *,
        features_cache_path: Path | None = None,
    ) -> Stage1RefusalFilter:
        """Calibre le classifieur logistique et les seuils (tau_doute, tau_refus) sur validation."""
        if not validation_items:
            raise ValueError("validation_items ne peut pas être vide pour calibrer le filtre amont.")

        statuts = [extract_statut_champ(item) for item in validation_items]
        cache_path = features_cache_path if features_cache_path is not None else self.features_cache_path
        cache_sig = hashlib.sha256(
            json.dumps(
                {
                    "ids": [str(read_field(it, "id")) for it in validation_items],
                    "dense": getattr(dense_retriever, "name", type(dense_retriever).__name__),
                    "bm25": getattr(bm25_retriever, "name", type(bm25_retriever).__name__),
                    "rerank": getattr(rerank_retriever, "name", type(rerank_retriever).__name__),
                    "candidate_k": getattr(rerank_retriever, "candidate_k", None),
                },
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        features: np.ndarray | None = None
        self.loaded_features_from_cache_ = False
        if cache_path is not None and cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    cached.get("signature") == cache_sig
                    and isinstance(cached.get("features"), list)
                    and len(cached["features"]) == len(validation_items)
                ):
                    features = np.asarray(cached["features"], dtype=float)
                    self.loaded_features_from_cache_ = True
            except Exception:
                features = None

        if features is None:
            features_list: list[np.ndarray] = []
            items_iter: Any = validation_items
            if len(validation_items) > 10:
                try:
                    from tqdm.auto import tqdm

                    items_iter = tqdm(
                        validation_items,
                        total=len(validation_items),
                        desc="Calibration filtre amont multi-signaux",
                        leave=False,
                    )
                except ImportError:
                    pass
            for item in items_iter:
                q_text = extract_question_text(item)
                _, d_scores = dense_retriever.score_all(q_text)
                _, b_scores = bm25_retriever.score_all(q_text)
                _, c_scores = rerank_retriever.score_all(q_text)
                features_list.append(extract_stage1_refusal_features(d_scores, b_scores, c_scores))
            features = np.vstack(features_list)
            if cache_path is not None:
                atomic_write_text(
                    cache_path,
                    json.dumps(
                        {
                            "signature": cache_sig,
                            "features": features.tolist(),
                        },
                        ensure_ascii=False,
                    ),
                )
        fit_idx = [
            i for i, st in enumerate(statuts) if st in ("dans_le_champ", "hors_champ")
        ]
        if not fit_idx:
            raise ValueError("Aucun exemple dans_le_champ/hors_champ pour entraîner le filtre amont.")

        y_fit = np.array([1 if statuts[i] == "hors_champ" else 0 for i in fit_idx], dtype=int)
        n_unique = len(np.unique(y_fit))
        if n_unique < 2:
            raise ValueError("Les deux classes dans_le_champ et hors_champ sont requises.")

        clf = self._build_classifier()
        n_inner = min(5, int(np.bincount(y_fit).min()))
        if n_inner >= 2:
            inner_cv = StratifiedKFold(
                n_splits=n_inner, shuffle=True, random_state=self.random_state
            )
            oof_fit_probs = cross_val_predict(
                self._build_classifier(),
                features[fit_idx],
                y_fit,
                cv=inner_cv,
                method="predict_proba",
            )[:, 1]
        else:
            clf.fit(features[fit_idx], y_fit)
            oof_fit_probs = clf.predict_proba(features[fit_idx])[:, 1]

        clf.fit(features[fit_idx], y_fit)
        fit_prob_map = {idx: float(prob) for idx, prob in zip(fit_idx, oof_fit_probs)}
        p_train = np.array(
            [
                fit_prob_map[i]
                if i in fit_prob_map
                else float(clf.predict_proba(features[i : i + 1])[0, 1])
                for i in range(len(validation_items))
            ],
            dtype=float,
        )
        tau_doute, tau_refus = calibrate_prob_thresholds(
            p_train,
            statuts,
            self.max_false_refusal_rate,
        )
        self._clf = clf
        self.tau_doute_ = tau_doute
        self.tau_refus_ = tau_refus
        return self

    def predict_from_scores(
        self,
        dense_scores: np.ndarray,
        bm25_scores: np.ndarray,
        rerank_scores: np.ndarray,
    ) -> Stage1RefusalDecision:
        """Prédit P(hors_champ) et l'action amont sans 2e filtre."""
        if not self.is_fitted or self._clf is None:
            raise RuntimeError("Stage1RefusalFilter doit être calibré via .fit() avant prédiction.")
        assert self.tau_doute_ is not None and self.tau_refus_ is not None

        feats = extract_stage1_refusal_features(dense_scores, bm25_scores, rerank_scores)
        prob_hc = float(np.clip(self._clf.predict_proba(feats.reshape(1, -1))[0, 1], 0.0, 1.0))
        action = decide_prob_action(prob_hc, self.tau_doute_, self.tau_refus_)
        return Stage1RefusalDecision(
            action=action,  # type: ignore[arg-type]
            prob_hors_champ=prob_hc,
            tau_doute=self.tau_doute_,
            tau_refus=self.tau_refus_,
            features=tuple(float(v) for v in feats),
        )


class SelectedRetrievalPipeline:
    """Pipeline complet : recherche à 2 étages, filtre amont multi-signaux et vérificateur LLM."""

    def __init__(
        self,
        *,
        bm25_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        hybrid_retriever: BaseRetriever,
        rerank_retriever: BaseRetriever,
        refusal_filter: Stage1RefusalFilter,
        cascade_assistant: CascadeAssistant | None = None,
        config: SelectedRetrievalConfig | None = None,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.hybrid_retriever = hybrid_retriever
        self.rerank_retriever = rerank_retriever
        self.refusal_filter = refusal_filter
        self.cascade_assistant = cascade_assistant
        self.config = config or SelectedRetrievalConfig()

    def index(self, articles: Sequence[Any]) -> None:
        """Indexe tous les composants sur les articles officiels uniquement."""
        self.bm25_retriever.index(articles)
        self.dense_retriever.index(articles)
        self.hybrid_retriever.index(articles)
        self.rerank_retriever.index(articles)

    def fit(self, articles: Sequence[Any], validation_items: Sequence[Any]) -> SelectedRetrievalPipeline:
        """Indexe les articles et calibre le filtre amont multi-signaux sur validation."""
        self.index(articles)
        self.refusal_filter.fit(
            validation_items,
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever,
            rerank_retriever=self.rerank_retriever,
        )
        return self

    def evaluate_query(
        self,
        query_input: QueryInput,
        articles_by_num: Mapping[int, ArticleDTO],
    ) -> SelectedQueryResult:
        """Exécute la recherche, relève l'action sans 2e filtre puis avec 2e filtre."""
        t0 = time.perf_counter()
        _, d_scores = self.dense_retriever.score_all(query_input.text)
        _, b_scores = self.bm25_retriever.score_all(query_input.text)
        h_nums, h_scores = self.hybrid_retriever.score_all(query_input.text)
        r_nums, c_scores = self.rerank_retriever.score_all(query_input.text)

        stage1_hyb = build_search_result(h_nums, h_scores, top_k=self.config.candidate_k)
        stage2_rerank = build_search_result(r_nums, c_scores, top_k=self.config.top_k)
        stage1_decision = self.refusal_filter.predict_from_scores(d_scores, b_scores, c_scores)
        retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        top5_numeros = tuple(item.numero for item in stage2_rerank.top_articles)
        top5_scores = tuple(round(float(item.score), 6) for item in stage2_rerank.top_articles)
        stage1_top15_numeros = tuple(item.numero for item in stage1_hyb.top_articles)
        stage1_top15_scores = tuple(
            round(float(item.score), 6) for item in stage1_hyb.top_articles
        )

        if self.cascade_assistant is not None:
            top5_articles = tuple(
                articles_by_num[num] for num in top5_numeros if num in articles_by_num
            )
            gen_req = GenerationRequestDTO(
                query=query_input,
                articles=top5_articles,
                stage1_action=stage1_decision.action,
                stage1_prob_hc=stage1_decision.prob_hors_champ,
            )
            cascade_dec = self.cascade_assistant.decide(gen_req)
            verif = cascade_dec.verification
            return SelectedQueryResult(
                question_id=query_input.id,
                stage1_top15_numeros=stage1_top15_numeros,
                stage1_top15_scores=stage1_top15_scores,
                top5_numeros=top5_numeros,
                top5_scores=top5_scores,
                stage1_action=stage1_decision.action,
                stage1_prob_hc=round(stage1_decision.prob_hors_champ, 6),
                stage1_tau_doute=round(stage1_decision.tau_doute, 6),
                stage1_tau_refus=round(stage1_decision.tau_refus, 6),
                retrieval_latency_ms=retrieval_latency_ms,
                final_action=cascade_dec.final_action,
                decided_by=cascade_dec.decided_by,
                total_latency_ms=round(retrieval_latency_ms + cascade_dec.total_latency_ms, 2),
                llm_model_used=cascade_dec.model_used,
                llm_error_message=cascade_dec.error_message,
                llm_articles_cites=verif.articles_cites if verif is not None else (),
                llm_citations_valides=verif.citations_valides if verif is not None else None,
                llm_renvoi_externe_detecte=(
                    verif.renvoi_externe_detecte if verif is not None else None
                ),
                llm_prompt_tokens=cascade_dec.prompt_tokens,
                llm_completion_tokens=cascade_dec.completion_tokens,
            )

        return SelectedQueryResult(
            question_id=query_input.id,
            stage1_top15_numeros=stage1_top15_numeros,
            stage1_top15_scores=stage1_top15_scores,
            top5_numeros=top5_numeros,
            top5_scores=top5_scores,
            stage1_action=stage1_decision.action,
            stage1_prob_hc=round(stage1_decision.prob_hors_champ, 6),
            stage1_tau_doute=round(stage1_decision.tau_doute, 6),
            stage1_tau_refus=round(stage1_decision.tau_refus, 6),
            retrieval_latency_ms=retrieval_latency_ms,
            final_action=stage1_decision.action,
            decided_by="stage1_retrieval",
            total_latency_ms=retrieval_latency_ms,
        )


def build_selected_retrieval_pipeline(
    config: SelectedRetrievalConfig | None = None,
    *,
    retrieval_config: RetrievalExperimentConfig | None = None,
    dense_retriever: BaseRetriever | None = None,
    rerank_backend: RerankerBackend | None = None,
    cascade_assistant: CascadeAssistant | None = None,
) -> SelectedRetrievalPipeline:
    """Construit le pipeline retenu prêt à être indexé, calibré sur validation et exécuté."""
    sel_cfg = config or SelectedRetrievalConfig()
    ret_cfg = retrieval_config or RetrievalExperimentConfig()
    _, enriched_cfg, _ = build_rep_configs()

    bm25_ret = BM25Retriever(
        "BM25_enrichi_stage1",
        rep_config=enriched_cfg,
        k1=sel_cfg.bm25_k1,
        b=sel_cfg.bm25_b,
    )
    dense_ret = (
        dense_retriever
        if dense_retriever is not None
        else build_semantic_retriever(ret_cfg)
    )
    hybrid_ret = make_hybrid_semantic(
        "Hybride (BM25 + Embeddings)",
        enriched_cfg=enriched_cfg,
        k1=sel_cfg.bm25_k1,
        b=sel_cfg.bm25_b,
        sem_ret=dense_ret,
        strategy=WeightedMinMaxFusion(),
        weights=[sel_cfg.bm25_weight, sel_cfg.dense_weight],
    )
    rerank_ret = RerankRetriever(
        name=sel_cfg.model_label,
        base_retriever=hybrid_ret,
        backend=rerank_backend,
        candidate_k=sel_cfg.candidate_k,
        include_metadata=True,
        model_name=ret_cfg.reranker_model,
        device=ret_cfg.embedding_device,
        cache_dir=ret_cfg.embedding_cache_dir,
    )
    refusal_filter = Stage1RefusalFilter(
        max_false_refusal_rate=sel_cfg.max_false_refusal_rate,
        random_state=sel_cfg.random_state,
        features_cache_path=sel_cfg.stage1_features_cache_path,
    )
    return SelectedRetrievalPipeline(
        bm25_retriever=bm25_ret,
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        rerank_retriever=rerank_ret,
        refusal_filter=refusal_filter,
        cascade_assistant=cascade_assistant,
        config=sel_cfg,
    )


def build_reference_retrievers(
    config: SelectedRetrievalConfig | None = None,
    *,
    retrieval_config: RetrievalExperimentConfig | None = None,
    shared_dense: BaseRetriever | None = None,
) -> list[tuple[str, BaseRetriever]]:
    """Construit les 4 moteurs de comparaison pour l'évaluation finale sur test.json."""
    sel_cfg = config or SelectedRetrievalConfig()
    ret_cfg = retrieval_config or RetrievalExperimentConfig()
    raw_cfg, enriched_cfg, _ = build_rep_configs()
    dense_ret = shared_dense if shared_dense is not None else build_semantic_retriever(ret_cfg)

    return [
        (
            "Ref 1 : TF-IDF brut",
            TfidfRetriever(
                "Ref 1 : TF-IDF brut",
                rep_config=raw_cfg,
                analyzer="word",
                ngram_range=(1, 1),
            ),
        ),
        (
            "Ref 2 : BM25 brut (baseline officielle)",
            BM25Retriever(
                "Ref 2 : BM25 brut",
                rep_config=raw_cfg,
                k1=sel_cfg.bm25_k1,
                b=sel_cfg.bm25_b,
            ),
        ),
        (
            "Modele 1 : BM25 enrichi",
            BM25Retriever(
                "Modele 1 : BM25 enrichi",
                rep_config=enriched_cfg,
                k1=sel_cfg.bm25_k1,
                b=sel_cfg.bm25_b,
            ),
        ),
        (
            "Reglage OOF : Hybride (BM25 0.1 + E5-large)",
            make_hybrid_semantic(
                "Reglage OOF : Hybride (BM25 0.1 + E5-large)",
                enriched_cfg=enriched_cfg,
                k1=sel_cfg.bm25_k1,
                b=sel_cfg.bm25_b,
                sem_ret=dense_ret,
                strategy=WeightedMinMaxFusion(),
                weights=[sel_cfg.bm25_weight, sel_cfg.dense_weight],
            ),
        ),
    ]


__all__ = [
    "SelectedQueryResult",
    "SelectedRetrievalConfig",
    "SelectedRetrievalPipeline",
    "Stage1RefusalDecision",
    "Stage1RefusalFilter",
    "build_reference_retrievers",
    "build_selected_retrieval_pipeline",
    "extract_stage1_refusal_features",
]
