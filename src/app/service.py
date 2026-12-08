"""Couche service unifiée : garde-fous, recherche locale, filtre amont et bascule LLM."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.app.artifacts import (
    JsonStage1Scorer,
    extract_profile_stage1_features,
    load_articles_index,
    load_model_card,
)
from src.app.config import (
    RetrieverBundle,
    build_retriever_from_profile,
    load_prototype_config,
)
from src.app.schemas import (
    LEGAL_DISCLAIMER,
    ArticleSnippetDTO,
    AskResponseDTO,
    ConfidenceLevel,
    HealthResponseDTO,
    ServiceMode,
)
from src.app.telemetry import (
    AppInteractionLogger,
    JsonlAppInteractionLogger,
    build_telemetry_record,
)
from src.common.constants import DEFAULT_EMBEDDING_DEVICE, DEFAULT_TOP_K
from src.common.io import sha256_file
from src.common.paths import (
    DEFAULT_APP_LOG_PATH,
    DEFAULT_ARTICLES_INDEX_PATH,
    DEFAULT_CORPUS_PATH,
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_PROTOTYPE_CONFIG_PATH,
    DEFAULT_STAGE1_MODEL_PATH,
    EMBEDDING_CACHE_DIR,
    MODELS_DIR,
)
from src.generation.cascade import CascadeAssistant
from src.generation.factory import try_build_cascade_assistant
from src.generation.safety import (
    check_illicit_request,
    check_prompt_injection,
    detect_and_redact_pii,
    sanitize_input_text,
    sanitize_model_output,
    validate_question_text,
)
from src.generation.schemas import ActionType, GenerationRequestDTO
from src.retrieval.base import QueryInput, build_search_result
from src.retrieval.schemas import ArticleDTO, load_articles_dto

_EXCERPT_MAX_CHARS: int = 220

_EXTERNAL_REF_PATTERN = re.compile(
    r"\b(?:d[eé]cret|arr[eê]t[eé]|convention\s+collective|voie\s+r[eé]glementaire|"
    r"texte\s+r[eé]glementaire|textes\s+d['\u2019]application)\b",
    re.IGNORECASE,
)


def classify_documentary_confidence(
    prob_hc: float,
    tau_doute: float,
    tau_refus: float,
) -> ConfidenceLevel:
    """Convertit P(hors_champ) en niveau de confiance selon les seuils calibrés."""
    if prob_hc >= tau_refus:
        return "Faible"
    if prob_hc >= tau_doute:
        return "Moderee"
    return "Elevee"


def _has_external_reference(articles: Sequence[ArticleDTO]) -> bool:
    return any(_EXTERNAL_REF_PATTERN.search(art.texte) for art in articles)


def _format_articles_summary(
    snippets: Sequence[ArticleSnippetDTO],
    *,
    action: ActionType,
    degraded: bool = False,
) -> str:
    if not snippets:
        return (
            "Aucun extrait officiel suffisamment pertinent n'a été identifié dans "
            "le Code du travail (loi n° 013-2026/ALP)."
        )
    refs = ", ".join(f"Article {item.numero}" for item in snippets)
    header = (
        f"Synthèse IA momentanément indisponible : affichage direct des extraits officiels ({refs})."
        if degraded
        else f"Extraits officiels retenus ({refs})."
    )
    if action == "demander_clarification":
        header += " La question reste partiellement ambiguë : vérifiez les extraits ci-dessous ou précisez votre situation."
    header += " Attention : en mode articles seuls, les extraits affichés peuvent ne pas répondre à la question."
    lines = [header]
    for item in snippets[:3]:
        excerpt = item.texte.strip()
        if len(excerpt) > _EXCERPT_MAX_CHARS:
            excerpt = excerpt[: _EXCERPT_MAX_CHARS - 3].rstrip() + "..."
        lines.append(f"- Article {item.numero} ({item.section or item.chapitre}) : {excerpt}")
    return "\n".join(lines)


class AssistantService:
    """Service applicatif unique partagé entre FastAPI, Streamlit et tests hors ligne."""

    def __init__(
        self,
        *,
        bundle: RetrieverBundle,
        articles_by_num: Mapping[int, ArticleDTO],
        scorer: JsonStage1Scorer,
        model_card: Mapping[str, Any],
        cascade_assistant: CascadeAssistant | None = None,
        llm_status_reason: str = "",
        app_log_path: Path = DEFAULT_APP_LOG_PATH,
        interaction_logger: AppInteractionLogger | None = None,
    ) -> None:
        self.bundle = bundle
        self.articles_by_num = dict(articles_by_num)
        self.scorer = scorer
        self.model_card = dict(model_card)
        self.cascade_assistant = cascade_assistant
        self.llm_status_reason = llm_status_reason
        self.app_log_path = Path(app_log_path)
        self.interaction_logger: AppInteractionLogger = (
            interaction_logger
            if interaction_logger is not None
            else JsonlAppInteractionLogger(self.app_log_path)
        )

    @classmethod
    def from_artifacts(
        cls,
        *,
        profile_name: str | None = None,
        config_path: Path = DEFAULT_PROTOTYPE_CONFIG_PATH,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        models_dir: Path = MODELS_DIR,
        device: str = DEFAULT_EMBEDDING_DEVICE,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        embedding_backend: Any = None,
        reranker_backend: Any = None,
        cascade_assistant: CascadeAssistant | None = None,
        enable_llm: bool = True,
        app_log_path: Path = DEFAULT_APP_LOG_PATH,
        interaction_logger: AppInteractionLogger | None = None,
    ) -> AssistantService:
        """Charge la configuration, l'index .npz pré-calculé et le modèle Stage 1 JSON."""
        selected_profile = profile_name
        if selected_profile is None:
            selected_profile = os.environ.get("PROTOTYPE_PROFILE", "").strip() or None

        proto_cfg = load_prototype_config(config_path)
        active_name, profile = proto_cfg.get_profile(selected_profile)
        target_dir = Path(models_dir)
        scorer = JsonStage1Scorer.load(target_dir / DEFAULT_STAGE1_MODEL_PATH.name)
        model_card = load_model_card(target_dir / DEFAULT_MODEL_CARD_PATH.name)

        if scorer.feature_schema != profile.feature_schema or scorer.profile_name != active_name:
            raise ValueError(
                f"Artefacts incohérents dans {target_dir} : profil attendu '{active_name}' "
                f"({profile.feature_schema}), trouvé '{scorer.profile_name}' "
                f"({scorer.feature_schema}). Relancez "
                f"'python -m src.app.build_index --profile {active_name}'."
            )

        articles = load_articles_dto(Path(corpus_path))
        if scorer.corpus_sha256 != sha256_file(Path(corpus_path)):
            raise ValueError(
                "Le corpus a changé depuis la dernière indexation. Relancez "
                f"'python -m src.app.build_index --profile {active_name}'."
            )

        bundle = build_retriever_from_profile(
            active_name,
            profile,
            device=device,
            embedding_backend=embedding_backend,
            reranker_backend=reranker_backend,
            cache_dir=cache_dir,
        )
        if bundle.dense_retriever is not None:
            artifact = load_articles_index(target_dir / DEFAULT_ARTICLES_INDEX_PATH.name)
            if artifact.embedding_model != (profile.embedding_model or ""):
                raise ValueError(
                    f"Modèle d'embeddings incompatible dans articles_index.npz "
                    f"('{artifact.embedding_model}' != '{profile.embedding_model}'). Relancez "
                    f"'python -m src.app.build_index --profile {active_name}'."
                )
            bundle.dense_retriever.load_precomputed_embeddings(
                artifact.art_nums, artifact.doc_matrix
            )
        bundle.active_retriever.index(articles)

        llm_reason = ""
        resolved_cascade = cascade_assistant
        if resolved_cascade is None and enable_llm:
            init_res = try_build_cascade_assistant()
            resolved_cascade = init_res.assistant
            llm_reason = init_res.reason if not init_res.ready else ""
        elif resolved_cascade is None and not enable_llm:
            llm_reason = "Synthèse IA désactivée par configuration."

        return cls(
            bundle=bundle,
            articles_by_num={art.numero: art for art in articles},
            scorer=scorer,
            model_card=model_card,
            cascade_assistant=resolved_cascade,
            llm_status_reason=llm_reason,
            app_log_path=app_log_path,
            interaction_logger=interaction_logger,
        )

    def health(self) -> HealthResponseDTO:
        """Expose l'état de santé dynamique issu de models/fiche_modele.json."""
        return HealthResponseDTO(
            status="ok",
            profile_name=str(self.model_card.get("profile_name", self.bundle.profile_name)),
            feature_schema=str(
                self.model_card.get("feature_schema", self.scorer.feature_schema)
            ),
            model_metadata=dict(self.model_card.get("model_metadata", {})),
            versions=dict(self.model_card.get("versions", {})),
            metrics_validation=dict(self.model_card.get("metrics_validation", {})),
            limitations=tuple(self.model_card.get("limitations", ())),
            articles_count=len(self.articles_by_num),
            llm_ready=self.cascade_assistant is not None,
            llm_status_reason=self.llm_status_reason or None,
        )

    def _score_stage1_and_retrieve(
        self,
        query_text: str,
        top_k: int,
    ) -> tuple[list[int], np.ndarray, Any]:
        """Exécute la recherche locale et le score Stage 1 sans dérive avec build_index."""
        _, b_scores = self.bundle.bm25_retriever.score_all(query_text)
        d_scores: np.ndarray | None = None
        if self.bundle.dense_retriever is not None:
            _, d_scores = self.bundle.dense_retriever.score_all(query_text)

        r_scores: np.ndarray | None = None
        if self.bundle.rerank_retriever is not None:
            nums, r_scores = self.bundle.rerank_retriever.score_all(query_text)
            active_scores = r_scores
        else:
            nums, active_scores = self.bundle.active_retriever.score_all(query_text)

        feats = extract_profile_stage1_features(
            self.scorer.feature_schema,
            bm25_scores=b_scores,
            dense_scores=d_scores,
            rerank_scores=r_scores,
        )
        return nums, active_scores, self.scorer.decide(feats)

    def _finalize_response(
        self,
        *,
        question_id: str,
        mode_demande: ServiceMode,
        top_k: int,
        action: ActionType,
        decided_by: str,
        mode_effectif: ServiceMode,
        reponse: str,
        confidence: ConfidenceLevel,
        prob_hc: float,
        t0: float,
        pii_detected: bool,
        pii_types: tuple[str, ...],
        illicit_blocked: bool = False,
        illicit_rule: str | None = None,
        bascule_degradee: bool = False,
        raison_degradee: str | None = None,
        snippets: tuple[ArticleSnippetDTO, ...] = (),
        articles_cites: tuple[int, ...] = (),
        citations_valides: bool | None = None,
        ext_ref: bool = False,
        warnings_list: Sequence[str] = (),
        model_used: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> AskResponseDTO:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp = AskResponseDTO(
            question_id=question_id,
            action=action,
            decided_by=decided_by,
            mode_effectif=mode_effectif,
            bascule_degradee=bascule_degradee,
            raison_degradee=raison_degradee,
            reponse=reponse,
            articles=snippets,
            articles_cites=articles_cites,
            citations_valides=citations_valides,
            confiance_documentaire=confidence,
            prob_hors_champ=round(prob_hc, 4),
            renvoi_externe_detecte=ext_ref,
            avertissements=tuple(warnings_list),
            model_used=model_used,
            profile_name=self.bundle.profile_name,
            latency_ms=latency_ms,
        )
        versions = self.model_card.get("versions", {})
        self.interaction_logger.record(
            build_telemetry_record(
                question_id=question_id,
                profile_name=self.bundle.profile_name,
                profile=self.bundle.profile,
                tau_doute=self.scorer.tau_doute,
                tau_refus=self.scorer.tau_refus,
                git_commit=str(versions.get("git_commit") or "inconnu"),
                mode_demande=mode_demande,
                top_k=top_k,
                validation_status="ok",
                pii_detected=pii_detected,
                pii_types=pii_types,
                illicit_blocked=illicit_blocked,
                illicit_rule=illicit_rule,
                decided_by=resp.decided_by,
                latency_ms=latency_ms,
                response=resp,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )
        return resp

    def ask(
        self,
        question: str,
        *,
        mode: ServiceMode = "complet",
        top_k: int = DEFAULT_TOP_K,
    ) -> AskResponseDTO:
        """Traite une question : validation, masquage PII, recherche et réponse."""
        t0 = time.perf_counter()
        validation = validate_question_text(question)
        if not validation.allowed:
            raw_hash = hashlib.sha256(str(question).encode("utf-8")).hexdigest()[:10].upper()
            versions = self.model_card.get("versions", {})
            self.interaction_logger.record(
                build_telemetry_record(
                    question_id=f"Q_INV_{raw_hash}",
                    profile_name=self.bundle.profile_name,
                    profile=self.bundle.profile,
                    tau_doute=self.scorer.tau_doute,
                    tau_refus=self.scorer.tau_refus,
                    git_commit=str(versions.get("git_commit") or "inconnu"),
                    mode_demande=mode,
                    top_k=top_k,
                    validation_status=validation.reason_code,
                    pii_detected=False,
                    pii_types=(),
                    illicit_blocked=False,
                    illicit_rule=None,
                    decided_by="input_validation",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
            raise ValueError(validation.user_message)

        cleaned_question = sanitize_input_text(question)
        pii_res = detect_and_redact_pii(cleaned_question)
        safe_query = pii_res.sanitized_text
        question_id = f"Q_{hashlib.sha256(safe_query.encode('utf-8')).hexdigest()[:10].upper()}"
        warnings_list: list[str] = (
            [pii_res.warning_message]
            if pii_res.has_pii and pii_res.warning_message
            else []
        )

        for guard in (check_illicit_request, check_prompt_injection):
            decision = guard(safe_query)
            if not decision.allowed:
                return self._finalize_response(
                    question_id=question_id,
                    mode_demande=mode,
                    top_k=top_k,
                    action="refuser_hors_champ",
                    decided_by="safety_guard",
                    mode_effectif="articles_seulement",
                    reponse=decision.user_message,
                    confidence="Faible",
                    prob_hc=1.0,
                    t0=t0,
                    pii_detected=pii_res.has_pii,
                    pii_types=pii_res.pii_types,
                    illicit_blocked=True,
                    illicit_rule=decision.matched_rule,
                    warnings_list=warnings_list,
                )

        nums, active_scores, stage1_dec = self._score_stage1_and_retrieve(safe_query, top_k)
        search_res = build_search_result(nums, active_scores, top_k=top_k)
        scored_pairs = [
            (self.articles_by_num[item.numero], float(item.score))
            for item in search_res.top_articles
            if item.numero in self.articles_by_num
        ]
        retrieved_articles = tuple(art for art, _ in scored_pairs)
        snippets = tuple(
            ArticleSnippetDTO(
                numero=art.numero,
                titre=art.titre,
                chapitre=art.chapitre,
                section=art.section,
                texte=art.texte,
                score=score,
                pages_pdf=tuple(art.pages_pdf),
            )
            for art, score in scored_pairs
        )
        ext_ref = _has_external_reference(retrieved_articles)
        if ext_ref:
            warnings_list.append(
                "Renvoi réglementaire détecté dans les articles : les montants ou modalités fixés par décret ou convention collective ne figurent pas dans ce corpus."
            )
        confidence = classify_documentary_confidence(
            stage1_dec.prob_hors_champ, stage1_dec.tau_doute, stage1_dec.tau_refus
        )

        if stage1_dec.action == "refuser_hors_champ":
            return self._finalize_response(
                question_id=question_id,
                mode_demande=mode,
                top_k=top_k,
                action="refuser_hors_champ",
                decided_by="stage1_retrieval",
                mode_effectif="articles_seulement",
                reponse=(
                    "Cette question semble hors du champ du Code du travail (loi n° 013-2026/ALP) "
                    "ou sans couverture documentaire suffisante pour répondre de manière fiable."
                ),
                confidence=confidence,
                prob_hc=stage1_dec.prob_hors_champ,
                t0=t0,
                pii_detected=pii_res.has_pii,
                pii_types=pii_res.pii_types,
                snippets=snippets,
                ext_ref=ext_ref,
                warnings_list=warnings_list,
            )

        if mode == "articles_seulement":
            return self._finalize_response(
                question_id=question_id,
                mode_demande=mode,
                top_k=top_k,
                action=stage1_dec.action,
                decided_by="articles_seulement",
                mode_effectif="articles_seulement",
                reponse=_format_articles_summary(snippets, action=stage1_dec.action),
                confidence=confidence,
                prob_hc=stage1_dec.prob_hors_champ,
                t0=t0,
                pii_detected=pii_res.has_pii,
                pii_types=pii_res.pii_types,
                snippets=snippets,
                articles_cites=tuple(s.numero for s in snippets),
                citations_valides=True,
                ext_ref=ext_ref,
                warnings_list=warnings_list,
            )

        if self.cascade_assistant is None:
            reason = self.llm_status_reason or "Service de synthèse IA indisponible."
            warnings_list.append(f"Bascule automatique vers les extraits officiels : {reason}")
            return self._finalize_response(
                question_id=question_id,
                mode_demande=mode,
                top_k=top_k,
                action=stage1_dec.action,
                decided_by="fallback_degraded",
                mode_effectif="articles_seulement",
                bascule_degradee=True,
                raison_degradee=reason,
                reponse=_format_articles_summary(snippets, action=stage1_dec.action, degraded=True),
                confidence=confidence,
                prob_hc=stage1_dec.prob_hors_champ,
                t0=t0,
                pii_detected=pii_res.has_pii,
                pii_types=pii_res.pii_types,
                snippets=snippets,
                articles_cites=tuple(s.numero for s in snippets),
                citations_valides=True,
                ext_ref=ext_ref,
                warnings_list=warnings_list,
            )

        gen_req = GenerationRequestDTO(
            query=QueryInput(id=question_id, text=safe_query),
            articles=retrieved_articles,
            stage1_action=stage1_dec.action,
            stage1_prob_hc=stage1_dec.prob_hors_champ,
        )
        cascade_dec = self.cascade_assistant.decide(gen_req)
        if cascade_dec.decided_by == "fallback_degraded" or cascade_dec.verification is None:
            reason = cascade_dec.error_message or "Erreur du service de synthèse IA."
            warnings_list.append(f"Bascule automatique vers les extraits officiels : {reason}")
            return self._finalize_response(
                question_id=question_id,
                mode_demande=mode,
                top_k=top_k,
                action=cascade_dec.final_action,
                decided_by="fallback_degraded",
                mode_effectif="articles_seulement",
                bascule_degradee=True,
                raison_degradee=reason,
                reponse=_format_articles_summary(
                    snippets, action=cascade_dec.final_action, degraded=True
                ),
                confidence=confidence,
                prob_hc=stage1_dec.prob_hors_champ,
                t0=t0,
                pii_detected=pii_res.has_pii,
                pii_types=pii_res.pii_types,
                snippets=snippets,
                articles_cites=tuple(s.numero for s in snippets),
                citations_valides=True,
                ext_ref=ext_ref,
                warnings_list=warnings_list,
                model_used=cascade_dec.model_used,
            )

        verif = cascade_dec.verification
        out_check = sanitize_model_output(verif.reponse)
        final_action = cascade_dec.final_action
        if "fuite_prompt_systeme" in out_check.reasons:
            final_action = "refuser_hors_champ"
        if out_check.modified:
            warnings_list.append("Sortie filtrée par mesure de sécurité.")

        return self._finalize_response(
            question_id=question_id,
            mode_demande=mode,
            top_k=top_k,
            action=final_action,
            decided_by="stage2_llm",
            mode_effectif="complet",
            reponse=out_check.sanitized_text,
            confidence=confidence,
            prob_hc=stage1_dec.prob_hors_champ,
            t0=t0,
            pii_detected=pii_res.has_pii,
            pii_types=pii_res.pii_types,
            snippets=snippets,
            articles_cites=verif.articles_cites,
            citations_valides=verif.citations_valides,
            ext_ref=bool(ext_ref or verif.renvoi_externe_detecte),
            warnings_list=warnings_list,
            model_used=cascade_dec.model_used,
            prompt_tokens=cascade_dec.prompt_tokens,
            completion_tokens=cascade_dec.completion_tokens,
        )


__all__ = [
    "AssistantService",
    "LEGAL_DISCLAIMER",
    "classify_documentary_confidence",
]
