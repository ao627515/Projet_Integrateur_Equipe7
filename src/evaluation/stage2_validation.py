"""Validation du 2e filtre LLM sur validation.json avec reprise JSONL et garde-fou CSV."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.common.constants import DEFAULT_RANDOM_STATE
from src.common.paths import DEFAULT_JOURNAL_PATH, PROJECT_ROOT, REPORTS_DIR
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.retrieval.evaluation import (
    evaluate_retriever_cv,
    get_validation_folds,
    read_field,
)
from src.retrieval.journal import build_stamp, get_git_commit, write_journal_csv
from src.retrieval.schemas import ArticleDTO, ExperimentRowDTO
from src.retrieval.selected_pipeline import SelectedQueryResult, SelectedRetrievalPipeline

DEFAULT_STAGE2_VAL_CACHE_PATH: Path = REPORTS_DIR / "stage2_validation_cache.jsonl"


@dataclass(frozen=True, slots=True)
class Stage2ValidationReport:
    """Bilan comparatif filtre amont seul vs cascade complète sur validation.json."""

    n_total: int
    n_stage1_refused: int
    n_stage2_ok: int
    n_fallback_degraded: int
    n_from_cache: int
    llm_models: tuple[str, ...]
    prompt_version: str
    stage1_refus_hc_pct: float
    stage1_faux_refus_pct: float
    stage1_prudence_doute_pct: float
    cascade_refus_hc_pct: float
    cascade_faux_refus_pct: float
    cascade_prudence_doute_pct: float
    mean_total_latency_ms: float
    journal_written: bool
    journal_skip_reason: str | None
    cache_path: str


def load_stage2_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Charge un cache JSONL en ignorant les entrées fallback_degraded."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        qid = entry.get("question_id") or entry.get("id")
        if qid and entry.get("decided_by") != "fallback_degraded":
            cached[str(qid)] = entry
    return cached


def append_stage2_cache(cache_path: Path, entry: Mapping[str, Any]) -> None:
    """Ajoute une décision validée au cache JSONL."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(entry), ensure_ascii=False) + "\n")


def _rate_pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 1) if total > 0 else 0.0


def _compute_action_rates(
    records: Sequence[tuple[str, str]],
) -> tuple[float, float, float]:
    hc_total = sum(1 for st, _ in records if st == "hors_champ")
    hc_ref = sum(1 for st, act in records if st == "hors_champ" and act == "refuser_hors_champ")
    in_total = sum(1 for st, _ in records if st == "dans_le_champ")
    in_ref = sum(
        1 for st, act in records if st == "dans_le_champ" and act == "refuser_hors_champ"
    )
    dt_total = sum(1 for st, _ in records if st == "doute")
    dt_prud = sum(1 for st, act in records if st == "doute" and act != "repondre")
    return (
        _rate_pct(hc_ref, hc_total),
        _rate_pct(in_ref, in_total),
        _rate_pct(dt_prud, dt_total),
    )


def _format_cv_cell(mean_val: float, std_val: float) -> str:
    return f"{mean_val:.1f} (± {std_val:.1f})"


def run_stage2_validation(
    articles: Sequence[ArticleDTO],
    validation_items: Sequence[Any],
    *,
    selected_pipeline: SelectedRetrievalPipeline,
    llm_models: Sequence[str] = (),
    cache_path: Path = DEFAULT_STAGE2_VAL_CACHE_PATH,
    journal_path: Path | None = DEFAULT_JOURNAL_PATH,
    write_journal: bool = True,
    author: str | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    llm_call_delay_s: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Stage2ValidationReport:
    """Évalue la cascade sur validation.json avec cache JSONL et blocage CSV si dégradé."""
    if not validation_items:
        raise ValueError("validation_items ne peut pas être vide.")

    selected_pipeline.fit(articles, validation_items)
    articles_by_num = {art.numero: art for art in articles}
    cached_by_id = load_stage2_cache(cache_path)

    n_stage1_refused = 0
    n_stage2_ok = 0
    n_fallback_degraded = 0
    n_from_cache = 0
    latencies_ms: list[float] = []
    stage1_pairs: list[tuple[str, str]] = []
    final_pairs: list[tuple[str, str]] = []
    observed_models: list[str] = []

    for item in validation_items:
        qid = str(read_field(item, "id"))
        statut = str(read_field(item, "statut_champ"))
        cached = cached_by_id.get(qid)
        if cached is not None:
            n_from_cache += 1
            s1_action = str(cached["stage1_action"])
            final_action = str(cached["final_action"])
            decided_by = str(cached["decided_by"])
            total_lat = float(cached.get("total_latency_ms", 0.0))
            llm_model = cached.get("llm_model_used")
        else:
            q_in = (
                item.to_query_input()
                if hasattr(item, "to_query_input")
                else None
            )
            if q_in is None:
                from src.retrieval.base import QueryInput

                q_in = QueryInput(id=qid, text=str(read_field(item, "question")).strip())
            res: SelectedQueryResult = selected_pipeline.evaluate_query(q_in, articles_by_num)
            s1_action = res.stage1_action
            final_action = res.final_action
            decided_by = res.decided_by
            total_lat = res.total_latency_ms
            llm_model = res.llm_model_used
            if decided_by != "fallback_degraded":
                append_stage2_cache(cache_path, asdict(res))
            if llm_call_delay_s > 0.0 and decided_by in ("stage2_llm", "fallback_degraded"):
                sleep_fn(float(llm_call_delay_s))

        if decided_by == "stage1_retrieval":
            n_stage1_refused += 1
        elif decided_by == "stage2_llm":
            n_stage2_ok += 1
        elif decided_by == "fallback_degraded":
            n_fallback_degraded += 1

        if llm_model and str(llm_model) not in observed_models:
            observed_models.append(str(llm_model))

        latencies_ms.append(total_lat)
        stage1_pairs.append((statut, s1_action))
        final_pairs.append((statut, final_action))

    s1_hc, s1_fr, s1_dt = _compute_action_rates(stage1_pairs)
    s2_hc, s2_fr, s2_dt = _compute_action_rates(final_pairs)
    mean_lat = round(sum(latencies_ms) / max(1, len(latencies_ms)), 2)

    configured_models = tuple(m.strip() for m in llm_models if m and m.strip())
    effective_models = configured_models or tuple(observed_models)

    journal_written = False
    journal_skip_reason: str | None = None
    if write_journal and journal_path is not None:
        if n_fallback_degraded > 0:
            journal_skip_reason = (
                f"Écriture journal_experiences.csv bloquée : {n_fallback_degraded} "
                "question(s) en mode dégradé (fallback_degraded)."
            )
        else:
            folds = get_validation_folds(
                validation_items, n_splits=5, random_state=random_state
            )
            cv_summary = evaluate_retriever_cv(
                selected_pipeline.rerank_retriever,
                articles,
                validation_items,
                folds,
                already_indexed=True,
            )
            models_label = ", ".join(effective_models) if effective_models else "LLM non renseigné"
            row = ExperimentRowDTO(
                date_auteur=build_stamp(PROJECT_ROOT, author),
                commit=get_git_commit(PROJECT_ROOT),
                modele=(
                    f"{selected_pipeline.config.model_label} + Cascade LLM ({models_label})"
                ),
                variables="Hybride BM25+E5 + Cross-Encoder + Filtre amont multi-signaux + Cascade LLM",
                reglages_protocole=(
                    f"Stage1RefusalFilter + LLM={models_label} (prompt v{SYSTEM_PROMPT_VERSION}); "
                    "StratifiedGroupKFold(k=5)"
                ),
                succes5_aveugle_moy_std=_format_cv_cell(
                    cv_summary.succes5_aveugle_mean, cv_summary.succes5_aveugle_std
                ),
                rappel5_aveugle_moy_std=_format_cv_cell(
                    cv_summary.rappel5_aveugle_mean, cv_summary.rappel5_aveugle_std
                ),
                succes5_equipe_moy_std=_format_cv_cell(
                    cv_summary.succes5_equipe_mean, cv_summary.succes5_equipe_std
                ),
                rappel5_equipe_moy_std=_format_cv_cell(
                    cv_summary.rappel5_equipe_mean, cv_summary.rappel5_equipe_std
                ),
                succes5_global_moy_std=_format_cv_cell(
                    cv_summary.succes5_global_mean, cv_summary.succes5_global_std
                ),
                rappel5_global_moy_std=_format_cv_cell(
                    cv_summary.rappel5_global_mean, cv_summary.rappel5_global_std
                ),
                couverture_insuffisante_pct=f"{cv_summary.couverture_insuffisante_pct:.1f}",
                refus_hors_champ_oof_pct=f"{s2_hc:.1f}",
                faux_refus_oof_pct=f"{s2_fr:.1f}",
                graine=str(random_state),
                commentaire=(
                    f"Validation 2e filtre LLM (prompt v{SYSTEM_PROMPT_VERSION}, "
                    f"filtre_amont={s1_hc:.1f}%, cascade={s2_hc:.1f}%, "
                    f"prudence_doute={s2_dt:.1f}%)"
                ),
            )
            write_journal_csv(journal_path, [row], append=True)
            journal_written = True

    return Stage2ValidationReport(
        n_total=len(validation_items),
        n_stage1_refused=n_stage1_refused,
        n_stage2_ok=n_stage2_ok,
        n_fallback_degraded=n_fallback_degraded,
        n_from_cache=n_from_cache,
        llm_models=effective_models,
        prompt_version=SYSTEM_PROMPT_VERSION,
        stage1_refus_hc_pct=s1_hc,
        stage1_faux_refus_pct=s1_fr,
        stage1_prudence_doute_pct=s1_dt,
        cascade_refus_hc_pct=s2_hc,
        cascade_faux_refus_pct=s2_fr,
        cascade_prudence_doute_pct=s2_dt,
        mean_total_latency_ms=mean_lat,
        journal_written=journal_written,
        journal_skip_reason=journal_skip_reason,
        cache_path=str(cache_path),
    )


__all__ = [
    "DEFAULT_STAGE2_VAL_CACHE_PATH",
    "Stage2ValidationReport",
    "append_stage2_cache",
    "load_stage2_cache",
    "run_stage2_validation",
]
