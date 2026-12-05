"""Passage unique sur test.json, export JSON brut et journalisation CSV."""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.common.constants import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    DEFAULT_TOP_K,
)
from src.common.io import atomic_write_text
from src.common.paths import (
    DEFAULT_JOURNAL_PATH,
    DEFAULT_TEST_RAW_RESULTS_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.evaluation.preflight import PreflightReportDTO
from src.evaluation.stage2_validation import append_stage2_cache, load_stage2_cache
from src.evaluation.test_loader import TestQuestionDTO
from src.retrieval.base import BaseRetriever
from src.retrieval.evaluation import (
    CASE_6_LABELS,
    classify_case_6,
    compute_subset_metrics,
    score_question_top_k,
)
from src.retrieval.journal import build_stamp, get_git_commit, write_journal_csv
from src.retrieval.schemas import ArticleDTO, ExperimentRowDTO
from src.retrieval.selected_pipeline import SelectedRetrievalPipeline

DEFAULT_RAW_TEST_RESULTS_PATH: Path = DEFAULT_TEST_RAW_RESULTS_PATH
DEFAULT_TEST_CSV_RESULTS_PATH: Path = REPORTS_DIR / "resultats_test_par_question.csv"
DEFAULT_TEST_STAGE2_CACHE_PATH: Path = REPORTS_DIR / "test_stage2_cache.jsonl"

CSV_RESULTS_COLUMNS: tuple[str, ...] = (
    "id_question",
    "famille_id",
    "origine",
    "registre",
    "strate",
    "type_question",
    "persona",
    "nb_articles_attendus",
    "hors_champ",
    "doute",
    "systeme",
    "top15_etage1",
    "top5_etage2",
    "succes5",
    "rappel5",
    "cas_6",
    "score_refus",
    "decision_refus",
    "temps_ms",
)


def _csv_system_name(model_name: str) -> str:
    """Normalise le nom d'un système pour l'export CSV par question."""
    low = model_name.lower()
    if model_name == "BM25" or "bm25 brut" in low:
        return "BM25"
    if "tf-idf" in low or "tfidf" in low:
        return "TFIDF"
    if "bm25 enrichi" in low:
        return "BM25_enrichi"
    if "hybride" in low:
        return "Hybride"
    return model_name


def _join_nums(nums: Sequence[int] | None) -> str:
    return "|".join(str(int(n)) for n in (nums or ()))


def _fmt_opt(val: Any) -> str:
    if val is None:
        return ""
    return str(val)


def export_results_to_csv(payload: Mapping[str, Any], output_path: Path) -> Path:
    """Exporte les résultats par question et par système au format CSV plat."""
    rows: list[dict[str, str]] = []
    for model_name, block in payload["models"].items():
        is_selected = bool(block.get("is_selected"))
        for row in block["per_question"]:
            statut_champ = row.get("statut_champ")
            base = {
                "id_question": str(row["id"]),
                "famille_id": "" if row.get("famille_id") is None else str(row["famille_id"]),
                "origine": str(row.get("origine") or ""),
                "registre": str(row.get("registre") or ""),
                "strate": str(row.get("strate") or ""),
                "type_question": str(row.get("type_question") or ""),
                "persona": str(row.get("persona") or ""),
                "nb_articles_attendus": str(int(row.get("n_articles_attendus", 0))),
                "hors_champ": "1" if statut_champ == "hors_champ" else "0",
                "doute": "1" if statut_champ == "doute" else "0",
                "top5_etage2": _join_nums(row.get("top5_numeros")),
                "succes5": _fmt_opt(row.get("succes5")),
                "rappel5": _fmt_opt(row.get("rappel5")),
                "cas_6": _fmt_opt(row.get("case_6")),
            }
            if is_selected:
                top15 = _join_nums(row.get("stage1_top15_numeros"))
                score_refus = _fmt_opt(row.get("stage1_prob_hc"))
                rows.append(
                    {
                        **base,
                        "systeme": "Selected_FiltreAmont",
                        "top15_etage1": top15,
                        "score_refus": score_refus,
                        "decision_refus": _fmt_opt(row.get("stage1_action")),
                        "temps_ms": _fmt_opt(row.get("retrieval_latency_ms")),
                    }
                )
                rows.append(
                    {
                        **base,
                        "systeme": "Selected_CascadeLLM",
                        "top15_etage1": top15,
                        "score_refus": score_refus,
                        "decision_refus": _fmt_opt(row.get("final_action")),
                        "temps_ms": _fmt_opt(row.get("total_latency_ms")),
                    }
                )
            else:
                rows.append(
                    {
                        **base,
                        "systeme": _csv_system_name(model_name),
                        "top15_etage1": "",
                        "score_refus": "",
                        "decision_refus": "",
                        "temps_ms": _fmt_opt(row.get("retrieval_latency_ms")),
                    }
                )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_RESULTS_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(output_path, buf.getvalue())
    return output_path


def _item_metadata_dict(item: TestQuestionDTO) -> dict[str, Any]:
    return {
        "id": item.id,
        "question": item.question,
        "origine": item.origine,
        "statut_champ": item.statut_champ,
        "renvoi_externe": item.renvoi_externe,
        "strate": item.strate,
        "persona": item.persona,
        "registre": item.registre,
        "forme": item.forme,
        "type_question": item.type_question,
        "theme_titre": item.theme_titre,
        "famille_id": item.famille_id,
        "difficulte": item.difficulte,
        "comportement_attendu": item.comportement_attendu,
        "article_principal": item.article_principal,
        "articles_complementaires": list(item.articles_complementaires),
        "n_articles_attendus": (
            (1 + len(item.articles_complementaires))
            if item.article_principal is not None
            else 0
        ),
        "multi_articles": bool(item.articles_complementaires),
    }


def _summarize_in_scope(
    scored_rows: Sequence[tuple[TestQuestionDTO, float, float]],
    *,
    latencies_ms: Sequence[float],
    stage1_actions: Sequence[tuple[str, str]] | None = None,
    final_actions: Sequence[tuple[str, str]] | None = None,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> dict[str, Any]:
    av = [row for row in scored_rows if row[0].origine == "aveugle"]
    eq = [row for row in scored_rows if row[0].origine == "equipe"]
    ren = [row for row in scored_rows if row[0].renvoi_externe == "oui"]

    case_counts = {label: 0 for label in CASE_6_LABELS}
    for _, s5, r5 in scored_rows:
        case_counts[
            classify_case_6(
                s5,
                r5,
                refusal_threshold=refusal_threshold,
                acceptable_threshold=acceptable_threshold,
            )
        ] += 1

    mean_lat = round(sum(latencies_ms) / max(1, len(latencies_ms)), 2)

    def _action_counts(pairs: Sequence[tuple[str, str]] | None) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        if not pairs:
            return counts
        for statut, action in pairs:
            bucket = counts.setdefault(statut, {})
            bucket[action] = bucket.get(action, 0) + 1
        return counts

    return {
        "aveugle": compute_subset_metrics(av),
        "equipe": compute_subset_metrics(eq),
        "global": compute_subset_metrics(scored_rows),
        "renvoi_externe": compute_subset_metrics(ren),
        "case_6_counts": case_counts,
        "mean_latency_ms": mean_lat,
        "stage1_action_counts": _action_counts(stage1_actions),
        "final_action_counts": _action_counts(final_actions),
    }


def _format_pct(value: float) -> str:
    return f"{value:.1f} (test)"


def _non_answer_rate_pct(
    action_counts: Mapping[str, Mapping[str, int]],
    statut: str,
) -> float:
    bucket = action_counts.get(statut, {})
    total = sum(bucket.values())
    if total == 0:
        return 0.0
    non_answer = total - bucket.get("repondre", 0)
    return round(100.0 * non_answer / total, 1)


def run_single_pass_evaluation(
    articles: Sequence[ArticleDTO],
    validation_items: Sequence[Any],
    test_items: Sequence[TestQuestionDTO],
    *,
    selected_pipeline: SelectedRetrievalPipeline,
    reference_retrievers: Sequence[tuple[str, BaseRetriever]] = (),
    preflight_report: PreflightReportDTO | None = None,
    author: str | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    output_path: Path | None = None,
    csv_output_path: Path | None = None,
    journal_path: Path | None = None,
    cache_path: Path | None = None,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    llm_call_delay_s: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Exécute l'évaluation unique sur test_items et exporte les résultats bruts."""
    if not test_items:
        raise ValueError("test_items ne peut pas être vide.")
    if preflight_report is not None and not preflight_report.all_checks_ok:
        raise ValueError("Les vérifications pré-test ont échoué : exécution annulée.")

    run_timestamp_utc = datetime.now(timezone.utc).isoformat()
    commit_sha = get_git_commit(PROJECT_ROOT)
    stamp = build_stamp(PROJECT_ROOT, author)

    articles_by_num = {art.numero: art for art in articles}
    selected_pipeline.fit(articles, validation_items)
    for _, ref_ret in reference_retrievers:
        ref_ret.index(articles)

    models_payload: dict[str, Any] = {}
    journal_rows: list[ExperimentRowDTO] = []

    # 1. Système retenu (avec relevé simultané sans et avec 2e filtre + reprise cache JSONL)
    sel_per_question: list[dict[str, Any]] = []
    sel_scored: list[tuple[TestQuestionDTO, float, float]] = []
    sel_latencies: list[float] = []
    sel_stage1_pairs: list[tuple[str, str]] = []
    sel_final_pairs: list[tuple[str, str]] = []
    cached_by_id = load_stage2_cache(cache_path) if cache_path is not None else {}
    n_from_cache = 0

    for item in test_items:
        cached = cached_by_id.get(item.id)
        if cached is not None:
            n_from_cache += 1
            row_dict = _item_metadata_dict(item)
            for key in (
                "stage1_top15_numeros",
                "stage1_top15_scores",
                "top5_numeros",
                "top5_scores",
                "succes5",
                "rappel5",
                "case_6",
                "stage1_action",
                "stage1_prob_hc",
                "stage1_tau_doute",
                "stage1_tau_refus",
                "retrieval_latency_ms",
                "final_action",
                "decided_by",
                "total_latency_ms",
                "llm_model_used",
                "llm_error_message",
                "llm_articles_cites",
                "llm_citations_valides",
                "llm_renvoi_externe_detecte",
                "llm_prompt_tokens",
                "llm_completion_tokens",
            ):
                if key in cached:
                    row_dict[key] = cached[key]
            top5_nums_row = [int(n) for n in row_dict.get("top5_numeros", [])]
            if item.statut_champ == "dans_le_champ" and item.article_principal is not None:
                succes5, rappel5 = score_question_top_k(item, top5_nums_row)
                case_6 = classify_case_6(
                    succes5,
                    rappel5,
                    refusal_threshold=refusal_threshold,
                    acceptable_threshold=acceptable_threshold,
                )
                row_dict["succes5"] = succes5
                row_dict["rappel5"] = rappel5
                row_dict["case_6"] = case_6
                sel_scored.append((item, succes5, rappel5))
            sel_latencies.append(float(row_dict.get("total_latency_ms", 0.0)))
            sel_stage1_pairs.append((item.statut_champ, str(row_dict["stage1_action"])))
            sel_final_pairs.append((item.statut_champ, str(row_dict["final_action"])))
            sel_per_question.append(row_dict)
            continue

        q_in = item.to_query_input()
        q_res = selected_pipeline.evaluate_query(q_in, articles_by_num)
        if llm_call_delay_s > 0.0 and q_res.decided_by in ("stage2_llm", "fallback_degraded"):
            sleep_fn(float(llm_call_delay_s))
        sel_latencies.append(q_res.total_latency_ms)
        sel_stage1_pairs.append((item.statut_champ, q_res.stage1_action))
        sel_final_pairs.append((item.statut_champ, q_res.final_action))

        succes5 = None
        rappel5 = None
        case_6 = None
        if item.statut_champ == "dans_le_champ" and item.article_principal is not None:
            succes5, rappel5 = score_question_top_k(item, q_res.top5_numeros)
            case_6 = classify_case_6(
                succes5,
                rappel5,
                refusal_threshold=refusal_threshold,
                acceptable_threshold=acceptable_threshold,
            )
            sel_scored.append((item, succes5, rappel5))

        row_dict = _item_metadata_dict(item)
        row_dict.update(
            {
                "stage1_top15_numeros": list(q_res.stage1_top15_numeros),
                "stage1_top15_scores": list(q_res.stage1_top15_scores),
                "top5_numeros": list(q_res.top5_numeros),
                "top5_scores": list(q_res.top5_scores),
                "succes5": succes5,
                "rappel5": rappel5,
                "case_6": case_6,
                "stage1_action": q_res.stage1_action,
                "stage1_prob_hc": q_res.stage1_prob_hc,
                "stage1_tau_doute": q_res.stage1_tau_doute,
                "stage1_tau_refus": q_res.stage1_tau_refus,
                "retrieval_latency_ms": q_res.retrieval_latency_ms,
                "final_action": q_res.final_action,
                "decided_by": q_res.decided_by,
                "total_latency_ms": q_res.total_latency_ms,
                "llm_model_used": q_res.llm_model_used,
                "llm_error_message": q_res.llm_error_message,
                "llm_articles_cites": list(q_res.llm_articles_cites),
                "llm_citations_valides": q_res.llm_citations_valides,
                "llm_renvoi_externe_detecte": q_res.llm_renvoi_externe_detecte,
                "llm_prompt_tokens": q_res.llm_prompt_tokens,
                "llm_completion_tokens": q_res.llm_completion_tokens,
            }
        )
        if cache_path is not None and q_res.decided_by != "fallback_degraded":
            append_stage2_cache(cache_path, row_dict)
        sel_per_question.append(row_dict)

    sel_summary = _summarize_in_scope(
        sel_scored,
        latencies_ms=sel_latencies,
        stage1_actions=sel_stage1_pairs,
        final_actions=sel_final_pairs,
        refusal_threshold=refusal_threshold,
        acceptable_threshold=acceptable_threshold,
    )
    sel_name = selected_pipeline.config.model_label
    cascade_enabled = selected_pipeline.cascade_assistant is not None
    n_fallback_degraded = sum(
        1 for row in sel_per_question if row["decided_by"] == "fallback_degraded"
    )
    llm_models_used = sorted(
        {
            str(row["llm_model_used"])
            for row in sel_per_question
            if row.get("llm_model_used")
        }
    )
    llm_models_label = ", ".join(llm_models_used) if llm_models_used else "non renseigné"

    models_payload[sel_name] = {
        "is_selected": True,
        "refusal_option": selected_pipeline.config.refusal_option,
        "cascade_enabled": cascade_enabled,
        "n_fallback_degraded": n_fallback_degraded,
        "n_from_cache": n_from_cache,
        "llm_models_used": llm_models_used,
        "summary_raw": sel_summary,
        "per_question": sel_per_question,
    }

    in_scope_total = max(1, len(sel_scored))
    couv_insuff = round(
        100.0 * sel_summary["case_6_counts"]["S1_Refus_CouvInsuff"] / in_scope_total,
        1,
    )
    hc_s1 = _non_answer_rate_pct(sel_summary["stage1_action_counts"], "hors_champ")
    fr_s1 = _non_answer_rate_pct(sel_summary["stage1_action_counts"], "dans_le_champ")
    hc_s2 = _non_answer_rate_pct(sel_summary["final_action_counts"], "hors_champ")
    fr_s2 = _non_answer_rate_pct(sel_summary["final_action_counts"], "dans_le_champ")

    journal_rows.append(
        ExperimentRowDTO(
            date_auteur=stamp,
            commit=commit_sha,
            modele=f"{sel_name} + LLM ({llm_models_label}) [TEST]",
            variables="Hybride BM25+E5 + Cross-Encoder + Filtre amont multi-signaux + Cascade LLM",
            reglages_protocole=(
                f"Passage unique test.json (n={len(test_items)}); "
                f"refus={selected_pipeline.config.refusal_option}; LLM={llm_models_label}"
            ),
            succes5_aveugle_moy_std=_format_pct(sel_summary["aveugle"]["succes5"]),
            rappel5_aveugle_moy_std=_format_pct(sel_summary["aveugle"]["rappel5"]),
            succes5_equipe_moy_std=_format_pct(sel_summary["equipe"]["succes5"]),
            rappel5_equipe_moy_std=_format_pct(sel_summary["equipe"]["rappel5"]),
            succes5_global_moy_std=_format_pct(sel_summary["global"]["succes5"]),
            rappel5_global_moy_std=_format_pct(sel_summary["global"]["rappel5"]),
            couverture_insuffisante_pct=f"{couv_insuff:.1f}",
            refus_hors_champ_oof_pct=f"filtre_amont={hc_s1:.1f} / cascade={hc_s2:.1f}",
            faux_refus_oof_pct=f"filtre_amont={fr_s1:.1f} / cascade={fr_s2:.1f}",
            graine=str(random_state),
            commentaire=(
                f"Evaluation unique test.json (LLM={llm_models_label}, "
                "filtre amont seul et cascade complete)"
            ),
        )
    )

    # 2. Références sur les mêmes questions de test.json
    top_k = selected_pipeline.config.top_k
    for ref_name, ref_ret in reference_retrievers:
        ref_rows: list[dict[str, Any]] = []
        ref_scored: list[tuple[TestQuestionDTO, float, float]] = []
        ref_lats: list[float] = []

        for item in test_items:
            t0 = time.perf_counter()
            search_res = ref_ret.search(item.to_query_input().text, top_k=top_k)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ref_lats.append(lat_ms)

            top_nums = tuple(art.numero for art in search_res.top_articles)
            top_scores = tuple(round(float(art.score), 6) for art in search_res.top_articles)

            succes5 = None
            rappel5 = None
            case_6 = None
            if item.statut_champ == "dans_le_champ" and item.article_principal is not None:
                succes5, rappel5 = score_question_top_k(item, top_nums)
                case_6 = classify_case_6(
                    succes5,
                    rappel5,
                    refusal_threshold=refusal_threshold,
                    acceptable_threshold=acceptable_threshold,
                )
                ref_scored.append((item, succes5, rappel5))

            row_dict = _item_metadata_dict(item)
            row_dict.update(
                {
                    "top5_numeros": list(top_nums),
                    "top5_scores": list(top_scores),
                    "succes5": succes5,
                    "rappel5": rappel5,
                    "case_6": case_6,
                    "retrieval_latency_ms": lat_ms,
                }
            )
            ref_rows.append(row_dict)

        ref_summary = _summarize_in_scope(
            ref_scored,
            latencies_ms=ref_lats,
            refusal_threshold=refusal_threshold,
            acceptable_threshold=acceptable_threshold,
        )
        models_payload[ref_name] = {
            "is_selected": False,
            "summary_raw": ref_summary,
            "per_question": ref_rows,
        }

    journal_written = False
    journal_skip_reason: str | None = None
    if journal_path is not None:
        if cascade_enabled and n_fallback_degraded > 0:
            journal_skip_reason = (
                f"Écriture journal_experiences.csv bloquée : {n_fallback_degraded} "
                "question(s) en mode dégradé (fallback_degraded)."
            )
        else:
            write_journal_csv(journal_path, journal_rows, append=True)
            journal_written = True

    payload: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": run_timestamp_utc,
            "commit": commit_sha,
            "author": author,
            "random_state": random_state,
            "n_test_questions": len(test_items),
            "selected_model_label": sel_name,
            "refusal_option": selected_pipeline.config.refusal_option,
            "cascade_enabled": cascade_enabled,
            "n_fallback_degraded": n_fallback_degraded,
            "n_from_cache": n_from_cache,
            "cache_path": str(cache_path) if cache_path is not None else None,
            "csv_output_path": str(csv_output_path) if csv_output_path is not None else None,
            "llm_models_used": llm_models_used,
            "journal_written": journal_written,
            "journal_skip_reason": journal_skip_reason,
            "preflight": preflight_report.model_dump() if preflight_report else None,
        },
        "models": models_payload,
    }

    if output_path is not None:
        atomic_write_text(
            output_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    if csv_output_path is not None:
        export_results_to_csv(payload, csv_output_path)

    return payload


__all__ = [
    "CSV_RESULTS_COLUMNS",
    "DEFAULT_JOURNAL_PATH",
    "DEFAULT_RAW_TEST_RESULTS_PATH",
    "DEFAULT_TEST_CSV_RESULTS_PATH",
    "DEFAULT_TEST_STAGE2_CACHE_PATH",
    "DEFAULT_TOP_K",
    "export_results_to_csv",
    "run_single_pass_evaluation",
]
