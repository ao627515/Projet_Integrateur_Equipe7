"""Coordination modulaire des expériences et des réglages sur validation.json."""

from __future__ import annotations

from typing import Any, Sequence

from src.common.paths import PROJECT_ROOT
from src.retrieval.catalog import (
    ExperimentSpec,
    TuningSpec,
    build_default_experiments,
    build_default_tuning_specs,
    build_semantic_retriever,
)
from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.evaluation import evaluate_retriever_cv, get_validation_folds
from src.retrieval.journal import (
    ExperienceJournal,
    build_experiment_row,
    build_stamp,
    get_git_commit,
)
from src.retrieval.refusal import evaluate_refusal_oof
from src.retrieval.schemas import (
    CVSummaryDTO,
    ExperimentRowDTO,
    RefusalReportDTO,
    load_articles_dto,
    load_validation_questions_dto,
)
from src.retrieval.tuning import TuningResult, tune_candidates_oof


class RetrievalExperimentPipeline:
    """Enchaînement injectable : évaluation CV, réglage hors-pli et journalisation CSV."""

    def __init__(
        self,
        config: RetrievalExperimentConfig | None = None,
        experiments: Sequence[ExperimentSpec] | None = None,
        tuning_specs: Sequence[TuningSpec] | None = None,
        journal: ExperienceJournal | None = None,
    ) -> None:
        self.config = config or RetrievalExperimentConfig()
        shared_semantic = (
            build_semantic_retriever(self.config)
            if (experiments is None or tuning_specs is None) and self.config.enable_semantic
            else None
        )
        self.experiments = (
            list(experiments)
            if experiments is not None
            else build_default_experiments(self.config, semantic_retriever=shared_semantic)
        )
        self.tuning_specs = (
            list(tuning_specs)
            if tuning_specs is not None
            else build_default_tuning_specs(self.config, semantic_retriever=shared_semantic)
        )
        self.journal = journal or ExperienceJournal(
            self.config.journal_path,
            append=self.config.append_journal,
        )

    def run(self) -> dict[str, Any]:
        """Charge les DTO aux frontières, exécute les expériences et journalise en mode ajout."""
        articles = load_articles_dto(self.config.corpus_path)
        val_items = load_validation_questions_dto(self.config.validation_path)
        folds = get_validation_folds(
            val_items,
            n_splits=self.config.n_splits,
            random_state=self.config.random_state,
        )

        commit_sha = get_git_commit(PROJECT_ROOT)
        stamp = build_stamp(PROJECT_ROOT, self.config.author)

        rows: list[ExperimentRowDTO] = []
        summaries: dict[str, CVSummaryDTO] = {}
        refusal_reports: dict[str, RefusalReportDTO] = {}

        for spec in self.experiments:
            summary = evaluate_retriever_cv(
                spec.retriever,
                articles,
                val_items,
                folds,
                top_k=self.config.top_k,
                refusal_threshold=self.config.rappel_refusal_threshold,
                acceptable_threshold=self.config.rappel_acceptable_threshold,
            )
            refusal = evaluate_refusal_oof(
                spec.retriever,
                val_items,
                folds,
                max_false_refusal_rate=self.config.max_false_refusal_rate,
                top_k=self.config.top_k,
            )
            summaries[spec.name] = summary
            refusal_reports[spec.name] = refusal
            rows.append(
                build_experiment_row(
                    stamp=stamp,
                    commit_sha=commit_sha,
                    modele=spec.name,
                    variables=spec.variables_desc,
                    reglages_protocole=spec.protocol_desc,
                    summary=summary,
                    refusal=refusal,
                    seed=self.config.random_state,
                    commentaire=spec.comment,
                )
            )

        tuning_results: dict[str, TuningResult] = {}
        tuning_refusals: dict[str, RefusalReportDTO] = {}
        for tspec in self.tuning_specs:
            t_res = tune_candidates_oof(
                tspec.candidates,
                articles,
                val_items,
                folds,
                top_k=self.config.top_k,
                refusal_threshold=self.config.rappel_refusal_threshold,
                acceptable_threshold=self.config.rappel_acceptable_threshold,
            )
            t_ref = evaluate_refusal_oof(
                t_res.best_overall_retriever,
                val_items,
                folds,
                max_false_refusal_rate=self.config.max_false_refusal_rate,
                top_k=self.config.top_k,
            )
            tuning_results[tspec.name] = t_res
            tuning_refusals[tspec.name] = t_ref
            rows.append(
                build_experiment_row(
                    stamp=stamp,
                    commit_sha=commit_sha,
                    modele=tspec.name,
                    variables=tspec.variables_desc,
                    reglages_protocole=f"{tspec.grid_desc}; dominant={t_res.best_overall_label}",
                    summary=t_res.oof_summary,
                    refusal=t_ref,
                    seed=self.config.random_state,
                    commentaire=f"Meilleur reglage global: {t_res.best_overall_label}",
                )
            )

        total_journal_rows = self.journal.record(rows)

        return {
            "rows": rows,
            "total_journal_rows": total_journal_rows,
            "summaries": summaries,
            "refusal_reports": refusal_reports,
            "tuning_results": tuning_results,
            "tuning_refusals": tuning_refusals,
        }


__all__ = ["RetrievalExperimentPipeline"]
