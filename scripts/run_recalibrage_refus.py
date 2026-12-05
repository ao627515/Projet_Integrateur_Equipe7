"""Script CLI de recalibrage hors-pli du filtre de refus amont.

Exécute le recalibrage sur ``validation.json`` (5 plis groupés par famille, garde-fou anti-test),
met en cache les 6 features extraites dans ``scratch/stage1_validation_features_cache.json``,
génère la figure ``reports/figures/fig_recalibrage_refus_validation.png`` et affiche
le tableau Markdown (``format_recalibration_records``).

Usage :
    python scripts/run_recalibrage_refus.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.common.constants import DEFAULT_BOOTSTRAP_ITERATIONS
from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_STAGE1_FEATURES_CACHE_PATH,
    DEFAULT_VALIDATION_PATH,
    FIGURES_DIR,
)
from src.evaluation.recalibrage_refus import (
    DEFAULT_STAGE1_TARGET_MAX_FAUX_REFUS_PCT,
    format_recalibration_records,
    run_recalibrage_from_retrievers,
)
from src.retrieval.schemas import load_articles_dto
from src.retrieval.selected_pipeline import build_selected_retrieval_pipeline


def _format_markdown_table(records: list[dict[str, object]]) -> str:
    header = (
        "| Configuration | Retenue | Faux refus OOF [IC 95 %] | Refus HC OOF [IC 95 %] | "
        "Δ Faux refus vs réf. [IC 95 %] | Δ Refus HC vs réf. [IC 95 %] | "
        "Prudence doute | AUC-ROC | Brier OOF | τ_doute / τ_refus | Params | Durée (ms) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in records:
        mark = "**Oui**" if r["retenue"] else "Non"
        lines.append(
            f"| {r['configuration']} | {mark} | "
            f"{r['faux_refus_oof_pct']}% {r['faux_refus_ic95']} | "
            f"{r['refus_hc_oof_pct']}% {r['refus_hc_ic95']} | "
            f"{r['delta_faux_refus_pts']:+.1f} pts {r['delta_faux_refus_ic95']} | "
            f"{r['delta_refus_hc_pts']:+.1f} pts {r['delta_refus_hc_ic95']} | "
            f"{r['prudence_doute_pct']}% | {r['auc_roc']} | {r['brier_oof']} | "
            f"{r['tau_doute_med']} / {r['tau_refus_med']} | {r['n_params']} | {r['duree_ms']} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recalibrage hors-pli du filtre de refus amont.")
    parser.add_argument(
        "--validation-path",
        type=Path,
        default=DEFAULT_VALIDATION_PATH,
        help="Chemin vers validation.json (test.json strictement interdit).",
    )
    parser.add_argument(
        "--features-cache",
        type=Path,
        default=DEFAULT_STAGE1_FEATURES_CACHE_PATH,
        help="Chemin du cache disque JSON des 6 features.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=FIGURES_DIR / "fig_recalibrage_refus_validation.png",
        help="Chemin de sortie de la figure PNG.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Chemin optionnel pour sauvegarder les résultats bruts en JSON.",
    )
    parser.add_argument(
        "--target-faux-refus",
        type=float,
        default=DEFAULT_STAGE1_TARGET_MAX_FAUX_REFUS_PCT,
        help="Cible max de faux refus amont en %% (défaut : 5.0 %%).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITERATIONS,
        help="Nombre de tirages bootstrap par famille (défaut : 10 000).",
    )
    args = parser.parse_args()

    try:
        articles = load_articles_dto(DEFAULT_CORPUS_PATH)
        pipeline = build_selected_retrieval_pipeline()
        pipeline.index(articles)

        report = run_recalibrage_from_retrievers(
            dense_retriever=pipeline.dense_retriever,
            bm25_retriever=pipeline.bm25_retriever,
            rerank_retriever=pipeline.rerank_retriever,
            validation_path=args.validation_path,
            features_cache_path=args.features_cache,
            target_max_faux_refus_pct=args.target_faux_refus,
            bootstrap_iterations=args.bootstrap,
            figure_path=args.figure_path,
            save_figure=True,
        )
    except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as exc:
        print(f"Erreur de recalibrage : {exc}", file=sys.stderr)
        return 2

    records = format_recalibration_records(report)
    print("\n=== CONFIGURATION RETENUE ===")
    print(f"Référence    : {report.reference_label}")
    print(f"Retenue      : {report.selected_label}")
    print(f"Cible amont  : <= {report.target_max_faux_refus_pct:.1f} % faux refus")
    print(f"Figure       : {report.figure_path}")
    print(f"Faux refus évités ({len(report.faux_refus_evites_ids)})        : {list(report.faux_refus_evites_ids)}")
    print(f"Faux refus ajoutés ({len(report.faux_refus_ajoutes_ids)})       : {list(report.faux_refus_ajoutes_ids)}")
    print(f"Hors champ transférés LLM ({len(report.hors_champ_transferes_llm_ids)}): {list(report.hors_champ_transferes_llm_ids)}")
    print("\n=== TABLEAU MARKDOWN (format_recalibration_records) ===\n")
    print(_format_markdown_table(records))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "reference_label": report.reference_label,
                    "selected_label": report.selected_label,
                    "target_max_faux_refus_pct": report.target_max_faux_refus_pct,
                    "faux_refus_evites_ids": list(report.faux_refus_evites_ids),
                    "faux_refus_ajoutes_ids": list(report.faux_refus_ajoutes_ids),
                    "hors_champ_transferes_llm_ids": list(report.hors_champ_transferes_llm_ids),
                    "figure_path": str(report.figure_path),
                    "records": records,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


    return 0


if __name__ == "__main__":
    raise SystemExit(main())
