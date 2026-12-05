#!/usr/bin/env python3
"""Point d'entrée CLI : comparaison des moteurs de recherche, réglage hors-pli et journal CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.retrieval.config import RetrievalExperimentConfig
from src.retrieval.pipeline import RetrievalExperimentPipeline


def build_parser() -> argparse.ArgumentParser:
    defaults = RetrievalExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Exécute la comparaison des moteurs de recherche sur validation.json et journalise les essais."
    )
    parser.add_argument("--corpus", type=Path, default=defaults.corpus_path)
    parser.add_argument("--validation", type=Path, default=defaults.validation_path)
    parser.add_argument("--journal", type=Path, default=defaults.journal_path)
    parser.add_argument("--figures-dir", type=Path, default=defaults.figures_dir)
    parser.add_argument("--author", type=str, default=defaults.author)
    parser.add_argument("--seed", type=int, default=defaults.random_state)
    parser.add_argument("--splits", type=int, default=defaults.n_splits)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--bm25-k1", type=float, default=defaults.bm25_k1)
    parser.add_argument("--bm25-b", type=float, default=defaults.bm25_b)
    parser.add_argument("--rrf-k", type=int, default=defaults.rrf_k)
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Désactive les modèles sémantiques par embeddings.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=defaults.embedding_model,
        help="Modèle FastEmbed utilisé pour les embeddings denses.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "gpu", "cuda", "rocm", "dml", "coreml", "cpu"),
        default=defaults.embedding_device,
        help="Périphérique d'inférence ONNX : auto/gpu (CUDA, ROCm, DirectML, CoreML) ou cpu.",
    )
    parser.add_argument(
        "--overwrite-journal",
        action="store_true",
        help="Réinitialise le journal CSV au lieu d'y ajouter les nouvelles lignes.",
    )
    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Génère les figures statistiques dans --figures-dir.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = RetrievalExperimentConfig(
        corpus_path=args.corpus,
        validation_path=args.validation,
        journal_path=args.journal,
        figures_dir=args.figures_dir,
        author=args.author,
        append_journal=not args.overwrite_journal,
        random_state=args.seed,
        n_splits=args.splits,
        top_k=args.top_k,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        rrf_k=args.rrf_k,
        enable_semantic=not args.no_semantic,
        embedding_model=args.embedding_model,
        embedding_device=args.device,
    )
    try:
        result = RetrievalExperimentPipeline(config).run()
    except (FileNotFoundError, PermissionError, ValueError, RuntimeError) as exc:
        print(f"Erreur d'exécution : {exc}", file=sys.stderr)
        return 2
    rows = result["rows"]
    print(
        f"Journal mis à jour : {config.journal_path} "
        f"(+{len(rows)} lignes, total={result['total_journal_rows']})"
    )
    print("-" * 112)
    print(
        f"{'Modèle':45} | {'Succès@5 av.':14} | {'Rappel@5 av.':14} | "
        f"{'Rappel@5 eq.':14} | {'Refus HC OOF':12}"
    )
    print("-" * 112)
    for row in rows:
        print(
            f"{row.modele[:45]:45} | {row.succes5_aveugle_moy_std:14} | "
            f"{row.rappel5_aveugle_moy_std:14} | {row.rappel5_equipe_moy_std:14} | "
            f"{row.refus_hors_champ_oof_pct:>10} %"
        )

    if args.generate_plots:
        from src.retrieval.plotting import generate_validation_figures

        all_summaries = dict(result["summaries"])
        all_refusals = dict(result["refusal_reports"])
        for tname, tres in result["tuning_results"].items():
            all_summaries[tname] = tres.oof_summary
            all_refusals[tname] = result["tuning_refusals"][tname]
        best_name = max(all_summaries, key=lambda k: all_summaries[k].rappel5_aveugle_mean)
        paths = generate_validation_figures(
            all_summaries,
            all_refusals,
            best_model_name=best_name,
            figures_dir=config.figures_dir,
            tuning_results=result["tuning_results"],
        )
        print("Figures générées :", ", ".join(p.name for p in paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
