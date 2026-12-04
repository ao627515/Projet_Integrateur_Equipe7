"""Point d'entrée CLI pour la comparaison des modèles de plongements pré-entraînés."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.constants import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_EMBEDDING_DEVICE,
)
from src.common.paths import (
    DEFAULT_EMBEDDING_BENCHMARK_CSV_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_MD_PATH,
    EMBEDDING_CACHE_DIR,
    REPORTS_DIR,
)
from src.retrieval.benchmark_catalog import MODEL_CARDS
from src.retrieval.comparaison_embeddings import (
    EmbeddingBenchmarkConfig,
    run_embedding_benchmark,
)
from src.retrieval.embeddings import resolve_onnx_providers


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les arguments CLI de la comparaison des modèles de plongements."""
    parser = argparse.ArgumentParser(
        description="Compare les modèles de plongements pré-entraînés contre BM25 sur validation.json.",
    )
    parser.add_argument(
        "--list-systems",
        action="store_true",
        help="Affiche les identifiants de systèmes disponibles et quitte sans lancer le calcul.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=None,
        help="Sous-ensemble d'identifiants système à évaluer (voir --list-systems).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_EMBEDDING_DEVICE,
        help=f"Périphérique ONNX ('auto', 'cuda', 'cpu'). Défaut : {DEFAULT_EMBEDDING_DEVICE}.",
    )
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Exclut la chaîne avec Cross-Encoder jina-reranker-v2.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITERATIONS,
        help=f"Nombre de tirages bootstrap par famille. Défaut : {DEFAULT_BOOTSTRAP_ITERATIONS}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_DIR,
        help=f"Dossier de sortie des fichiers CSV/JSON/MD. Défaut : {REPORTS_DIR.name}/.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=EMBEDDING_CACHE_DIR,
        help=f"Dossier du cache FastEmbed/ONNX. Défaut : {EMBEDDING_CACHE_DIR}.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Réduit l'affichage de progression pendant l'exécution.",
    )
    return parser.parse_args(argv)


def _print_available_systems() -> None:
    print("Systèmes disponibles :")
    header = f"{'ID':18} | {'Taille':7} | {'Commercial':10} | Libellé"
    print(header)
    print("-" * len(header))
    for sid, card in MODEL_CARDS.items():
        size_txt = f"{card.taille_go_reference:.2f} Go" if card.taille_go_reference >= 0.01 else "< 1 Mo"
        comm = "Oui" if card.usage_commercial else "Non"
        print(f"{sid:18} | {size_txt:7} | {comm:10} | {card.label}")


def _validate_cli_args(args: argparse.Namespace) -> list[str]:
    errors: list[str] = []
    if args.bootstrap_iterations < 1:
        errors.append("--bootstrap-iterations doit être un entier >= 1.")
    try:
        resolve_onnx_providers(args.device)
    except ValueError as exc:
        errors.append(str(exc))
    if args.systems:
        unknown = [sid for sid in args.systems if sid not in MODEL_CARDS]
        if unknown:
            errors.append(
                f"Identifiant(s) --systems inconnu(s) : {', '.join(unknown)}. "
                "Utilisez --list-systems pour afficher la liste valide."
            )
    return errors


def _make_progress_printer(quiet: bool):
    def _on_progress(step: int, total: int, sid: str, phase: str, elapsed_s: float | None) -> None:
        if quiet:
            return
        if phase == "start":
            print(f"[{step}/{total}] Évaluation de '{sid}' en cours...", flush=True)
        elif phase == "done" and elapsed_s is not None:
            print(f"[{step}/{total}] '{sid}' terminé en {elapsed_s:.2f} s.", flush=True)

    return _on_progress


def main(argv: list[str] | None = None) -> int:
    """Exécute la comparaison des modèles de plongements avec gestion claire des erreurs."""
    args = parse_args(argv)
    if args.list_systems:
        _print_available_systems()
        return 0

    errors = _validate_cli_args(args)
    if errors:
        for msg in errors:
            print(f"Erreur d'argument : {msg}", file=sys.stderr)
        return 2

    out_dir: Path = args.output_dir
    cfg = EmbeddingBenchmarkConfig(
        cache_dir=args.cache_dir,
        output_csv_path=out_dir / DEFAULT_EMBEDDING_BENCHMARK_CSV_PATH.name,
        output_json_path=out_dir / DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH.name,
        output_md_path=out_dir / DEFAULT_EMBEDDING_BENCHMARK_MD_PATH.name,
        bootstrap_iterations=args.bootstrap_iterations,
        device=args.device,
        include_reranker=not args.skip_reranker,
        selected_systems=tuple(args.systems) if args.systems else None,
    )

    t0 = time.perf_counter()
    try:
        payload = run_embedding_benchmark(
            cfg,
            progress_callback=_make_progress_printer(args.quiet),
        )
    except KeyboardInterrupt:
        print("\nExécution interrompue par l'utilisateur.", file=sys.stderr)
        return 130
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        print(f"Exécution annulée : {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Erreur inattendue lors du benchmark : {exc}", file=sys.stderr)
        return 1

    total_s = time.perf_counter() - t0
    print(
        f"\nComparaison terminée sur validation.json en {total_s:.1f} s "
        f"(n_aveugle={payload['metadata']['n_aveugle']}, plis={payload['metadata']['n_splits']})"
    )
    header = (
        f"{'Système':56} | {'Succ@5 av. (IC 95 %)':22} | {'Écart BM25e':11} | "
        f"{'P95 (ms)':8} | {'Taille':7} | Licence"
    )
    print(header)
    print("-" * len(header))
    for row in payload["results"]:
        s5_txt = (
            f"{row['succes5_aveugle']:4.1f} % "
            f"[{row['ic95_succes5_aveugle_bas']:4.1f};{row['ic95_succes5_aveugle_haut']:4.1f}]"
        )
        delta = (
            f"{row['delta_bm25_enrichi_s5']:+.1f} pts"
            if row["delta_bm25_enrichi_s5"] is not None
            else "réf."
        )
        size_txt = f"{row['taille_go_reference']:.2f} Go" if row["taille_go_reference"] >= 0.01 else "< 1 Mo"
        comm = "OK" if row["usage_commercial"] else "NON-COMM"
        print(
            f"{row['label'][:56]:56} | {s5_txt:22} | {delta:11} | "
            f"{row['latence_p95_ms']:8.1f} | {size_txt:7} | {row['licence']} ({comm})"
        )

    print("\nFichiers générés :")
    print(f"- {cfg.output_csv_path}")
    print(f"- {cfg.output_json_path}")
    print(f"- {cfg.output_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
