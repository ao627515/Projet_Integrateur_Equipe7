#!/usr/bin/env python3
"""Point d'entrée CLI léger pour l'export de l'audit manuel de fidélité LLM (B4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.common.paths import PROJECT_ROOT
from src.evaluation.audit_fidelite import (
    AuditFideliteConfig,
    AuditGenerationError,
    AuditRunSummary,
    CandidateSource,
    CustomJsonSource,
    FidelityAuditRunner,
    TestRawResultsSource,
    ValidationCacheSource,
    build_default_retrieval_pipeline_for_audit,
    load_articles_dto,
)
from src.evaluation.audit_html import export_audit_html
from src.generation.factory import try_build_cascade_assistant


def _resolve_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def build_parser() -> argparse.ArgumentParser:
    defaults = AuditFideliteConfig()
    parser = argparse.ArgumentParser(
        description="Exporte des échantillons stratifiés pour l'audit manuel de fidélité (splits figés ou JSON personnalisé)."
    )
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--input", type=Path, default=None, help="Fichier JSON externe (exécute recherche + LLM bout en bout).")
    parser.add_argument("--output", type=Path, default=None, help="Chemin du CSV de sortie en mode --input.")
    parser.add_argument("--out-dir", type=Path, default=defaults.reports_dir, help="Dossier de sortie des CSV en mode --split.")
    parser.add_argument("--corpus", type=Path, default=defaults.corpus_path)
    parser.add_argument("--validation", type=Path, default=defaults.validation_path)
    parser.add_argument("--validation-cache", type=Path, default=defaults.validation_cache_path)
    parser.add_argument("--test-results", type=Path, default=defaults.test_raw_results_path)
    parser.add_argument("--n", type=int, default=defaults.sample_size, help="Nombre de questions stratifiées en mode --split.")
    parser.add_argument("--limit", type=int, default=None, help="Limite le nombre de questions en mode --input.")
    parser.add_argument("--stratified", action="store_true", help="Sous-échantillon déterministe avec --input et --limit.")
    parser.add_argument("--seed", type=int, default=defaults.random_state)
    parser.add_argument("--no-cache", action="store_true", help="Ignore le cache JSONL et régénère toutes les réponses.")
    parser.add_argument("--allow-degraded", action="store_true", help="Autorise l'export en mode dégradé si le LLM est indisponible.")
    parser.add_argument("--no-progress", action="store_true", help="Désactive la barre de progression tqdm.")
    parser.add_argument("--with-html", action="store_true", help="Génère aussi l'interface HTML autonome à côté de chaque CSV.")
    parser.add_argument("--html-from-csv", type=Path, default=None, help="Convertit directement un CSV d'audit existant en interface HTML hors ligne.")
    parser.add_argument("--dry-run", action="store_true", help="Valide les entrées et la stratification sans appeler le LLM.")
    return parser


def _print_summary(s: AuditRunSummary) -> None:
    if s.dry_run:
        print(
            f"[DRY-RUN | {s.source_name}] n={s.total} | aveugle={s.aveugle_count} | "
            f"equipe={s.equipe_count} | multi={s.multi_articles_count} | renvoi={s.renvoi_externe_count} | "
            f"familles={s.unique_families_count} | double_annot={s.double_annot_count} | juriste={s.juriste_count}"
        )
        return

    actions_txt = ", ".join(f"{k}={v}" for k, v in sorted(s.action_counts.items()))
    print("-" * 88, flush=True)
    print(f"Bilan [{s.source_name}] -> {s.output_path}", flush=True)
    print(
        f"  Lignes={s.total} (cache={s.from_cache}, live={s.live_calls}, dégradées={s.degraded_count}) | "
        f"Citations valides={s.valid_citations_count}/{s.total}",
        flush=True,
    )
    print(
        f"  Actions: {actions_txt or 'aucune'} | Latence moy={s.mean_latency_ms:.0f} ms, "
        f"P95={s.p95_latency_ms:.0f} ms | Durée={s.elapsed_s:.1f} s",
        flush=True,
    )


def main() -> int:
    args = build_parser().parse_args()
    out_dir = _resolve_path(args.out_dir) or AuditFideliteConfig().reports_dir
    corpus_path = _resolve_path(args.corpus) or AuditFideliteConfig().corpus_path
    validation_path = _resolve_path(args.validation) or AuditFideliteConfig().validation_path
    val_cache_path = _resolve_path(args.validation_cache) or AuditFideliteConfig().validation_cache_path
    test_results_path = _resolve_path(args.test_results) or AuditFideliteConfig().test_raw_results_path
    input_path = _resolve_path(args.input)
    output_path = _resolve_path(args.output)
    html_csv_path = _resolve_path(args.html_from_csv)

    try:
        if html_csv_path is not None:
            html_out = export_audit_html(html_csv_path, html_path=output_path)
            print(f"Interface HTML générée : {html_out}", flush=True)
            return 0

        print("[1/4] Chargement du corpus officiel et des sources...", flush=True)
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus introuvable : '{corpus_path}'.")
        articles = load_articles_dto(corpus_path)
        articles_by_num = {a.numero: a for a in articles}

        jobs: list[tuple[CandidateSource, Path, bool]] = []
        if input_path is not None:
            src = CustomJsonSource(input_path, limit=args.limit, stratified=args.stratified, seed=args.seed)
            out_csv = output_path or (out_dir / f"audit_fidelite_{input_path.stem}.csv")
            src.load()  # Pré-validation stricte (inclut assert_not_test_dataset) avant tout chargement lourd
            jobs.append((src, out_csv, False))
        else:
            if args.split in ("validation", "both"):
                jobs.append((ValidationCacheSource(validation_path, val_cache_path), out_dir / f"audit_fidelite_validation_{args.n}.csv", True))
            if args.split in ("test", "both"):
                jobs.append((TestRawResultsSource(test_results_path, AuditFideliteConfig().model_label), out_dir / f"audit_fidelite_test_{args.n}.csv", True))

        assistant = None
        expected_models: tuple[str, ...] = ()
        call_delay_s = 0.0
        retrieval_pipeline = None

        if not args.dry_run:
            print("[2/4] Initialisation de l'assistant LLM (.env)...", flush=True)
            init = try_build_cascade_assistant()
            if init.ready and init.assistant is not None and init.config is not None:
                assistant = init.assistant
                expected_models = init.models
                call_delay_s = float(init.config.call_delay_s)
                print(f"      Modèles={expected_models}, delay={call_delay_s}s", flush=True)
            elif args.allow_degraded:
                print(f"      [AVERTISSEMENT] LLM indisponible ({init.reason}) -> mode dégradé activé.", flush=True)
            else:
                print(f"[ERREUR] Assistant LLM non prêt : {init.reason}", file=sys.stderr)
                return 1

            if input_path is not None:
                print("[3/4] Indexation corpus + calibration Stage 1 sur validation.json...", flush=True)
                cfg_tmp = AuditFideliteConfig(corpus_path=corpus_path, validation_path=validation_path, random_state=args.seed)
                retrieval_pipeline = build_default_retrieval_pipeline_for_audit(cfg_tmp, articles)
            else:
                print("[3/4] Réutilisation des top-5 figés (aucun index à reconstruire).", flush=True)

        cfg = AuditFideliteConfig(
            corpus_path=corpus_path,
            validation_path=validation_path,
            validation_cache_path=val_cache_path,
            test_raw_results_path=test_results_path,
            reports_dir=out_dir,
            sample_size=args.n,
            random_state=args.seed,
            expected_models=expected_models,
            use_cache=not args.no_cache,
            allow_degraded=args.allow_degraded,
            call_delay_s=call_delay_s,
            show_progress=not args.no_progress,
        )
        runner = FidelityAuditRunner(cfg, articles_by_num, assistant=assistant, retrieval_pipeline=retrieval_pipeline)

        print("[4/4] Traitement et export des échantillons...", flush=True)
        for src, out_csv, stratify in jobs:
            summary = runner.run(src, out_csv, stratify=stratify, dry_run=args.dry_run)
            _print_summary(summary)
            if args.with_html and not args.dry_run and summary.output_path is not None:
                html_out = export_audit_html(summary.output_path)
                print(f"  Interface HTML -> {html_out}", flush=True)
        return 0

    except PermissionError as exc:
        print(f"[BLOQUÉ] {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, KeyError, ValueError, AuditGenerationError) as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INTERROMPU] Exécution arrêtée par l'utilisateur. Les réponses déjà traitées sont conservées en cache.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
