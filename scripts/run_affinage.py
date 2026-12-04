"""Interface en ligne de commande pour l'expérience de transfert progressif."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.constants import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_FINETUNE_BATCH_SIZE,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_FINETUNE_HEAD_LR,
    DEFAULT_FINETUNE_LR,
    DEFAULT_FINETUNE_MODEL,
    DEFAULT_FINETUNE_PARTIAL_LAYERS,
    DEFAULT_FINETUNE_PATIENCE,
    DEFAULT_RANDOM_STATE,
)
from src.retrieval.affinage import ALL_REGIMES, AffinageConfig, run_affinage_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare 4 régimes de transfert (E0 gelé, E1 tête légère, E2 partiel, E3 complet) "
            "sur validation.json (5 plis groupés par famille) avec surveillance du surapprentissage."
        )
    )
    parser.add_argument("--model", default=DEFAULT_FINETUNE_MODEL, help="Identifiant Hugging Face du modèle léger.")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=list(ALL_REGIMES),
        choices=list(ALL_REGIMES),
        help="Régimes à évaluer.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_FINETUNE_EPOCHS, help="Nombre maximal d'époques.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_FINETUNE_BATCH_SIZE, help="Taille des lots.")
    parser.add_argument("--lr", type=float, default=DEFAULT_FINETUNE_LR, help="Taux d'apprentissage Transformer (E2/E3).")
    parser.add_argument("--head-lr", type=float, default=DEFAULT_FINETUNE_HEAD_LR, help="Taux d'apprentissage tête (E1).")
    parser.add_argument("--patience", type=int, default=DEFAULT_FINETUNE_PATIENCE, help="Patience d'arrêt précoce.")
    parser.add_argument(
        "--partial-layers",
        type=int,
        default=DEFAULT_FINETUNE_PARTIAL_LAYERS,
        help="Nombre de couches Transformer dégelées en E2_partiel.",
    )
    parser.add_argument("--device", default=DEFAULT_EMBEDDING_DEVICE, help="Matériel cible (auto, cuda, cpu).")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE, help="Graine aléatoire.")
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITERATIONS,
        help="Nombre de tirages bootstrap par famille.",
    )
    parser.add_argument("--no-checkpoints", action="store_true", help="Désactive la sauvegarde disque des époques.")
    parser.add_argument(
        "--max-duration-min",
        type=int,
        default=180,
        help="Plafond de durée en minutes avant arrêt propre (défaut : 180 min).",
    )
    parser.add_argument(
        "--include-complementary",
        action="store_true",
        help="Inclut aussi les articles complémentaires dans les paires d'entraînement.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = AffinageConfig(
        model_id=args.model,
        regimes=tuple(args.regimes),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        head_learning_rate=args.head_lr,
        patience=args.patience,
        partial_unfreeze_layers=args.partial_layers,
        device=args.device,
        random_state=args.seed,
        bootstrap_iterations=args.bootstrap_iterations,
        save_checkpoints=not args.no_checkpoints,
        max_duration_seconds=max(60, args.max_duration_min * 60),
        include_complementary=args.include_complementary,
    )
    try:
        payload = run_affinage_experiment(cfg, write_outputs=True)
    except (ValueError, FileNotFoundError, PermissionError, ImportError) as exc:
        print(f"Erreur d'exécution : {exc}", file=sys.stderr)
        return 2

    print("\n=== Résumé transfert progressif : extracteur gelé vs affinage ===")
    for row in payload["summaries"]:
        print(
            f"- {row['regime']:16s} | Succès@5={row['succes5_aveugle']:5.1f}% "
            f"[{row['ic95_succes5_aveugle_bas']:4.1f}; {row['ic95_succes5_aveugle_haut']:4.1f}] "
            f"| ΔE0={row['delta_vs_e0_s5'] if row['delta_vs_e0_s5'] is not None else 'ref'} "
            f"| t={row['temps_entrainement_s']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
