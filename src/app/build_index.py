"""Constructeur CLI des artefacts applicatifs (.npz, Stage 1 JSON, fiche_modele.json)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Callable, Sequence

from src.app.artifacts import (
    JsonStage1Scorer,
    save_articles_index,
    save_model_card,
)
from src.app.calibration import (
    evaluate_stage1_oof,
    extract_validation_signals,
    fit_and_calibrate_stage1_pipeline,
    resolve_validation_folds,
)
from src.app.config import (
    PrototypeConfig,
    build_retriever_from_profile,
    load_prototype_config,
    resolve_model_metadata,
)
from src.common.constants import DEFAULT_EMBEDDING_DEVICE
from src.common.io import sha256_file
from src.common.paths import (
    DEFAULT_ARTICLES_INDEX_PATH,
    DEFAULT_CORPUS_PATH,
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_PROTOTYPE_CONFIG_PATH,
    DEFAULT_STAGE1_MODEL_PATH,
    DEFAULT_VALIDATION_PATH,
    EMBEDDING_CACHE_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    assert_not_test_dataset,
)
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.retrieval.journal import get_git_commit
from src.retrieval.schemas import load_articles_dto


TRACKED_RUNTIME_LIBRARIES: tuple[str, ...] = (
    "numpy",
    "scikit-learn",
    "rank-bm25",
    "fastembed",
    "torch",
    "pydantic",
    "litellm",
    "fastapi",
    "uvicorn",
    "streamlit",
)


def collect_runtime_versions(
    libraries: Sequence[str] = TRACKED_RUNTIME_LIBRARIES,
) -> dict[str, Any]:
    """Collecte la version de Python et des bibliothèques clés de l'environnement."""
    lib_versions: dict[str, str | None] = {}
    for pkg in libraries:
        try:
            lib_versions[pkg] = pkg_version(pkg)
        except PackageNotFoundError:
            lib_versions[pkg] = None
    return {
        "python": platform.python_version(),
        "libraries": lib_versions,
    }


@dataclass(frozen=True, slots=True)
class BuildIndexSummary:
    """Résumé des artefacts générés par build_prototype_artifacts."""

    profile_name: str
    feature_schema: str
    articles_count: int
    validation_count: int
    index_path: Path | None
    stage1_path: Path
    model_card_path: Path
    metrics: dict[str, Any]
    duration_s: float


def build_prototype_artifacts(
    *,
    profile_name: str | None = None,
    config_path: Path = DEFAULT_PROTOTYPE_CONFIG_PATH,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_PATH,
    models_dir: Path = MODELS_DIR,
    device: str = DEFAULT_EMBEDDING_DEVICE,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
    embedding_backend: Any = None,
    reranker_backend: Any = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> BuildIndexSummary:
    """Construit et sauvegarde tous les artefacts du prototype pour le profil actif."""
    t_start = time.perf_counter()
    report = progress_cb or (lambda step, total, msg: print(f"[{step}/{total}] {msg}", flush=True))

    assert_not_test_dataset(Path(corpus_path))
    assert_not_test_dataset(Path(validation_path))

    report(1, 6, "Chargement de la configuration et contrôle des empreintes...")
    proto_cfg = load_prototype_config(config_path)
    active_name, profile = proto_cfg.get_profile(profile_name)
    corpus_sha = sha256_file(Path(corpus_path))
    val_sha = sha256_file(Path(validation_path))
    articles = load_articles_dto(Path(corpus_path))
    validation_items = json.loads(Path(validation_path).read_text(encoding="utf-8"))

    report(2, 6, f"Indexation du corpus ({len(articles)} articles, profil '{active_name}')...")
    bundle = build_retriever_from_profile(
        active_name,
        profile,
        device=device,
        embedding_backend=embedding_backend,
        reranker_backend=reranker_backend,
        cache_dir=cache_dir,
    )
    bundle.active_retriever.index(articles)

    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    index_path: Path | None = None
    if bundle.dense_retriever is not None:
        report(3, 6, "Export atomique de l'index vectoriel (.npz sans pickle)...")
        art_nums, doc_matrix = bundle.dense_retriever.export_embeddings()
        index_path = target_dir / DEFAULT_ARTICLES_INDEX_PATH.name
        save_articles_index(
            index_path,
            art_nums=art_nums,
            doc_matrix=doc_matrix,
            embedding_model=profile.embedding_model or "",
            corpus_sha256=corpus_sha,
        )
    else:
        report(3, 6, "Mode lexical pur (aucun index vectoriel .npz requis).")

    report(4, 6, f"Extraction des signaux '{profile.feature_schema}' sur validation...")
    folds = resolve_validation_folds(validation_items)
    features, statuts, retrieval_metrics = extract_validation_signals(
        validation_items, bundle, folds
    )

    report(5, 6, "Calibration et sauvegarde JSON du filtre amont Stage 1...")
    oof_metrics = evaluate_stage1_oof(features, statuts, folds, profile)
    all_indices = list(range(len(validation_items)))
    final_clf, tau_doute, tau_refus = fit_and_calibrate_stage1_pipeline(
        features, statuts, all_indices, profile
    )
    scorer = JsonStage1Scorer.from_sklearn_pipeline(
        final_clf,
        feature_schema=profile.feature_schema,
        tau_doute=tau_doute,
        tau_refus=tau_refus,
        max_false_refusal_rate=profile.stage1_max_false_refusal_rate,
        c_reg=profile.stage1_c_reg,
        profile_name=active_name,
        corpus_sha256=corpus_sha,
        validation_sha256=val_sha,
    )
    stage1_path = target_dir / DEFAULT_STAGE1_MODEL_PATH.name
    scorer.save(stage1_path)

    report(6, 6, "Génération de models/fiche_modele.json...")
    combined_metrics = {
        **retrieval_metrics,
        **oof_metrics,
        "tau_doute": round(tau_doute, 4),
        "tau_refus": round(tau_refus, 4),
    }
    card = {
        "profile_name": active_name,
        "feature_schema": profile.feature_schema,
        "parameters": profile.model_dump(),
        "model_metadata": resolve_model_metadata(profile),
        "versions": {
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "git_commit": get_git_commit(PROJECT_ROOT),
            "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **collect_runtime_versions(),
        },
        "data_fingerprints": {
            "corpus_sha256": corpus_sha,
            "validation_sha256": val_sha,
            "articles_index_sha256": sha256_file(index_path) if index_path else None,
            "stage1_model_sha256": sha256_file(stage1_path),
            "articles_count": len(articles),
            "validation_count": len(validation_items),
        },
        "metrics_validation": combined_metrics,
        "limitations": [
            "Couvre uniquement la loi n° 013-2026/ALP (Code du travail du Burkina Faso).",
            "Les décrets d'application et conventions collectives ne sont pas inclus.",
            "Aide documentaire : ne remplace ni un avocat ni un inspecteur du travail.",
        ],
    }
    model_card_path = target_dir / DEFAULT_MODEL_CARD_PATH.name
    save_model_card(model_card_path, card)

    return BuildIndexSummary(
        profile_name=active_name,
        feature_schema=profile.feature_schema,
        articles_count=len(articles),
        validation_count=len(validation_items),
        index_path=index_path,
        stage1_path=stage1_path,
        model_card_path=model_card_path,
        metrics=combined_metrics,
        duration_s=round(time.perf_counter() - t_start, 2),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.app.build_index",
        description="Construit les artefacts du prototype depuis config/prototype_config.json.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profil à utiliser (défaut : default_profile dans prototype_config.json).",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="Affiche les profils disponibles puis quitte sans construire.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PROTOTYPE_CONFIG_PATH,
        help="Chemin vers prototype_config.json.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Répertoire de sortie des artefacts générés.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_EMBEDDING_DEVICE,
        help="Périphérique ONNX ('auto', 'cuda' ou 'cpu').",
    )
    return parser


def _print_profiles(cfg: PrototypeConfig) -> None:
    print(f"Profil par défaut : {cfg.default_profile}")
    for name, profile in cfg.profiles.items():
        marker = " (défaut)" if name == cfg.default_profile else ""
        print(
            f" - {name}{marker}: mode={profile.retrieval_mode}, "
            f"embedding={profile.embedding_model}, reranker={profile.use_reranker}, "
            f"schema={profile.feature_schema}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI avec gestion propre des erreurs et codes de retour."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.list_profiles:
            _print_profiles(load_prototype_config(args.config))
            return 0

        summary = build_prototype_artifacts(
            profile_name=args.profile,
            config_path=args.config,
            models_dir=args.models_dir,
            device=args.device,
        )
        print(
            f"Terminé en {summary.duration_s:.2f}s | profil='{summary.profile_name}' | "
            f"schema='{summary.feature_schema}' | Rappel@5 aveugle={summary.metrics['rappel5_aveugle_pct']}% | "
            f"Refus HC={summary.metrics['refus_hors_champ_oof_pct']}% | "
            f"Faux refus={summary.metrics['faux_refus_oof_pct']}%",
            flush=True,
        )
        return 0
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterruption demandée par l'utilisateur.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
