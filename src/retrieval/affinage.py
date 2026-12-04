"""Expérience scientifique de transfert progressif (gelé vs affiné) — Séance 7 / Tâche A3.

Compare quatre régimes d'apprentissage par transfert sur le même protocole que le J4
(``validation.json``, 5 plis ``StratifiedGroupKFold`` groupés par ``famille_id``, graine 42,
zéro accès à ``test.json``) :

- ``E0_gele`` : extracteur pré-entraîné gelé (0 époque, référence dense légère) ;
- ``E1_tete_legere`` : extracteur gelé + tête résiduelle légère entraînée seule ;
- ``E2_partiel`` : affinage des dernières couches Transformer uniquement ;
- ``E3_complet`` : affinage complet du réseau à petit taux d'apprentissage.

Surveille le surapprentissage à chaque époque (perte et Succès@5 train vs pli de validation),
applique l'arrêt précoce avec sauvegarde par époque, puis compare les régimes par bootstrap
apparié tiré par famille et analyse d'erreurs stratifiée.
"""

from __future__ import annotations

import csv
import gc
import io
import json
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.constants import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_EMBEDDING_DEVICE,
    DEFAULT_FINETUNE_BATCH_SIZE,
    DEFAULT_FINETUNE_DROPOUT,
    DEFAULT_FINETUNE_EPOCHS,
    DEFAULT_FINETUNE_HEAD_LR,
    DEFAULT_FINETUNE_LR,
    DEFAULT_FINETUNE_MAX_DURATION_S,
    DEFAULT_FINETUNE_MODEL,
    DEFAULT_FINETUNE_PARTIAL_LAYERS,
    DEFAULT_FINETUNE_PATIENCE,
    DEFAULT_FINETUNE_WARMUP_RATIO,
    DEFAULT_FINETUNE_WEIGHT_DECAY,
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TOP_K,
)
from src.common.io import atomic_write_text
from src.common.paths import (
    DEFAULT_AFFINAGE_CHECKPOINTS_DIR,
    DEFAULT_AFFINAGE_CSV_PATH,
    DEFAULT_AFFINAGE_FIG_PATH,
    DEFAULT_AFFINAGE_JSON_PATH,
    DEFAULT_AFFINAGE_MD_PATH,
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH,
    DEFAULT_VALIDATION_PATH,
    assert_not_test_dataset,
)
from src.retrieval.benchmark_catalog import MODEL_CARDS
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.comparaison_embeddings import bootstrap_metric_ci, bootstrap_paired_delta
from src.retrieval.evaluation import (
    build_group_ids,
    compute_all_item_scores,
    get_validation_folds,
    read_field,
    score_question_top_k,
)
from src.retrieval.representations import (
    RepresentationConfig,
    build_article_text,
    extract_question_text,
)
from src.retrieval.schemas import load_articles_dto, load_validation_questions_dto

ALL_REGIMES: tuple[str, ...] = ("E0_gele", "E1_tete_legere", "E2_partiel", "E3_complet")

REGIME_LABELS: dict[str, str] = {
    "E0_gele": "E0 : Extracteur pré-entraîné gelé (0 époque)",
    "E1_tete_legere": "E1 : Extracteur gelé + tête résiduelle légère",
    "E2_partiel": "E2 : Affinage partiel (dernières couches Transformer)",
    "E3_complet": "E3 : Affinage complet (tout le réseau, petit taux d'apprentissage)",
}


@dataclass(frozen=True, slots=True)
class AffinageConfig:
    """Paramètres reproductibles de l'expérience de transfert progressif."""

    model_id: str = DEFAULT_FINETUNE_MODEL
    regimes: tuple[str, ...] = ALL_REGIMES
    corpus_path: Path = DEFAULT_CORPUS_PATH
    validation_path: Path = DEFAULT_VALIDATION_PATH
    benchmark_json_path: Path = DEFAULT_EMBEDDING_BENCHMARK_JSON_PATH
    output_csv_path: Path = DEFAULT_AFFINAGE_CSV_PATH
    output_json_path: Path = DEFAULT_AFFINAGE_JSON_PATH
    output_md_path: Path = DEFAULT_AFFINAGE_MD_PATH
    output_fig_path: Path = DEFAULT_AFFINAGE_FIG_PATH
    checkpoints_dir: Path = DEFAULT_AFFINAGE_CHECKPOINTS_DIR
    n_splits: int = DEFAULT_N_SPLITS
    top_k: int = DEFAULT_TOP_K
    random_state: int = DEFAULT_RANDOM_STATE
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS
    epochs: int = DEFAULT_FINETUNE_EPOCHS
    batch_size: int = DEFAULT_FINETUNE_BATCH_SIZE
    learning_rate: float = DEFAULT_FINETUNE_LR
    head_learning_rate: float = DEFAULT_FINETUNE_HEAD_LR
    weight_decay: float = DEFAULT_FINETUNE_WEIGHT_DECAY
    warmup_ratio: float = DEFAULT_FINETUNE_WARMUP_RATIO
    patience: int = DEFAULT_FINETUNE_PATIENCE
    partial_unfreeze_layers: int = DEFAULT_FINETUNE_PARTIAL_LAYERS
    dropout: float = DEFAULT_FINETUNE_DROPOUT
    device: str = DEFAULT_EMBEDDING_DEVICE
    include_complementary: bool = False
    save_checkpoints: bool = True
    max_duration_seconds: int = DEFAULT_FINETUNE_MAX_DURATION_S


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Mesures par époque et par pli pour la surveillance du surapprentissage."""

    regime: str
    fold: int
    epoch: int
    train_loss: float | None
    val_loss: float | None
    train_succes5: float
    val_succes5_aveugle: float
    val_rappel5_aveugle: float
    val_succes5_global: float
    epoch_time_s: float
    is_best: bool = False


@dataclass(frozen=True, slots=True)
class RegimeSummary:
    """Bilan hors-pli agrégé (performance ± IC 95 %, écarts et coûts) pour un régime."""

    regime: str
    label: str
    model_id: str
    licence: str
    usage_commercial: bool
    taille_go_reference: float
    trainable_params: int
    total_params: int
    trainable_pct: float
    best_epoch_median: float
    n_folds_completed: int
    n_aveugle: int
    n_global: int
    succes5_aveugle: float
    ic95_succes5_aveugle_bas: float
    ic95_succes5_aveugle_haut: float
    rappel5_aveugle: float
    ic95_rappel5_aveugle_bas: float
    ic95_rappel5_aveugle_haut: float
    succes5_global: float
    rappel5_global: float
    delta_vs_e0_s5: float | None
    ic95_delta_e0_s5_bas: float | None
    ic95_delta_e0_s5_haut: float | None
    gain_vs_e0_etabli: bool | None
    perte_vs_e0_etablie: bool | None
    delta_vs_bm25_s5: float | None
    ic95_delta_bm25_s5_bas: float | None
    ic95_delta_bm25_s5_haut: float | None
    gain_vs_bm25_etabli: bool | None
    delta_vs_e5_large_s5: float | None
    temps_entrainement_s: float
    latence_moy_ms: float
    latence_p95_ms: float
    arret_precoce_declenche: bool
    budget_depasse: bool
    device_actif: str
    stratified_breakdown: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FoldRunOutput:
    """Sortie retournée par l'exécution d'un régime sur un pli."""

    epoch_history: list[EpochMetrics]
    oof_scores: dict[int, tuple[float, float]]
    latencies_ms: list[float]
    train_time_s: float
    best_epoch: int
    trainable_params: int
    total_params: int
    early_stopped: bool
    budget_exceeded: bool
    device_used: str


FoldRunnerFn = Callable[
    [
        str,
        int,
        np.ndarray,
        np.ndarray,
        Sequence[Any],
        Sequence[Any],
        AffinageConfig,
        float,
    ],
    FoldRunOutput,
]


def validate_affinage_config(cfg: AffinageConfig) -> None:
    """Valide l'isolation de test.json, les régimes et les hyperparamètres."""
    assert_not_test_dataset(cfg.validation_path)
    if not cfg.regimes:
        raise ValueError("Au moins un régime doit être sélectionné.")
    unknown = [r for r in cfg.regimes if r not in ALL_REGIMES]
    if unknown:
        raise ValueError(f"Régime(s) inconnu(s) : {unknown}. Choix : {', '.join(ALL_REGIMES)}.")
    if cfg.n_splits < 2:
        raise ValueError(f"n_splits doit être >= 2 (reçu : {cfg.n_splits}).")
    if cfg.top_k < 1:
        raise ValueError(f"top_k doit être >= 1 (reçu : {cfg.top_k}).")
    if cfg.epochs < 1:
        raise ValueError(f"epochs doit être >= 1 (reçu : {cfg.epochs}).")
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size doit être >= 1 (reçu : {cfg.batch_size}).")
    if cfg.learning_rate <= 0 or cfg.head_learning_rate <= 0:
        raise ValueError("Les taux d'apprentissage doivent être strictement positifs.")
    if cfg.bootstrap_iterations < 1:
        raise ValueError(f"bootstrap_iterations doit être >= 1 (reçu : {cfg.bootstrap_iterations}).")
    if not cfg.corpus_path.exists():
        raise FileNotFoundError(f"Fichier corpus introuvable : {cfg.corpus_path}")
    if not cfg.validation_path.exists():
        raise FileNotFoundError(f"Fichier de validation introuvable : {cfg.validation_path}")


def set_global_seed(seed: int) -> None:
    """Fixe les graines Python, NumPy et PyTorch pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_e5_prefixes(model_id: str) -> tuple[str, str]:
    """Retourne les préfixes asymétriques (requête, passage) requis pour la famille E5."""
    if "e5" in model_id.lower():
        return "query: ", "passage: "
    return "", ""


def verify_no_family_leakage(
    items: Sequence[Any], train_idx: Sequence[int], val_idx: Sequence[int]
) -> None:
    """Vérifie qu'aucune famille_id ne chevauche les indices train et validation."""
    groups = build_group_ids(items)
    train_groups = {groups[int(i)] for i in train_idx}
    val_groups = {groups[int(i)] for i in val_idx}
    overlap = train_groups & val_groups
    if overlap:
        sample = ", ".join(sorted(overlap)[:5])
        raise ValueError(f"Fuite de famille_id détectée entre train et val : {sample}")


def build_training_pairs(
    items: Sequence[Any],
    indices: Sequence[int],
    articles_by_num: Mapping[int, Any],
    model_id: str,
    include_complementary: bool = False,
) -> list[tuple[str, str]]:
    """Construit les paires (question, texte_article) sur un sous-ensemble sans fuite QA."""
    q_prefix, p_prefix = format_e5_prefixes(model_id)
    pairs: list[tuple[str, str]] = []
    for raw_idx in indices:
        it = items[int(raw_idx)]
        if read_field(it, "statut_champ") != "dans_le_champ":
            continue
        q_text = extract_question_text(it)
        ap = read_field(it, "article_principal")
        if ap is None:
            continue
        target_nums = [int(ap)]
        if include_complementary:
            comps = read_field(it, "articles_complementaires") or []
            for comp in comps:
                c_int = int(comp)
                if c_int not in target_nums:
                    target_nums.append(c_int)
        for num in target_nums:
            art = articles_by_num.get(num)
            if art is None:
                continue
            art_text = build_article_text(art, include_metadata=True)
            pairs.append((f"{q_prefix}{q_text}", f"{p_prefix}{art_text}"))
    return pairs


class ResidualProjectionHead(nn.Module):
    """Tête linéaire résiduelle légère (initialisée à l'identité) + normalisation L2."""

    def __init__(self, embedding_dim: int, dropout: float = DEFAULT_FINETUNE_DROPOUT) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(embedding_dim, embedding_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        projected = embeddings + self.linear(self.dropout(embeddings))
        return F.normalize(projected, p=2, dim=-1)


def _locate_transformer_layers(model: nn.Module) -> list[nn.Module]:
    """Localise la séquence des blocs Transformer d'un module PyTorch ou SentenceTransformer."""
    candidates: list[Any] = [model]
    for attr in ("0", "auto_model", "model"):
        if hasattr(model, attr):
            candidates.append(getattr(model, attr))
    if hasattr(model, "__getitem__"):
        try:
            first = model[0]
            candidates.append(first)
            if hasattr(first, "auto_model"):
                candidates.append(first.auto_model)
        except (IndexError, KeyError, TypeError):
            pass

    for root in candidates:
        for path in (("encoder", "layer"), ("transformer", "layer"), ("model", "layers"), ("layers",)):
            cur = root
            for part in path:
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if isinstance(cur, nn.ModuleList) or (isinstance(cur, Sequence) and len(cur) > 0):
                return list(cur)
    return []


def configure_trainable_parameters(
    model: nn.Module,
    regime: str,
    partial_unfreeze_layers: int = DEFAULT_FINETUNE_PARTIAL_LAYERS,
    head: nn.Module | None = None,
) -> tuple[int, int]:
    """Applique la politique de gel/dégel du régime et retourne (entraînables, total)."""
    if regime not in ALL_REGIMES:
        raise ValueError(f"Régime inconnu : {regime}")

    for param in model.parameters():
        param.requires_grad = False
    if head is not None:
        for param in head.parameters():
            param.requires_grad = False

    if regime == "E1_tete_legere":
        target_head = head if head is not None else getattr(model, "head", None)
        if target_head is None:
            raise ValueError("Le régime E1_tete_legere requiert un module head.")
        for param in target_head.parameters():
            param.requires_grad = True
    elif regime == "E2_partiel":
        layers = _locate_transformer_layers(model)
        if not layers:
            raise ValueError("Impossible de localiser les couches Transformer pour E2_partiel.")
        n_unfreeze = max(1, min(partial_unfreeze_layers, len(layers)))
        for layer in layers[-n_unfreeze:]:
            for param in layer.parameters():
                param.requires_grad = True
        for attr in ("pooler", "head"):
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
                for param in sub.parameters():
                    param.requires_grad = True
    elif regime == "E3_complet":
        for param in model.parameters():
            param.requires_grad = True

    seen: set[int] = set()
    trainable = 0
    total = 0
    modules: list[nn.Module] = [model] + ([head] if head is not None else [])
    for mod in modules:
        for param in mod.parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            numel = param.numel()
            total += numel
            if param.requires_grad:
                trainable += numel
    return trainable, total


def compute_mnrl_loss(
    query_embs: torch.Tensor,
    pos_embs: torch.Tensor,
    scale: float = 20.0,
) -> torch.Tensor:
    """Calcule la perte MultipleNegativesRankingLoss (infoNCE sur négatifs intra-lot)."""
    if query_embs.shape != pos_embs.shape:
        raise ValueError(f"Formes incompatibles : {query_embs.shape} vs {pos_embs.shape}")
    if query_embs.size(0) == 0:
        return torch.zeros((), device=query_embs.device, dtype=query_embs.dtype)
    q_norm = F.normalize(query_embs, p=2, dim=-1)
    p_norm = F.normalize(pos_embs, p=2, dim=-1)
    logits = scale * torch.matmul(q_norm, p_norm.transpose(0, 1))
    labels = torch.arange(logits.size(0), device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, labels)


def evaluate_encoder_on_split(
    encode_queries_fn: Callable[[list[str]], np.ndarray],
    encode_passages_fn: Callable[[list[str]], np.ndarray],
    articles: Sequence[Any],
    items: Sequence[Any],
    eval_indices: Sequence[int],
    model_id: str,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[dict[int, tuple[float, float]], list[float]]:
    """Évalue un bi-encodeur sur les questions dans_le_champ de eval_indices."""
    q_prefix, p_prefix = format_e5_prefixes(model_id)
    art_nums = [int(read_field(a, "numero")) for a in articles]
    art_texts = [f"{p_prefix}{build_article_text(a, include_metadata=True)}" for a in articles]
    doc_embs = np.asarray(encode_passages_fn(art_texts), dtype=np.float32)
    doc_norms = np.linalg.norm(doc_embs, axis=1, keepdims=True)
    doc_embs = doc_embs / np.clip(doc_norms, 1e-12, None)

    scores_by_idx: dict[int, tuple[float, float]] = {}
    latencies_ms: list[float] = []
    for raw_idx in eval_indices:
        idx = int(raw_idx)
        it = items[idx]
        if read_field(it, "statut_champ") != "dans_le_champ":
            continue
        q_text = f"{q_prefix}{extract_question_text(it)}"
        t0 = time.perf_counter()
        q_emb = np.asarray(encode_queries_fn([q_text]), dtype=np.float32)
        q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_emb = q_emb / np.clip(q_norm, 1e-12, None)
        sims = (q_emb @ doc_embs.T)[0]
        top_pos = np.argsort(-sims)[:top_k]
        top_numeros = [art_nums[int(p)] for p in top_pos]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        scores_by_idx[idx] = score_question_top_k(it, top_numeros)
    return scores_by_idx, latencies_ms


def _resolve_torch_device(requested: str) -> str:
    req = requested.lower().strip()
    if req in ("auto", "gpu"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA demandé mais indisponible sur cette machine.")
    return req


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _encode_batch_st(
    st_model: Any,
    texts: Sequence[str],
    device: str,
    head: ResidualProjectionHead | None = None,
    with_grad: bool = False,
) -> torch.Tensor:
    """Encode un lot via SentenceTransformer en conservant le graphe de gradients si demandé."""
    features = st_model.tokenize(list(texts))
    features = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in features.items()}
    use_amp = device.startswith("cuda")
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cpu", enabled=False)
    if with_grad:
        with ctx:
            out = st_model.forward(features)["sentence_embedding"].float()
    else:
        with torch.no_grad(), ctx:
            out = st_model.forward(features)["sentence_embedding"].float()
    if head is not None:
        return head(out)
    return F.normalize(out, p=2, dim=-1)


def _encode_corpus_or_queries(
    st_model: Any,
    texts: Sequence[str],
    device: str,
    batch_size: int,
    head: ResidualProjectionHead | None = None,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    st_model.eval()
    if head is not None:
        head.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            embs = _encode_batch_st(st_model, batch, device=device, head=head, with_grad=False)
            chunks.append(embs.detach().cpu().numpy())
    return np.vstack(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)


def _evaluate_pair_loss(
    st_model: Any,
    pairs: Sequence[tuple[str, str]],
    device: str,
    batch_size: int,
    head: ResidualProjectionHead | None = None,
) -> float | None:
    if len(pairs) < 2:
        return None
    st_model.eval()
    if head is not None:
        head.eval()
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            if len(batch) < 2:
                continue
            qs = [p[0] for p in batch]
            ps = [p[1] for p in batch]
            q_emb = _encode_batch_st(st_model, qs, device=device, head=head, with_grad=False)
            p_emb = _encode_batch_st(st_model, ps, device=device, head=head, with_grad=False)
            losses.append(float(compute_mnrl_loss(q_emb, p_emb).item()))
    return round(float(np.mean(losses)), 4) if losses else None


def _run_torch_fold(
    regime: str,
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    articles: Sequence[Any],
    items: Sequence[Any],
    cfg: AffinageConfig,
    deadline_ts: float,
) -> FoldRunOutput:
    """Exécute un pli réel avec SentenceTransformer + PyTorch et arrêt précoce."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Le paquet 'sentence-transformers' est requis pour exécuter l'affinage réel "
            "(installez-le via `uv sync --group finetune` ou `pip install sentence-transformers`)."
        ) from exc

    device = _resolve_torch_device(cfg.device)
    set_global_seed(cfg.random_state + fold_idx)
    articles_by_num = {int(read_field(a, "numero")): a for a in articles}
    train_pairs = build_training_pairs(
        items, train_idx, articles_by_num, cfg.model_id, include_complementary=cfg.include_complementary
    )
    val_pairs = build_training_pairs(
        items, val_idx, articles_by_num, cfg.model_id, include_complementary=False
    )

    st_model = SentenceTransformer(cfg.model_id, device=device)
    emb_dim = int(st_model.get_sentence_embedding_dimension())
    head: ResidualProjectionHead | None = (
        ResidualProjectionHead(emb_dim, dropout=cfg.dropout).to(device)
        if regime == "E1_tete_legere"
        else None
    )
    trainable_params, total_params = configure_trainable_parameters(
        st_model, regime, partial_unfreeze_layers=cfg.partial_unfreeze_layers, head=head
    )

    def _eval_split(eval_indices: Sequence[int]) -> tuple[dict[int, tuple[float, float]], list[float]]:
        return evaluate_encoder_on_split(
            lambda qs: _encode_corpus_or_queries(st_model, qs, device, cfg.batch_size, head),
            lambda ps: _encode_corpus_or_queries(st_model, ps, device, cfg.batch_size, head),
            articles,
            items,
            eval_indices,
            cfg.model_id,
            top_k=cfg.top_k,
        )

    def _summarize_split(
        scores: Mapping[int, tuple[float, float]], eval_indices: Sequence[int]
    ) -> tuple[float, float, float]:
        ave_s, ave_r, glob_s = [], [], []
        for raw_i in eval_indices:
            i = int(raw_i)
            if i not in scores:
                continue
            s5, r5 = scores[i]
            glob_s.append(s5)
            if read_field(items[i], "origine") == "aveugle":
                ave_s.append(s5)
                ave_r.append(r5)
        return (
            round(100.0 * float(np.mean(ave_s)), 1) if ave_s else 0.0,
            round(100.0 * float(np.mean(ave_r)), 1) if ave_r else 0.0,
            round(100.0 * float(np.mean(glob_s)), 1) if glob_s else 0.0,
        )

    t0 = time.perf_counter()
    train_scores_0, _ = _eval_split(train_idx)
    val_scores_0, val_lat_0 = _eval_split(val_idx)
    val_loss_0 = _evaluate_pair_loss(st_model, val_pairs, device, cfg.batch_size, head)
    train_loss_0 = _evaluate_pair_loss(st_model, train_pairs, device, cfg.batch_size, head)
    tr_s0 = round(100.0 * float(np.mean([v[0] for v in train_scores_0.values()])), 1) if train_scores_0 else 0.0
    av_s0, av_r0, gl_s0 = _summarize_split(val_scores_0, val_idx)

    history: list[EpochMetrics] = [
        EpochMetrics(
            regime=regime,
            fold=fold_idx,
            epoch=0,
            train_loss=train_loss_0,
            val_loss=val_loss_0,
            train_succes5=tr_s0,
            val_succes5_aveugle=av_s0,
            val_rappel5_aveugle=av_r0,
            val_succes5_global=gl_s0,
            epoch_time_s=round(time.perf_counter() - t0, 2),
            is_best=(regime == "E0_gele"),
        )
    ]

    if regime == "E0_gele":
        del st_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return FoldRunOutput(
            epoch_history=history,
            oof_scores=val_scores_0,
            latencies_ms=val_lat_0,
            train_time_s=0.0,
            best_epoch=0,
            trainable_params=trainable_params,
            total_params=total_params,
            early_stopped=False,
            budget_exceeded=False,
            device_used=device,
        )

    lr = cfg.head_learning_rate if regime == "E1_tete_legere" else cfg.learning_rate
    opt_params = [
        p
        for mod in ([st_model] + ([head] if head is not None else []))
        for p in mod.parameters()
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=cfg.weight_decay)

    best_val_loss = val_loss_0 if val_loss_0 is not None else float("inf")
    best_epoch = 0
    best_scores = val_scores_0
    best_lats = val_lat_0
    best_head_state = _cpu_state_dict(head) if head is not None else None
    best_model_state = _cpu_state_dict(st_model) if head is None else None
    no_improve = 0
    early_stopped = False
    budget_exceeded = False

    rng = random.Random(cfg.random_state + fold_idx * 100)
    t_train_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        if time.perf_counter() >= deadline_ts:
            budget_exceeded = True
            break
        t_ep = time.perf_counter()
        shuffled = list(train_pairs)
        rng.shuffle(shuffled)
        if head is not None:
            st_model.eval()
            head.train()
        else:
            st_model.train()

        batch_losses: list[float] = []
        for start in range(0, len(shuffled), cfg.batch_size):
            batch = shuffled[start : start + cfg.batch_size]
            if len(batch) < 2:
                continue
            qs = [p[0] for p in batch]
            ps = [p[1] for p in batch]
            optimizer.zero_grad()
            q_emb = _encode_batch_st(
                st_model, qs, device=device, head=head, with_grad=(head is None)
            )
            p_emb = _encode_batch_st(
                st_model, ps, device=device, head=head, with_grad=(head is None)
            )
            loss = compute_mnrl_loss(q_emb, p_emb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        tr_loss = round(float(np.mean(batch_losses)), 4) if batch_losses else None
        val_loss = _evaluate_pair_loss(st_model, val_pairs, device, cfg.batch_size, head)
        tr_scores, _ = _eval_split(train_idx)
        val_scores, val_lats = _eval_split(val_idx)
        tr_s = round(100.0 * float(np.mean([v[0] for v in tr_scores.values()])), 1) if tr_scores else 0.0
        av_s, av_r, gl_s = _summarize_split(val_scores, val_idx)

        improved = val_loss is not None and val_loss < (best_val_loss - 1e-4)
        if improved:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_scores = val_scores
            best_lats = val_lats
            no_improve = 0
            if head is not None:
                best_head_state = _cpu_state_dict(head)
            else:
                best_model_state = _cpu_state_dict(st_model)
        else:
            no_improve += 1

        if cfg.save_checkpoints:
            ckpt_dir = cfg.checkpoints_dir / regime / f"fold_{fold_idx}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            state_to_save = head.state_dict() if head is not None else st_model.state_dict()
            torch.save(state_to_save, ckpt_dir / f"epoch_{epoch}.pt")

        history.append(
            EpochMetrics(
                regime=regime,
                fold=fold_idx,
                epoch=epoch,
                train_loss=tr_loss,
                val_loss=val_loss,
                train_succes5=tr_s,
                val_succes5_aveugle=av_s,
                val_rappel5_aveugle=av_r,
                val_succes5_global=gl_s,
                epoch_time_s=round(time.perf_counter() - t_ep, 2),
                is_best=improved,
            )
        )
        if no_improve >= cfg.patience:
            early_stopped = True
            break

    # Restauration du meilleur point de reprise sur disque si demandé
    if cfg.save_checkpoints and best_epoch > 0:
        best_dir = cfg.checkpoints_dir / regime / f"fold_{fold_idx}"
        best_dir.mkdir(parents=True, exist_ok=True)
        best_state = best_head_state if head is not None else best_model_state
        if best_state is not None:
            torch.save(best_state, best_dir / "best.pt")

    del optimizer, best_head_state, best_model_state, st_model, head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return FoldRunOutput(
        epoch_history=history,
        oof_scores=best_scores,
        latencies_ms=best_lats,
        train_time_s=round(time.perf_counter() - t_train_start, 2),
        best_epoch=best_epoch,
        trainable_params=trainable_params,
        total_params=total_params,
        early_stopped=early_stopped,
        budget_exceeded=budget_exceeded,
        device_used=device,
    )


def compute_stratified_breakdown(
    scores_by_idx: Mapping[int, tuple[float, float]],
    items: Sequence[Any],
) -> dict[str, Any]:
    """Ventile Succès@5 et Rappel@5 sur aveugle par type_question et registre."""
    breakdown: dict[str, dict[str, dict[str, Any]]] = {"type_question": {}, "registre": {}}
    for field_name in ("type_question", "registre"):
        buckets: dict[str, list[tuple[float, float]]] = {}
        for idx, (s5, r5) in sorted(scores_by_idx.items()):
            it = items[idx]
            if read_field(it, "statut_champ") != "dans_le_champ" or read_field(it, "origine") != "aveugle":
                continue
            key = str(read_field(it, field_name) or "non_renseigne")
            buckets.setdefault(key, []).append((s5, r5))
        for key, vals in sorted(buckets.items()):
            breakdown[field_name][key] = {
                "n": len(vals),
                "succes5": round(100.0 * float(np.mean([v[0] for v in vals])), 1),
                "rappel5": round(100.0 * float(np.mean([v[1] for v in vals])), 1),
            }
    return breakdown


def _compute_bm25_reference_scores(articles: Sequence[Any], val_items: Sequence[Any], top_k: int) -> dict[int, tuple[float, float]]:
    cfg = RepresentationConfig(
        include_metadata=True, remove_stop=True, use_stemming=True, normalize_numbers=True
    )
    bm25 = BM25Retriever("BM25 enrichi", rep_config=cfg, k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
    bm25.index(articles)
    return compute_all_item_scores(bm25, val_items, top_k=top_k)


def _load_e5_large_reference(benchmark_json_path: Path) -> float | None:
    if not benchmark_json_path.exists():
        return None
    try:
        payload = json.loads(benchmark_json_path.read_text(encoding="utf-8"))
        for row in payload.get("results", []):
            if row.get("system_id") == "emb_e5_large":
                return float(row["succes5_aveugle"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _lookup_model_metadata(model_id: str) -> tuple[str, bool, float]:
    for card in MODEL_CARDS.values():
        if card.model_id == model_id:
            return card.licence, card.usage_commercial, card.taille_go_reference
    return "À vérifier", True, 0.5


def plot_learning_curves(epoch_history: Sequence[EpochMetrics], output_path: Path) -> Path:
    """Trace les courbes perte (train vs val) et Succès@5 (train vs val) par époque."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)

    e0_vals = [m.val_succes5_aveugle for m in epoch_history if m.regime == "E0_gele" and m.epoch == 0]
    if e0_vals:
        e0_mean = float(np.mean(e0_vals))
        ax_acc.axhline(e0_mean, color="#475569", linestyle="--", linewidth=1.4, label=f"E0 gelé ({e0_mean:.1f} %)")

    colors = {
        "E1_tete_legere": "#0284c7",
        "E2_partiel": "#d97706",
        "E3_complet": "#dc2626",
    }
    for regime in ("E1_tete_legere", "E2_partiel", "E3_complet"):
        rows = [m for m in epoch_history if m.regime == regime]
        if not rows:
            continue
        color = colors[regime]
        epochs = sorted({m.epoch for m in rows})

        tr_loss_ep = [ep for ep in epochs if any(m.epoch == ep and m.train_loss is not None for m in rows)]
        tr_loss_mean = [float(np.mean([m.train_loss for m in rows if m.epoch == ep and m.train_loss is not None])) for ep in tr_loss_ep]
        va_loss_ep = [ep for ep in epochs if any(m.epoch == ep and m.val_loss is not None for m in rows)]
        va_loss_mean = [float(np.mean([m.val_loss for m in rows if m.epoch == ep and m.val_loss is not None])) for ep in va_loss_ep]

        if tr_loss_ep:
            ax_loss.plot(tr_loss_ep, tr_loss_mean, color=color, linestyle=":", marker="o", markersize=4, label=f"{regime} train")
        if va_loss_ep:
            ax_loss.plot(va_loss_ep, va_loss_mean, color=color, linestyle="-", marker="s", markersize=4, label=f"{regime} val")

        tr_s_mean = [float(np.mean([m.train_succes5 for m in rows if m.epoch == ep])) for ep in epochs]
        va_s_mean = [float(np.mean([m.val_succes5_aveugle for m in rows if m.epoch == ep])) for ep in epochs]
        ax_acc.plot(epochs, tr_s_mean, color=color, linestyle=":", marker="o", markersize=4, label=f"{regime} train")
        ax_acc.plot(epochs, va_s_mean, color=color, linestyle="-", marker="s", markersize=4, label=f"{regime} val (aveugle)")

    ax_loss.set_title("Surveillance du surapprentissage : perte MNRL")
    ax_loss.set_xlabel("Époque")
    ax_loss.set_ylabel("Perte moyenne (5 plis)")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(fontsize=8)

    ax_acc.set_title("Généralisation : Succès@5 train vs validation")
    ax_acc.set_xlabel("Époque")
    ax_acc.set_ylabel("Succès@5 (%)")
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(alpha=0.25)
    ax_acc.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_affinage_csv(summaries: Sequence[RegimeSummary]) -> str:
    """Sérialise le bilan des régimes en CSV UTF-8 (sans le dict imbriqué)."""
    if not summaries:
        return ""
    rows = []
    for s in summaries:
        d = asdict(s)
        d.pop("stratified_breakdown", None)
        rows.append(d)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _format_ci_line(val: float | None, lo: float | None, hi: float | None, gain: bool | None, loss: bool | None) -> str:
    if val is None or lo is None or hi is None:
        return "Référence" if val is None else "N/A"
    tag = " (gain établi)" if gain else (" (perte établie)" if loss else " (non établi)")
    return f"{val:+.1f} pts [{lo:+.1f} ; {hi:+.1f}]{tag}"


def _build_scientific_interpretation(summaries: Sequence[RegimeSummary]) -> list[str]:
    by_id = {s.regime: s for s in summaries}
    e0 = by_id.get("E0_gele")
    tuned = [s for s in summaries if s.regime != "E0_gele"]
    if not e0 or not tuned:
        return ["Données insuffisantes pour conclure entre extracteur gelé et affinage."]

    best_tuned = max(tuned, key=lambda s: s.succes5_aveugle)
    lines: list[str] = []
    if best_tuned.gain_vs_e0_etabli:
        lines.append(
            f"- **Gain statistiquement établi sur le modèle léger** : `{best_tuned.regime}` atteint "
            f"{best_tuned.succes5_aveugle:.1f} % contre {e0.succes5_aveugle:.1f} % pour `E0_gele` "
            f"({_format_ci_line(best_tuned.delta_vs_e0_s5, best_tuned.ic95_delta_e0_s5_bas, best_tuned.ic95_delta_e0_s5_haut, best_tuned.gain_vs_e0_etabli, best_tuned.perte_vs_e0_etablie)})."
        )
    elif best_tuned.perte_vs_e0_etablie:
        lines.append(
            f"- **Dégradation mesurée après affinage** : même le meilleur régime affiné (`{best_tuned.regime}`) "
            f"perd du terrain face à `E0_gele` ({best_tuned.succes5_aveugle:.1f} % vs {e0.succes5_aveugle:.1f} %)."
        )
    else:
        lines.append(
            f"- **Absence de gain statistiquement établi face à l'extracteur gelé** : le meilleur régime affiné "
            f"(`{best_tuned.regime}`, {best_tuned.succes5_aveugle:.1f} %) reste dans la marge d'incertitude de `E0_gele` "
            f"({e0.succes5_aveugle:.1f} %, écart {best_tuned.delta_vs_e0_s5:+.1f} pts "
            f"[{best_tuned.ic95_delta_e0_s5_bas:+.1f} ; {best_tuned.ic95_delta_e0_s5_haut:+.1f}])."
        )

    if best_tuned.delta_vs_e5_large_s5 is not None:
        lines.append(
            f"- **Comparaison face au modèle dense lourd gelé (`multilingual-e5-large`)** : "
            f"écart de {best_tuned.delta_vs_e5_large_s5:+.1f} pts sur `Succès@5 aveugle`."
        )
    lines.append(
        "- **Arbitrage coût / performance (Séance 7, section 7)** : tout gain éventuel doit être mis en balance "
        "avec le coût d'entraînement, le risque de mémorisation sur ~112 questions par pli et la disponibilité du matériel."
    )
    return lines


def render_affinage_markdown(
    summaries: Sequence[RegimeSummary],
    epoch_history: Sequence[EpochMetrics],
    metadata: Mapping[str, Any],
) -> str:
    """Génère le rapport Markdown de l'expérience de transfert progressif."""
    lines: list[str] = [
        "# Expérience de transfert progressif : extracteur gelé vs affinage (Tâche A3)",
        "",
        f"- **Modèle léger évalué** : `{metadata['model_id']}` (licence `{metadata['licence']}`, usage commercial : {'Oui' if metadata['usage_commercial'] else 'Non'}).",
        f"- **Jeu évalué** : `validation.json` uniquement ({metadata['n_in_scope']} `dans_le_champ`, {metadata['n_aveugle']} `aveugle`, 441 articles ; zéro accès à `test.json`).",
        f"- **Protocole** : {metadata['n_splits']} plis `StratifiedGroupKFold` (graine `{metadata['random_state']}`), bootstrap apparié par famille ({metadata['bootstrap_iterations']} tirages), perte `MultipleNegativesRankingLoss`, arrêt précoce (patience {metadata['patience']}).",
        f"- **Matériel** : {metadata['hardware']}.",
        "",
        "## 1. Comparaison hors-pli des 4 régimes",
        "",
        "| Régime | Params entraînables | Époque méd. | Succès@5 aveugle (IC 95 %) | Rappel@5 aveugle (IC 95 %) | Écart vs E0 gelé (IC 95 %) | Écart vs BM25 enrichi (IC 95 %) | Temps entraîn. | Latence moy / P95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        e0_col = "Référence" if s.regime == "E0_gele" else _format_ci_line(
            s.delta_vs_e0_s5, s.ic95_delta_e0_s5_bas, s.ic95_delta_e0_s5_haut, s.gain_vs_e0_etabli, s.perte_vs_e0_etablie
        )
        bm25_col = _format_ci_line(
            s.delta_vs_bm25_s5, s.ic95_delta_bm25_s5_bas, s.ic95_delta_bm25_s5_haut, s.gain_vs_bm25_etabli, None
        )
        lines.append(
            f"| {s.label} | {s.trainable_params:,} ({s.trainable_pct:.1f} %) | {s.best_epoch_median:.1f} "
            f"| {s.succes5_aveugle:.1f} % [{s.ic95_succes5_aveugle_bas:.1f} ; {s.ic95_succes5_aveugle_haut:.1f}] "
            f"| {s.rappel5_aveugle:.1f} % [{s.ic95_rappel5_aveugle_bas:.1f} ; {s.ic95_rappel5_aveugle_haut:.1f}] "
            f"| {e0_col} | {bm25_col} | {s.temps_entrainement_s:.1f} s | {s.latence_moy_ms:.1f} / {s.latence_p95_ms:.1f} ms |"
        )

    lines.extend(["", "## 2. Surveillance du surapprentissage (courbe moyenne par époque)", ""])
    lines.extend(
        [
            "| Régime | Époque | Perte train moy | Perte val moy | Succès@5 train | Succès@5 val (aveugle) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        rows = [m for m in epoch_history if m.regime == s.regime]
        for ep in sorted({m.epoch for m in rows}):
            ep_rows = [m for m in rows if m.epoch == ep]
            tr_l = [m.train_loss for m in ep_rows if m.train_loss is not None]
            va_l = [m.val_loss for m in ep_rows if m.val_loss is not None]
            tr_l_str = f"{np.mean(tr_l):.4f}" if tr_l else "—"
            va_l_str = f"{np.mean(va_l):.4f}" if va_l else "—"
            tr_s = float(np.mean([m.train_succes5 for m in ep_rows]))
            va_s = float(np.mean([m.val_succes5_aveugle for m in ep_rows]))
            lines.append(f"| {s.regime} | {ep} | {tr_l_str} | {va_l_str} | {tr_s:.1f} % | {va_s:.1f} % |")

    lines.extend(["", "## 3. Lecture scientifique et conclusion", ""])
    lines.extend(_build_scientific_interpretation(summaries))
    lines.append("")
    return "\n".join(lines)


def run_affinage_experiment(
    config: AffinageConfig | None = None,
    fold_runner: FoldRunnerFn | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Orchestre l'expérience E0–E3 sur les 5 plis J4 et exporte JSON, CSV, MD et PNG."""
    cfg = config or AffinageConfig()
    validate_affinage_config(cfg)
    set_global_seed(cfg.random_state)

    articles = load_articles_dto(cfg.corpus_path)
    val_items = load_validation_questions_dto(cfg.validation_path)
    folds = get_validation_folds(val_items, n_splits=cfg.n_splits, random_state=cfg.random_state)
    for train_idx, val_idx in folds:
        verify_no_family_leakage(val_items, train_idx, val_idx)

    runner = fold_runner or _run_torch_fold
    deadline_ts = time.perf_counter() + float(cfg.max_duration_seconds)
    bm25_scores = _compute_bm25_reference_scores(articles, val_items, top_k=cfg.top_k)
    e5_large_s5 = _load_e5_large_reference(cfg.benchmark_json_path)
    licence, usage_commercial, size_go = _lookup_model_metadata(cfg.model_id)

    n_aveugle = sum(
        1 for it in val_items if read_field(it, "statut_champ") == "dans_le_champ" and read_field(it, "origine") == "aveugle"
    )
    n_in_scope = sum(1 for it in val_items if read_field(it, "statut_champ") == "dans_le_champ")

    all_epoch_history: list[EpochMetrics] = []
    oof_scores_by_regime: dict[str, dict[int, tuple[float, float]]] = {}
    summaries: list[RegimeSummary] = []

    for regime in cfg.regimes:
        oof_scores: dict[int, tuple[float, float]] = {}
        all_lats: list[float] = []
        best_epochs: list[int] = []
        total_train_s = 0.0
        early_stopped_any = False
        budget_exceeded_any = False
        trainable_params = 0
        total_params = 0
        device_used = "cpu"

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            out = runner(regime, fold_idx, train_idx, val_idx, articles, val_items, cfg, deadline_ts)
            all_epoch_history.extend(out.epoch_history)
            oof_scores.update(out.oof_scores)
            all_lats.extend(out.latencies_ms)
            best_epochs.append(out.best_epoch)
            total_train_s += out.train_time_s
            early_stopped_any = early_stopped_any or out.early_stopped
            budget_exceeded_any = budget_exceeded_any or out.budget_exceeded
            trainable_params = out.trainable_params
            total_params = out.total_params
            device_used = out.device_used

        oof_scores_by_regime[regime] = oof_scores
        s5_m, s5_lo, s5_hi = bootstrap_metric_ci(
            oof_scores, val_items, 0, cfg.bootstrap_iterations, cfg.random_state
        )
        r5_m, r5_lo, r5_hi = bootstrap_metric_ci(
            oof_scores, val_items, 1, cfg.bootstrap_iterations, cfg.random_state
        )
        glob_s5 = round(100.0 * float(np.mean([v[0] for v in oof_scores.values()])), 1) if oof_scores else 0.0
        glob_r5 = round(100.0 * float(np.mean([v[1] for v in oof_scores.values()])), 1) if oof_scores else 0.0

        e0_scores = oof_scores_by_regime.get("E0_gele")
        if e0_scores and regime != "E0_gele":
            d_e0 = bootstrap_paired_delta(
                oof_scores, e0_scores, val_items, 0, cfg.bootstrap_iterations, cfg.random_state
            )
        else:
            d_e0 = {"ecart_pts": None, "ic95_bas": None, "ic95_haut": None, "gain_etabli": None, "perte_etablie": None}

        d_bm25 = bootstrap_paired_delta(
            oof_scores, bm25_scores, val_items, 0, cfg.bootstrap_iterations, cfg.random_state
        )
        lat_arr = np.asarray(all_lats, dtype=float) if all_lats else np.zeros(1, dtype=float)
        trainable_pct = round(100.0 * trainable_params / max(1, total_params), 2)

        summaries.append(
            RegimeSummary(
                regime=regime,
                label=REGIME_LABELS[regime],
                model_id=cfg.model_id,
                licence=licence,
                usage_commercial=usage_commercial,
                taille_go_reference=size_go,
                trainable_params=trainable_params,
                total_params=total_params,
                trainable_pct=trainable_pct,
                best_epoch_median=float(np.median(best_epochs)) if best_epochs else 0.0,
                n_folds_completed=len(folds),
                n_aveugle=n_aveugle,
                n_global=n_in_scope,
                succes5_aveugle=s5_m,
                ic95_succes5_aveugle_bas=s5_lo,
                ic95_succes5_aveugle_haut=s5_hi,
                rappel5_aveugle=r5_m,
                ic95_rappel5_aveugle_bas=r5_lo,
                ic95_rappel5_aveugle_haut=r5_hi,
                succes5_global=glob_s5,
                rappel5_global=glob_r5,
                delta_vs_e0_s5=d_e0["ecart_pts"],
                ic95_delta_e0_s5_bas=d_e0["ic95_bas"],
                ic95_delta_e0_s5_haut=d_e0["ic95_haut"],
                gain_vs_e0_etabli=d_e0["gain_etabli"],
                perte_vs_e0_etablie=d_e0["perte_etablie"],
                delta_vs_bm25_s5=d_bm25["ecart_pts"],
                ic95_delta_bm25_s5_bas=d_bm25["ic95_bas"],
                ic95_delta_bm25_s5_haut=d_bm25["ic95_haut"],
                gain_vs_bm25_etabli=d_bm25["gain_etabli"],
                delta_vs_e5_large_s5=round(s5_m - e5_large_s5, 1) if e5_large_s5 is not None else None,
                temps_entrainement_s=round(total_train_s, 2),
                latence_moy_ms=round(float(lat_arr.mean()), 2),
                latence_p95_ms=round(float(np.percentile(lat_arr, 95)), 2),
                arret_precoce_declenche=early_stopped_any,
                budget_depasse=budget_exceeded_any,
                device_actif=device_used,
                stratified_breakdown=compute_stratified_breakdown(oof_scores, val_items),
            )
        )

    hardware_desc = f"{platform.system()} {platform.machine()} ({summaries[-1].device_actif if summaries else 'cpu'})"
    metadata: dict[str, Any] = {
        "model_id": cfg.model_id,
        "licence": licence,
        "usage_commercial": usage_commercial,
        "taille_go_reference": size_go,
        "n_articles": len(articles),
        "n_validation_total": len(val_items),
        "n_in_scope": n_in_scope,
        "n_aveugle": n_aveugle,
        "n_splits": cfg.n_splits,
        "top_k": cfg.top_k,
        "epochs_max": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "head_learning_rate": cfg.head_learning_rate,
        "patience": cfg.patience,
        "random_state": cfg.random_state,
        "bootstrap_iterations": cfg.bootstrap_iterations,
        "hardware": hardware_desc,
        "e5_large_succes5_aveugle_ref": e5_large_s5,
    }
    payload = {
        "metadata": metadata,
        "summaries": [asdict(s) for s in summaries],
        "epoch_history": [asdict(m) for m in all_epoch_history],
    }

    if write_outputs:
        atomic_write_text(cfg.output_csv_path, render_affinage_csv(summaries))
        atomic_write_text(cfg.output_json_path, json.dumps(payload, ensure_ascii=False, indent=2))
        atomic_write_text(cfg.output_md_path, render_affinage_markdown(summaries, all_epoch_history, metadata))
        plot_learning_curves(all_epoch_history, cfg.output_fig_path)

    return payload


__all__ = [
    "ALL_REGIMES",
    "AffinageConfig",
    "EpochMetrics",
    "FoldRunOutput",
    "FoldRunnerFn",
    "REGIME_LABELS",
    "RegimeSummary",
    "ResidualProjectionHead",
    "build_training_pairs",
    "compute_mnrl_loss",
    "compute_stratified_breakdown",
    "configure_trainable_parameters",
    "evaluate_encoder_on_split",
    "format_e5_prefixes",
    "plot_learning_curves",
    "render_affinage_csv",
    "render_affinage_markdown",
    "run_affinage_experiment",
    "set_global_seed",
    "validate_affinage_config",
    "verify_no_family_leakage",
]
