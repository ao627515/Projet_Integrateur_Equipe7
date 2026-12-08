"""Persistance sûre sans pickle (.npz + JSON) et scoreur Stage 1 portable."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.app.config import FeatureSchema
from src.common.io import atomic_write_text
from src.common.paths import DEFAULT_STAGE1_MODEL_PATH
from src.retrieval.refusal_benchmark import _distribution_stats, decide_prob_action
from src.retrieval.selected_pipeline import (
    Stage1RefusalDecision,
    extract_stage1_refusal_features,
)

FEATURE_NAMES_BY_SCHEMA: dict[FeatureSchema, tuple[str, ...]] = {
    "2_signals_bm25_only": ("b_s1", "b_z1"),
    "3_signals_hybrid_only": ("d_s1", "d_z1", "b_z1"),
    "6_signals_with_reranker": ("d_s1", "d_z1", "b_z1", "c_l1", "c_l1_minus_l2", "c_lm5"),
}


def extract_profile_stage1_features(
    feature_schema: FeatureSchema,
    *,
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray | None = None,
    rerank_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Extrait le vecteur de signaux adapté au schéma du profil actif."""
    if feature_schema == "6_signals_with_reranker":
        if dense_scores is None or rerank_scores is None:
            raise ValueError(
                "Le schéma '6_signals_with_reranker' exige dense_scores et rerank_scores."
            )
        return extract_stage1_refusal_features(dense_scores, bm25_scores, rerank_scores)

    b_s1, _, _, _, _, b_z1 = _distribution_stats(bm25_scores)
    if feature_schema == "2_signals_bm25_only":
        return np.asarray([b_s1, b_z1], dtype=float)

    if feature_schema == "3_signals_hybrid_only":
        if dense_scores is None:
            raise ValueError("Le schéma '3_signals_hybrid_only' exige dense_scores.")
        d_s1, _, _, _, _, d_z1 = _distribution_stats(dense_scores)
        return np.asarray([d_s1, d_z1, b_z1], dtype=float)

    raise ValueError(f"Schéma de signaux non supporté : {feature_schema}")


@dataclass(frozen=True, slots=True)
class ArticlesIndexArtifact:
    """Index dense pré-calculé des articles chargé depuis un fichier .npz sans pickle."""

    art_nums: tuple[int, ...]
    doc_matrix: np.ndarray
    embedding_model: str
    corpus_sha256: str


def save_articles_index(
    path: Path,
    *,
    art_nums: Sequence[int],
    doc_matrix: np.ndarray,
    embedding_model: str,
    corpus_sha256: str,
) -> None:
    """Sauvegarde atomiquement les embeddings des articles dans une archive .npz compressée."""
    target = Path(path)
    matrix = np.asarray(doc_matrix, dtype=np.float32)
    nums = np.asarray([int(n) for n in art_nums], dtype=np.int32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or len(nums) != matrix.shape[0]:
        raise ValueError("Impossible de sauvegarder un index d'articles vide ou incohérent.")

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp.npz", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(
                f,
                art_nums=nums,
                doc_matrix=matrix,
                embedding_model=np.asarray(str(embedding_model)),
                corpus_sha256=np.asarray(str(corpus_sha256)),
            )
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load_articles_index(path: Path) -> ArticlesIndexArtifact:
    """Charge l'archive .npz des articles avec allow_pickle=False."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Index vectoriel introuvable : {src}. Lancez 'python -m src.app.build_index'."
        )
    with np.load(src, allow_pickle=False) as data:
        art_nums = tuple(int(v) for v in data["art_nums"].tolist())
        doc_matrix = np.array(data["doc_matrix"], dtype=np.float32, copy=True)
        embedding_model = str(data["embedding_model"].item())
        corpus_sha256 = str(data["corpus_sha256"].item())
    return ArticlesIndexArtifact(
        art_nums=art_nums,
        doc_matrix=doc_matrix,
        embedding_model=embedding_model,
        corpus_sha256=corpus_sha256,
    )


@dataclass(frozen=True, slots=True)
class JsonStage1Scorer:
    """Classifieur Stage 1 sérialisé en JSON pur (StandardScaler + LogisticRegression)."""

    feature_schema: FeatureSchema
    scaler_mean: tuple[float, ...]
    scaler_scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    tau_doute: float
    tau_refus: float
    max_false_refusal_rate: float
    c_reg: float
    profile_name: str
    corpus_sha256: str
    validation_sha256: str

    def __post_init__(self) -> None:
        expected = len(FEATURE_NAMES_BY_SCHEMA[self.feature_schema])
        for label, vec in (
            ("scaler_mean", self.scaler_mean),
            ("scaler_scale", self.scaler_scale),
            ("coef", self.coef),
        ):
            if len(vec) != expected:
                raise ValueError(
                    f"Dimension invalide pour {label} : {len(vec)} au lieu de {expected} "
                    f"(schéma {self.feature_schema})."
                )
        if any(float(s) <= 0.0 for s in self.scaler_scale):
            raise ValueError("scaler_scale doit contenir des valeurs strictement positives.")

    @classmethod
    def from_sklearn_pipeline(
        cls,
        pipeline: Any,
        *,
        feature_schema: FeatureSchema,
        tau_doute: float,
        tau_refus: float,
        max_false_refusal_rate: float,
        c_reg: float,
        profile_name: str,
        corpus_sha256: str,
        validation_sha256: str,
    ) -> JsonStage1Scorer:
        """Extrait exactement les poids du Pipeline sklearn sans utiliser pickle."""
        scaler = pipeline.named_steps["scaler"]
        clf = pipeline.named_steps["clf"]
        scale_raw = np.where(np.asarray(scaler.scale_, dtype=np.float64) == 0.0, 1.0, scaler.scale_)
        return cls(
            feature_schema=feature_schema,
            scaler_mean=tuple(float(v) for v in np.asarray(scaler.mean_, dtype=np.float64)),
            scaler_scale=tuple(float(v) for v in scale_raw),
            coef=tuple(float(v) for v in np.asarray(clf.coef_[0], dtype=np.float64)),
            intercept=float(np.asarray(clf.intercept_, dtype=np.float64)[0]),
            tau_doute=float(tau_doute),
            tau_refus=float(tau_refus),
            max_false_refusal_rate=float(max_false_refusal_rate),
            c_reg=float(c_reg),
            profile_name=str(profile_name),
            corpus_sha256=str(corpus_sha256),
            validation_sha256=str(validation_sha256),
        )

    def predict_proba(self, features: Sequence[float] | np.ndarray) -> float:
        """Calcule P(hors_champ) en float64 à parité numérique avec sklearn."""
        vec = np.asarray(features, dtype=np.float64)
        mean = np.asarray(self.scaler_mean, dtype=np.float64)
        scale = np.asarray(self.scaler_scale, dtype=np.float64)
        coef = np.asarray(self.coef, dtype=np.float64)
        if vec.shape != mean.shape:
            raise ValueError(
                f"Vecteur de signaux de taille {vec.shape} incompatible avec {mean.shape}."
            )
        z = (vec - mean) / scale
        logit = float(np.dot(coef, z) + self.intercept)
        if logit >= 0.0:
            prob = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_l = math.exp(logit)
            prob = exp_l / (1.0 + exp_l)
        return float(min(1.0, max(0.0, prob)))

    def decide(self, features: Sequence[float] | np.ndarray) -> Stage1RefusalDecision:
        """Applique les seuils calibrés (tau_doute, tau_refus) aux signaux extraits."""
        feats_tuple = tuple(float(v) for v in np.asarray(features, dtype=np.float64))
        prob = self.predict_proba(feats_tuple)
        action = decide_prob_action(prob, self.tau_doute, self.tau_refus)
        return Stage1RefusalDecision(
            action=action,  # type: ignore[arg-type]
            prob_hors_champ=prob,
            tau_doute=self.tau_doute,
            tau_refus=self.tau_refus,
            features=feats_tuple,
        )

    def to_dict(self) -> dict[str, Any]:
        """Sérialise le modèle Stage 1 en dictionnaire JSON explicite."""
        return {
            "format_version": 1,
            "feature_schema": self.feature_schema,
            "feature_names": list(FEATURE_NAMES_BY_SCHEMA[self.feature_schema]),
            "scaler_mean": list(self.scaler_mean),
            "scaler_scale": list(self.scaler_scale),
            "coef": list(self.coef),
            "intercept": self.intercept,
            "tau_doute": self.tau_doute,
            "tau_refus": self.tau_refus,
            "max_false_refusal_rate": self.max_false_refusal_rate,
            "c_reg": self.c_reg,
            "profile_name": self.profile_name,
            "corpus_sha256": self.corpus_sha256,
            "validation_sha256": self.validation_sha256,
        }

    def save(self, path: Path) -> None:
        """Écrit stage1_refusal.json de manière atomique."""
        atomic_write_text(
            Path(path),
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )

    @classmethod
    def load(cls, path: Path) -> JsonStage1Scorer:
        """Charge et valide stage1_refusal.json."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(
                f"Modèle Stage 1 introuvable : {src}. Lancez 'python -m src.app.build_index'."
            )
        payload = json.loads(src.read_text(encoding="utf-8"))
        return cls(
            feature_schema=payload["feature_schema"],
            scaler_mean=tuple(float(v) for v in payload["scaler_mean"]),
            scaler_scale=tuple(float(v) for v in payload["scaler_scale"]),
            coef=tuple(float(v) for v in payload["coef"]),
            intercept=float(payload["intercept"]),
            tau_doute=float(payload["tau_doute"]),
            tau_refus=float(payload["tau_refus"]),
            max_false_refusal_rate=float(payload["max_false_refusal_rate"]),
            c_reg=float(payload["c_reg"]),
            profile_name=str(payload["profile_name"]),
            corpus_sha256=str(payload["corpus_sha256"]),
            validation_sha256=str(payload["validation_sha256"]),
        )


def save_model_card(path: Path, card: Mapping[str, Any]) -> None:
    """Écrit la fiche descriptive models/fiche_modele.json de façon atomique."""
    atomic_write_text(
        Path(path),
        json.dumps(dict(card), ensure_ascii=False, indent=2) + "\n",
    )


def load_model_card(path: Path) -> dict[str, Any]:
    """Charge models/fiche_modele.json."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Fiche modèle introuvable : {src}. Lancez 'python -m src.app.build_index'."
        )
    return dict(json.loads(src.read_text(encoding="utf-8")))


def explain_stage1_model(model_path: Path = DEFAULT_STAGE1_MODEL_PATH) -> dict[str, Any]:
    """Expose les poids standardisés de Stage1RefusalFilter pour l'analyse d'explicabilité."""
    scorer = JsonStage1Scorer.load(Path(model_path))
    names = FEATURE_NAMES_BY_SCHEMA[scorer.feature_schema]
    abs_coefs = [abs(float(c)) for c in scorer.coef]
    total_abs = sum(abs_coefs)

    signals = []
    for name, coef_val, abs_val in zip(names, scorer.coef, abs_coefs):
        c = float(coef_val)
        signals.append(
            {
                "name": name,
                "coef": round(c, 4),
                "abs_coef": round(abs_val, 4),
                "part_poids_pct": round(100.0 * abs_val / total_abs, 1) if total_abs > 0 else 0.0,
                "effet_sur_prob_hors_champ": "diminue_refus" if c < 0 else "augmente_refus",
            }
        )
    signals.sort(key=lambda item: item["abs_coef"], reverse=True)
    return {
        "profile_name": scorer.profile_name,
        "feature_schema": scorer.feature_schema,
        "intercept": round(float(scorer.intercept), 4),
        "tau_doute": round(float(scorer.tau_doute), 4),
        "tau_refus": round(float(scorer.tau_refus), 4),
        "max_false_refusal_rate": float(scorer.max_false_refusal_rate),
        "signals": signals,
        "note_colinearite": (
            "Les signaux issus du Cross-Encoder (c_lm5, c_l1, c_l1_minus_l2) et des scores "
            "denses (d_s1, d_z1) sont corrélés : leurs poids individuels se partagent un signal "
            "partiellement redondant."
        ),
    }


__all__ = [
    "ArticlesIndexArtifact",
    "FEATURE_NAMES_BY_SCHEMA",
    "JsonStage1Scorer",
    "explain_stage1_model",
    "extract_profile_stage1_features",
    "load_articles_index",
    "load_model_card",
    "save_articles_index",
    "save_model_card",
]
