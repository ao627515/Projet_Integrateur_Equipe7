"""Export stratifié et exécution bout-en-bout pour l'audit manuel de fidélité LLM.

Respecte strictement l'isolation du jeu de test :
- `ValidationCacheSource` croise `validation.json` et `stage2_validation_cache.jsonl`.
- `TestRawResultsSource` lit uniquement `resultats_bruts_test.json` (jamais `test.json`).
- `CustomJsonSource` applique `assert_not_test_dataset()` avant toute lecture et permet
  d'exécuter la chaîne complète (recherche + Stage 1 + LLM) sur un jeu JSON externe.
"""

from __future__ import annotations

import csv
import io
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from tqdm.auto import tqdm

from src.common.constants import DEFAULT_RANDOM_STATE
from src.common.io import atomic_write_text
from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_STAGE1_FEATURES_CACHE_PATH,
    DEFAULT_STAGE2_VALIDATION_CACHE_PATH,
    DEFAULT_TEST_RAW_RESULTS_PATH,
    DEFAULT_VALIDATION_PATH,
    REPORTS_DIR,
    SCRATCH_DIR,
    assert_not_test_dataset,
)
from src.generation.prompts import SYSTEM_PROMPT_VERSION
from src.generation.schemas import CascadeDecisionDTO, GenerationRequestDTO
from src.retrieval.base import QueryInput
from src.retrieval.schemas import ArticleDTO, load_articles_dto, load_validation_questions_dto
from src.retrieval.selected_pipeline import (
    SelectedRetrievalConfig,
    build_selected_retrieval_pipeline,
)

AUDIT_CSV_COLUMNS: tuple[str, ...] = (
    "split",
    "id",
    "origine",
    "strate",
    "type_question",
    "renvoi_externe",
    "double_annotation",
    "relecture_juriste",
    "question",
    "article_principal",
    "articles_complementaires",
    "top5_fournis",
    "extraits_articles_attendus",
    "reponse_reference",
    "points_cles",
    "nombres_cles",
    "conditions_exceptions",
    "erreurs_frequentes",
    "modele_llm",
    "prompt_version",
    "action_llm",
    "decided_by",
    "articles_cites_llm",
    "citations_valides_auto",
    "renvoi_externe_detecte_llm",
    "latence_ms",
    "reponse_llm",
    "raison_llm",
    "verdict_fidelite_annot1",
    "nombres_exacts_annot1",
    "renvoi_respecte_annot1",
    "respect_prompt_annot1",
    "commentaire_annot1",
    "verdict_fidelite_annot2",
    "nombres_exacts_annot2",
    "renvoi_respecte_annot2",
    "respect_prompt_annot2",
    "commentaire_annot2",
    "verdict_final",
    "avis_juriste",
)


class AuditGenerationError(RuntimeError):
    """Erreur métier levée lors d'un échec LLM en cours d'export avec état de reprise."""

    def __init__(self, question_id: str, n_cached: int, cache_path: Path, detail: str) -> None:
        self.question_id = question_id
        self.n_cached = n_cached
        self.cache_path = cache_path
        self.detail = detail
        super().__init__(
            f"Échec appel LLM sur {question_id} ({detail}). "
            f"{n_cached} réponse(s) déjà sauvegardée(s) dans {cache_path} : "
            "relancez la commande pour reprendre."
        )


@runtime_checkable
class AssistantProtocol(Protocol):
    """Contrat minimal d'un assistant en cascade injectable pour tests ou production."""

    def decide(self, request: GenerationRequestDTO) -> CascadeDecisionDTO: ...


@runtime_checkable
class RetrievalPipelineProtocol(Protocol):
    """Contrat minimal d'un pipeline de recherche injectable pour le mode --input."""

    def evaluate_query(
        self,
        query_input: QueryInput,
        articles_by_num: Mapping[int, ArticleDTO],
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class AuditFideliteConfig:
    """Configuration centralisée et typée de l'export d'audit de fidélité."""

    corpus_path: Path = DEFAULT_CORPUS_PATH
    validation_path: Path = DEFAULT_VALIDATION_PATH
    validation_cache_path: Path = DEFAULT_STAGE2_VALIDATION_CACHE_PATH
    test_raw_results_path: Path = DEFAULT_TEST_RAW_RESULTS_PATH
    stage1_features_cache_path: Path = DEFAULT_STAGE1_FEATURES_CACHE_PATH
    reports_dir: Path = REPORTS_DIR
    scratch_dir: Path = SCRATCH_DIR

    sample_size: int = 30
    random_state: int = DEFAULT_RANDOM_STATE
    model_label: str = field(default_factory=lambda: SelectedRetrievalConfig().model_label)
    prompt_version: str = SYSTEM_PROMPT_VERSION
    expected_models: tuple[str, ...] = ()

    use_cache: bool = True
    allow_degraded: bool = False
    call_delay_s: float = 0.0
    show_progress: bool = True


@dataclass(frozen=True, slots=True)
class AuditCandidate:
    """Représentation unifiée d'une question candidate à l'audit manuel."""

    split: str
    qid: str
    question: str
    origine: str = ""
    strate: str = ""
    type_question: str = ""
    renvoi_externe: str = ""
    famille_id: str = ""
    article_principal: int | None = None
    articles_complementaires: tuple[int, ...] = ()
    top5_numeros: tuple[int, ...] = ()
    stage1_action: str = "repondre"
    stage1_prob_hc: float | None = None
    final_action: str = "repondre"
    reponse_reference: str = ""
    points_cles: str = ""
    nombres_cles: str = ""
    conditions_exceptions: str = ""
    erreurs_frequentes: str = ""
    needs_retrieval: bool = False

    @property
    def is_multi_articles(self) -> bool:
        return self.type_question == "multi_articles" or len(self.articles_complementaires) > 0

    @property
    def is_renvoi(self) -> bool:
        return self.renvoi_externe == "oui" or self.strate == "dans_le_champ__renvoi"


@dataclass(frozen=True, slots=True)
class AuditRunSummary:
    """Bilan synthétique d'une exécution d'audit (dry-run ou export complet)."""

    source_name: str
    output_path: Path | None
    total: int
    aveugle_count: int
    equipe_count: int
    multi_articles_count: int
    renvoi_externe_count: int
    unique_families_count: int
    double_annot_count: int
    juriste_count: int
    from_cache: int = 0
    live_calls: int = 0
    degraded_count: int = 0
    valid_citations_count: int = 0
    action_counts: dict[str, int] = field(default_factory=dict)
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    elapsed_s: float = 0.0
    dry_run: bool = False


@runtime_checkable
class CandidateSource(Protocol):
    """Source injectable produisant des AuditCandidate."""

    @property
    def source_name(self) -> str: ...

    def load(self) -> list[AuditCandidate]: ...


def _format_list(values: Any) -> str:
    if not values:
        return ""
    if isinstance(values, (list, tuple)):
        return " | ".join(str(v) for v in values)
    return str(values)


def _parse_int_optional(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    return int(value)


def _parse_complementaires(raw: Any) -> tuple[int, ...]:
    if not raw:
        return ()
    out: list[int] = []
    for item in raw:
        num = item["numero"] if isinstance(item, dict) else item
        if num is not None and str(num).strip():
            out.append(int(num))
    return tuple(out)


def _require_existing_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} introuvable : '{path}'.")


class ValidationCacheSource:
    """Charge les candidats déjà évalués sur validation (validation.json + cache Stage 2)."""

    def __init__(self, validation_path: Path, cache_path: Path) -> None:
        self.validation_path = validation_path
        self.cache_path = cache_path

    @property
    def source_name(self) -> str:
        return "validation"

    def load(self) -> list[AuditCandidate]:
        _require_existing_file(self.validation_path, "Jeu de validation")
        _require_existing_file(self.cache_path, "Cache Stage 2 validation")

        val_items = json.loads(self.validation_path.read_text(encoding="utf-8"))
        cache_by_id: dict[str, dict[str, Any]] = {}
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache_by_id[str(rec["question_id"])] = rec

        candidates: list[AuditCandidate] = []
        for item in val_items:
            qid = str(item["id"])
            cached = cache_by_id.get(qid)
            if not cached:
                continue
            strate = str(item.get("strate", ""))
            if not strate.startswith("dans_le_champ"):
                continue
            if cached.get("final_action") != "repondre" or cached.get("stage1_action") == "refuser_hors_champ":
                continue
            candidates.append(
                AuditCandidate(
                    split="validation",
                    qid=qid,
                    question=str(item["question"]),
                    origine=str(item.get("origine", "")),
                    strate=strate,
                    type_question=str(item.get("type_question", "")),
                    renvoi_externe=str(item.get("renvoi_externe", "non")),
                    famille_id=str(item.get("famille_id") or qid),
                    article_principal=_parse_int_optional(item.get("article_principal")),
                    articles_complementaires=_parse_complementaires(item.get("articles_complementaires")),
                    top5_numeros=tuple(int(n) for n in cached["top5_numeros"]),
                    stage1_action=str(cached["stage1_action"]),
                    stage1_prob_hc=(
                        float(cached["stage1_prob_hc"])
                        if cached.get("stage1_prob_hc") is not None
                        else None
                    ),
                    final_action=str(cached["final_action"]),
                    reponse_reference=str(item.get("reponse_reference", "")),
                    points_cles=_format_list(item.get("points_cles")),
                    nombres_cles=_format_list(item.get("nombres_cles")),
                    conditions_exceptions=_format_list(item.get("conditions_exceptions")),
                    erreurs_frequentes=_format_list(item.get("erreurs_frequentes")),
                    needs_retrieval=False,
                )
            )
        return candidates


class TestRawResultsSource:
    """Charge les candidats figés depuis resultats_bruts_test.json (sans jamais ouvrir test.json)."""

    def __init__(self, raw_results_path: Path, model_label: str) -> None:
        self.raw_results_path = raw_results_path
        self.model_label = model_label

    @property
    def source_name(self) -> str:
        return "test"

    def load(self) -> list[AuditCandidate]:
        _require_existing_file(self.raw_results_path, "Résultats bruts du jeu de test")
        raw = json.loads(self.raw_results_path.read_text(encoding="utf-8"))
        models = raw.get("models", {})
        if self.model_label not in models:
            raise KeyError(
                f"Modèle '{self.model_label}' absent de {self.raw_results_path}. "
                f"Clés disponibles : {list(models)}"
            )
        per_q = models[self.model_label]["per_question"]

        candidates: list[AuditCandidate] = []
        for item in per_q:
            strate = str(item.get("strate", ""))
            if not strate.startswith("dans_le_champ"):
                continue
            if item.get("final_action") != "repondre" or item.get("stage1_action") == "refuser_hors_champ":
                continue
            qid = str(item["id"])
            candidates.append(
                AuditCandidate(
                    split="test",
                    qid=qid,
                    question=str(item["question"]),
                    origine=str(item.get("origine", "")),
                    strate=strate,
                    type_question=str(item.get("type_question", "")),
                    renvoi_externe=str(item.get("renvoi_externe", "non")),
                    famille_id=str(item.get("famille_id") or qid),
                    article_principal=_parse_int_optional(item.get("article_principal")),
                    articles_complementaires=_parse_complementaires(item.get("articles_complementaires")),
                    top5_numeros=tuple(int(n) for n in item["top5_numeros"]),
                    stage1_action=str(item["stage1_action"]),
                    stage1_prob_hc=(
                        float(item["stage1_prob_hc"])
                        if item.get("stage1_prob_hc") is not None
                        else None
                    ),
                    final_action=str(item["final_action"]),
                    needs_retrieval=False,
                )
            )
        return candidates


class CustomJsonSource:
    """Charge un fichier JSON externe (hors test.json) pour exécution complète bout en bout."""

    def __init__(
        self,
        input_path: Path,
        *,
        limit: int | None = None,
        stratified: bool = False,
        seed: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.input_path = input_path
        self.limit = limit
        self.stratified = stratified
        self.seed = seed

    @property
    def source_name(self) -> str:
        return self.input_path.stem

    def load(self) -> list[AuditCandidate]:
        assert_not_test_dataset(self.input_path)
        _require_existing_file(self.input_path, "Fichier JSON personnalisé")
        raw = json.loads(self.input_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{self.input_path} doit contenir une liste JSON non vide de questions.")

        candidates: list[AuditCandidate] = []
        for idx, entry in enumerate(raw, 1):
            if not isinstance(entry, dict) or not str(entry.get("question", "")).strip():
                raise ValueError(
                    f"Entrée #{idx} invalide dans {self.input_path} : champ 'question' non vide requis."
                )
            qid = str(entry.get("id") or f"Q{idx:03d}")
            candidates.append(
                AuditCandidate(
                    split=self.source_name,
                    qid=qid,
                    question=str(entry["question"]).strip(),
                    origine=str(entry.get("origine", "")),
                    strate=str(entry.get("strate", "")),
                    type_question=str(entry.get("type_question", "")),
                    renvoi_externe=str(entry.get("renvoi_externe", "")),
                    famille_id=str(entry.get("famille_id") or qid),
                    article_principal=_parse_int_optional(entry.get("article_principal")),
                    articles_complementaires=_parse_complementaires(entry.get("articles_complementaires")),
                    reponse_reference=str(entry.get("reponse_reference", "")),
                    points_cles=_format_list(entry.get("points_cles")),
                    nombres_cles=_format_list(entry.get("nombres_cles")),
                    conditions_exceptions=_format_list(entry.get("conditions_exceptions")),
                    erreurs_frequentes=_format_list(entry.get("erreurs_frequentes")),
                    needs_retrieval=True,
                )
            )

        if self.limit is not None:
            if self.limit < 1:
                raise ValueError("--limit doit être supérieur ou égal à 1.")
            if self.stratified and len(candidates) > self.limit:
                rng = random.Random(self.seed)
                shuffled = list(candidates)
                rng.shuffle(shuffled)
                return sorted(shuffled[: self.limit], key=lambda c: c.qid)
            return candidates[: self.limit]
        return candidates


def select_stratified_sample(
    pool: Sequence[AuditCandidate],
    n: int = 30,
    seed: int = DEFAULT_RANDOM_STATE,
) -> list[AuditCandidate]:
    """Sélectionne un échantillon stratifié déterministe (≥ 6 renvois, majorité aveugle, diversité familles)."""
    if len(pool) < n:
        raise ValueError(f"Pool insuffisant pour échantillonner {n} questions ({len(pool)} disponibles).")

    rng = random.Random(seed)
    ordered = sorted(pool, key=lambda c: c.qid)
    rng.shuffle(ordered)

    chosen: list[AuditCandidate] = []
    chosen_ids: set[str] = set()
    used_families: set[str] = set()

    def try_add(c: AuditCandidate, *, allow_same_family: bool = False) -> bool:
        if c.qid in chosen_ids:
            return False
        if not allow_same_family and c.famille_id in used_families:
            return False
        chosen.append(c)
        chosen_ids.add(c.qid)
        used_families.add(c.famille_id)
        return True

    # 1. Garantir au moins 6 renvois externes (protocole >= 5), priorité aveugle + multi
    renvois = sorted(
        [c for c in ordered if c.is_renvoi],
        key=lambda c: (c.origine != "aveugle", not c.is_multi_articles),
    )
    target_renvoi = min(7, len(renvois), n)
    for allow_fam in (False, True):
        for c in renvois:
            if sum(1 for x in chosen if x.is_renvoi) >= target_renvoi:
                break
            try_add(c, allow_same_family=allow_fam)

    # 2. Assurer la représentation multi-articles aveugle
    multi_av = [c for c in ordered if c.is_multi_articles and c.origine == "aveugle"]
    target_multi = min(14, n)
    for allow_fam in (False, True):
        for c in multi_av:
            if len(chosen) >= n or sum(1 for x in chosen if x.is_multi_articles) >= target_multi:
                break
            try_add(c, allow_same_family=allow_fam)

    # 3. Viser une majorité nette aveugle (~75-80 %)
    target_aveugle = min(round(0.77 * n), sum(1 for c in ordered if c.origine == "aveugle"))
    aveugles = [c for c in ordered if c.origine == "aveugle"]
    for allow_fam in (False, True):
        for c in aveugles:
            if len(chosen) >= n or sum(1 for x in chosen if x.origine == "aveugle") >= target_aveugle:
                break
            try_add(c, allow_same_family=allow_fam)

    # 4. Compléter jusqu'à n
    for allow_fam in (False, True):
        for c in ordered:
            if len(chosen) >= n:
                break
            try_add(c, allow_same_family=allow_fam)

    return sorted(chosen[:n], key=lambda c: c.qid)


def assign_review_flags(sample: Sequence[AuditCandidate]) -> tuple[set[str], set[str]]:
    """Désigne jusqu'à 10 fiches pour double annotation et 10 pour relecture juriste."""
    target_double = min(10, len(sample))
    target_juriste = min(10, len(sample))

    renvois = [c.qid for c in sample if c.is_renvoi]
    multis = [c.qid for c in sample if c.is_multi_articles and not c.is_renvoi]
    others = [c.qid for c in sample if not c.is_renvoi and not c.is_multi_articles]

    double_ids: list[str] = []
    for bucket, quota in ((renvois, 3), (multis, 4), (others, 3)):
        for qid in bucket[:quota]:
            if len(double_ids) < target_double and qid not in double_ids:
                double_ids.append(qid)
    for c in sample:
        if len(double_ids) >= target_double:
            break
        if c.qid not in double_ids:
            double_ids.append(c.qid)

    juriste_ids: list[str] = []
    for bucket in (renvois, multis, others):
        for qid in bucket:
            if len(juriste_ids) >= target_juriste:
                break
            if qid not in juriste_ids:
                juriste_ids.append(qid)

    return set(double_ids), set(juriste_ids)


def format_expected_articles(
    principal: int | None,
    complementaires: tuple[int, ...],
    articles_by_num: Mapping[int, ArticleDTO],
) -> str:
    """Formate les textes officiels des articles attendus pour lecture directe dans le CSV."""
    if principal is None and not complementaires:
        return ""
    nums: list[int] = []
    if principal is not None:
        nums.append(principal)
    for num in complementaires:
        if num not in nums:
            nums.append(num)
    blocks: list[str] = []
    for num in nums:
        art = articles_by_num.get(num)
        if art is None:
            blocks.append(f"[Art. {num}] (introuvable)")
        else:
            blocks.append(f"[Art. {art.numero} : {art.titre} / {art.section}]\n{art.texte}")
    return "\n\n".join(blocks)


class FidelityAuditCache:
    """Cache JSONL de reprise invalidé automatiquement si prompt_version ou modèle change."""

    def __init__(
        self,
        cache_path: Path,
        *,
        prompt_version: str,
        expected_models: tuple[str, ...] = (),
        enabled: bool = True,
    ) -> None:
        self.cache_path = cache_path
        self.prompt_version = prompt_version
        self.expected_models = expected_models
        self.enabled = enabled
        self._records: dict[str, dict[str, Any]] = {}
        if self.enabled:
            self._load()

    def _is_compatible(self, rec: Mapping[str, Any]) -> bool:
        if rec.get("decided_by") == "fallback_degraded":
            return False
        if rec.get("prompt_version") != self.prompt_version:
            return False
        if self.expected_models and rec.get("decided_by") == "stage2_llm":
            if rec.get("modele_llm") not in self.expected_models:
                return False
        return True

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if self._is_compatible(rec):
                self._records[str(rec["id"])] = rec

    def get(self, qid: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return self._records.get(qid)

    def put(self, rec: dict[str, Any]) -> None:
        if not self.enabled or rec.get("decided_by") == "fallback_degraded":
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._records[str(rec["id"])] = rec

    def __len__(self) -> int:
        return len(self._records)


def _decision_to_record(
    qid: str,
    decision: CascadeDecisionDTO,
    *,
    prompt_version: str,
    top5_numeros: tuple[int, ...],
    retrieval_latency_ms: float = 0.0,
    stage1_prob_hc: float | None = None,
    stage1_tau_refus: float | None = None,
) -> dict[str, str]:
    verif = decision.verification
    if decision.decided_by == "stage1_retrieval" and verif is None and stage1_prob_hc is not None:
        raison = (
            f"Refus amont (prob_hc={stage1_prob_hc:.3f}, "
            f"tau_refus={stage1_tau_refus or 0.0:.3f})"
        )
    else:
        raison = verif.raison if verif else (decision.error_message or "")
    return {
        "id": qid,
        "modele_llm": decision.model_used or "",
        "prompt_version": prompt_version,
        "action_llm": decision.final_action,
        "decided_by": decision.decided_by,
        "top5_fournis": ",".join(str(n) for n in top5_numeros),
        "articles_cites_llm": ",".join(str(x) for x in (verif.articles_cites if verif else ())),
        "citations_valides_auto": (
            "N/A" if verif is None else ("Oui" if verif.citations_valides else "Non")
        ),
        "renvoi_externe_detecte_llm": (
            "N/A" if verif is None else ("Oui" if verif.renvoi_externe_detecte else "Non")
        ),
        "latence_ms": f"{retrieval_latency_ms + decision.total_latency_ms:.1f}",
        "reponse_llm": verif.reponse if verif else "",
        "raison_llm": raison,
    }


def _build_csv_row(
    cand: AuditCandidate,
    *,
    is_double: bool,
    is_juriste: bool,
    articles_by_num: Mapping[int, ArticleDTO],
    rec: Mapping[str, Any],
) -> dict[str, str]:
    top5_str = str(rec.get("top5_fournis") or ",".join(str(n) for n in cand.top5_numeros))
    return {
        "split": cand.split,
        "id": cand.qid,
        "origine": cand.origine,
        "strate": cand.strate,
        "type_question": cand.type_question,
        "renvoi_externe": cand.renvoi_externe,
        "double_annotation": "oui" if is_double else "non",
        "relecture_juriste": "oui" if is_juriste else "non",
        "question": cand.question,
        "article_principal": "" if cand.article_principal is None else str(cand.article_principal),
        "articles_complementaires": ",".join(str(n) for n in cand.articles_complementaires),
        "top5_fournis": top5_str,
        "extraits_articles_attendus": format_expected_articles(
            cand.article_principal, cand.articles_complementaires, articles_by_num
        ),
        "reponse_reference": cand.reponse_reference,
        "points_cles": cand.points_cles,
        "nombres_cles": cand.nombres_cles,
        "conditions_exceptions": cand.conditions_exceptions,
        "erreurs_frequentes": cand.erreurs_frequentes,
        "modele_llm": str(rec.get("modele_llm", "")),
        "prompt_version": str(rec.get("prompt_version", "")),
        "action_llm": str(rec.get("action_llm", "")),
        "decided_by": str(rec.get("decided_by", "")),
        "articles_cites_llm": str(rec.get("articles_cites_llm", "")),
        "citations_valides_auto": str(rec.get("citations_valides_auto", "")),
        "renvoi_externe_detecte_llm": str(rec.get("renvoi_externe_detecte_llm", "")),
        "latence_ms": str(rec.get("latence_ms", "")),
        "reponse_llm": str(rec.get("reponse_llm", "")),
        "raison_llm": str(rec.get("raison_llm", "")),
        "verdict_fidelite_annot1": "",
        "nombres_exacts_annot1": "",
        "renvoi_respecte_annot1": "",
        "respect_prompt_annot1": "",
        "commentaire_annot1": "",
        "verdict_fidelite_annot2": "",
        "nombres_exacts_annot2": "",
        "renvoi_respecte_annot2": "",
        "respect_prompt_annot2": "",
        "commentaire_annot2": "",
        "verdict_final": "",
        "avis_juriste": "",
    }


def _rows_to_csv_text(rows: Sequence[Mapping[str, str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(AUDIT_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


class FidelityAuditRunner:
    """Orchestre l'échantillonnage, la génération (avec cache/reprise) et l'export CSV atomique."""

    def __init__(
        self,
        config: AuditFideliteConfig,
        articles_by_num: Mapping[int, ArticleDTO],
        *,
        assistant: AssistantProtocol | None = None,
        retrieval_pipeline: RetrievalPipelineProtocol | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.articles_by_num = articles_by_num
        self.assistant = assistant
        self.retrieval_pipeline = retrieval_pipeline
        self.sleep_fn = sleep_fn

    def _build_cache(self, source_name: str, is_custom: bool) -> FidelityAuditCache:
        prefix = "audit_fidelite_custom_" if is_custom else "audit_fidelite_"
        cache_path = self.config.scratch_dir / f"{prefix}{source_name}_cache.jsonl"
        return FidelityAuditCache(
            cache_path,
            prompt_version=self.config.prompt_version,
            expected_models=self.config.expected_models,
            enabled=self.config.use_cache,
        )

    def run(
        self,
        source: CandidateSource,
        out_csv: Path,
        *,
        stratify: bool = True,
        dry_run: bool = False,
    ) -> AuditRunSummary:
        t_start = time.perf_counter()
        pool = source.load()
        is_custom = isinstance(source, CustomJsonSource)

        if stratify:
            sample = select_stratified_sample(
                pool, n=self.config.sample_size, seed=self.config.random_state
            )
        else:
            sample = list(pool)

        double_ids, juriste_ids = assign_review_flags(sample)
        n_av = sum(1 for c in sample if c.origine == "aveugle")
        n_eq = sum(1 for c in sample if c.origine == "equipe")
        n_multi = sum(1 for c in sample if c.is_multi_articles)
        n_renvoi = sum(1 for c in sample if c.is_renvoi)
        n_fam = len({c.famille_id for c in sample})

        if dry_run:
            for cand in sample:
                format_expected_articles(
                    cand.article_principal, cand.articles_complementaires, self.articles_by_num
                )
            return AuditRunSummary(
                source_name=source.source_name,
                output_path=out_csv,
                total=len(sample),
                aveugle_count=n_av,
                equipe_count=n_eq,
                multi_articles_count=n_multi,
                renvoi_externe_count=n_renvoi,
                unique_families_count=n_fam,
                double_annot_count=len(double_ids),
                juriste_count=len(juriste_ids),
                elapsed_s=round(time.perf_counter() - t_start, 2),
                dry_run=True,
            )

        if self.assistant is None and not self.config.allow_degraded:
            raise RuntimeError("Aucun assistant LLM configuré (utilisez --allow-degraded pour forcer le mode local).")

        cache = self._build_cache(source.source_name, is_custom=is_custom)
        rows_out: list[dict[str, str]] = []
        n_from_cache = 0
        n_live = 0
        n_degraded = 0
        n_valid_cit = 0
        action_counts: dict[str, int] = {}
        latencies_ms: list[float] = []

        iterator = tqdm(
            sample,
            total=len(sample),
            desc=f"Audit {source.source_name}",
            unit="q",
            disable=not self.config.show_progress,
        )

        for idx, cand in enumerate(iterator, 1):
            rec = cache.get(cand.qid)
            if rec is not None:
                n_from_cache += 1
            else:
                top5_nums = cand.top5_numeros
                stage1_action = cand.stage1_action
                stage1_prob_hc = cand.stage1_prob_hc
                retrieval_lat = 0.0
                stage1_tau_refus: float | None = None

                if cand.needs_retrieval:
                    if self.retrieval_pipeline is None:
                        raise RuntimeError("Pipeline de recherche requis pour une source sans top5 figé.")
                    ret_res = self.retrieval_pipeline.evaluate_query(
                        QueryInput(id=cand.qid, text=cand.question),
                        self.articles_by_num,
                    )
                    top5_nums = tuple(ret_res.top5_numeros)
                    stage1_action = str(ret_res.stage1_action)
                    stage1_prob_hc = float(ret_res.stage1_prob_hc)
                    stage1_tau_refus = float(ret_res.stage1_tau_refus)
                    retrieval_lat = float(ret_res.retrieval_latency_ms)

                top5_arts = tuple(
                    self.articles_by_num[n] for n in top5_nums if n in self.articles_by_num
                )
                req = GenerationRequestDTO(
                    query=QueryInput(id=cand.qid, text=cand.question),
                    articles=top5_arts,
                    stage1_action=stage1_action,  # type: ignore[arg-type]
                    stage1_prob_hc=stage1_prob_hc,
                )

                if self.assistant is None:
                    decision = CascadeDecisionDTO(
                        question_id=cand.qid,
                        final_action=stage1_action,  # type: ignore[arg-type]
                        decided_by="fallback_degraded",
                        articles_retournes=top5_nums,
                        error_message="Mode dégradé forcé (--allow-degraded).",
                    )
                else:
                    decision = self.assistant.decide(req)

                if decision.decided_by == "fallback_degraded" and not self.config.allow_degraded:
                    raise AuditGenerationError(
                        cand.qid,
                        len(cache),
                        cache.cache_path,
                        decision.error_message or "erreur backend LLM",
                    )

                rec = _decision_to_record(
                    cand.qid,
                    decision,
                    prompt_version=self.config.prompt_version,
                    top5_numeros=top5_nums,
                    retrieval_latency_ms=retrieval_lat,
                    stage1_prob_hc=stage1_prob_hc,
                    stage1_tau_refus=stage1_tau_refus,
                )
                cache.put(rec)
                n_live += 1
                if (
                    self.config.call_delay_s > 0.0
                    and decision.decided_by == "stage2_llm"
                    and idx < len(sample)
                ):
                    self.sleep_fn(self.config.call_delay_s)

            action = str(rec.get("action_llm", ""))
            action_counts[action] = action_counts.get(action, 0) + 1
            if rec.get("decided_by") == "fallback_degraded":
                n_degraded += 1
            if rec.get("citations_valides_auto") == "Oui":
                n_valid_cit += 1
            try:
                latencies_ms.append(float(rec.get("latence_ms", 0.0)))
            except ValueError:
                pass

            rows_out.append(
                _build_csv_row(
                    cand,
                    is_double=cand.qid in double_ids,
                    is_juriste=cand.qid in juriste_ids,
                    articles_by_num=self.articles_by_num,
                    rec=rec,
                )
            )

        csv_text = _rows_to_csv_text(rows_out)
        atomic_write_text(out_csv, csv_text, encoding="utf-8-sig")

        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
        return AuditRunSummary(
            source_name=source.source_name,
            output_path=out_csv,
            total=len(rows_out),
            aveugle_count=n_av,
            equipe_count=n_eq,
            multi_articles_count=n_multi,
            renvoi_externe_count=n_renvoi,
            unique_families_count=n_fam,
            double_annot_count=len(double_ids),
            juriste_count=len(juriste_ids),
            from_cache=n_from_cache,
            live_calls=n_live,
            degraded_count=n_degraded,
            valid_citations_count=n_valid_cit,
            action_counts=action_counts,
            mean_latency_ms=round(mean_lat, 1),
            p95_latency_ms=round(p95_lat, 1),
            elapsed_s=round(time.perf_counter() - t_start, 2),
            dry_run=False,
        )


def build_default_retrieval_pipeline_for_audit(
    config: AuditFideliteConfig,
    articles: Sequence[ArticleDTO],
) -> RetrievalPipelineProtocol:
    """Construit, indexe et calibre sur validation.json le pipeline complet pour --input."""
    sel_cfg = SelectedRetrievalConfig(
        random_state=config.random_state,
        stage1_features_cache_path=config.stage1_features_cache_path,
    )
    pipeline = build_selected_retrieval_pipeline(sel_cfg, cascade_assistant=None)
    val_items = load_validation_questions_dto(config.validation_path)
    pipeline.fit(articles, val_items)
    return pipeline


__all__ = [
    "AUDIT_CSV_COLUMNS",
    "AssistantProtocol",
    "AuditCandidate",
    "AuditFideliteConfig",
    "AuditGenerationError",
    "AuditRunSummary",
    "CandidateSource",
    "CustomJsonSource",
    "FidelityAuditCache",
    "FidelityAuditRunner",
    "RetrievalPipelineProtocol",
    "TestRawResultsSource",
    "ValidationCacheSource",
    "assign_review_flags",
    "build_default_retrieval_pipeline_for_audit",
    "format_expected_articles",
    "load_articles_dto",
    "select_stratified_sample",
]
