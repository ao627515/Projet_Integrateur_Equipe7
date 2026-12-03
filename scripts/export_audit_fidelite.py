"""Exporte des échantillons de réponses LLM pour l'audit manuel de fidélité.

Modes disponibles :
- `--split validation|test|both` : extrait 30 réponses stratifiées depuis les sorties figées
  (sans jamais ouvrir `data/processed/test.json`) et génère les réponses LLM sur les `top5_numeros` figés.
- `--input <fichier.json>` : exécute la chaîne complète de bout en bout (recherche hybride + Cross-Encoder
  + filtre amont calibré sur validation + cascade LLM) sur n'importe quel jeu de questions JSON
  (ex. futur lot de vraies questions utilisateurs B7), tout en bloquant `test.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.paths import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_VALIDATION_PATH,
    REPORTS_DIR,
    SCRATCH_DIR,
    assert_not_test_dataset,
)
from src.generation.factory import try_build_cascade_assistant
from src.generation.schemas import CascadeDecisionDTO, GenerationRequestDTO
from src.retrieval.base import QueryInput
from src.retrieval.schemas import ArticleDTO, load_articles_dto, load_validation_questions_dto
from src.retrieval.selected_pipeline import (
    SelectedRetrievalConfig,
    build_selected_retrieval_pipeline,
)

DEFAULT_VALIDATION_CACHE = REPORTS_DIR / "stage2_validation_cache.jsonl"
DEFAULT_TEST_RAW_RESULTS = REPORTS_DIR / "resultats_bruts_test.json"
SELECTED_MODEL_KEY = "Chaine retenue (Hybride BM25+E5 + Cross-Encoder)"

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


@dataclass(frozen=True)
class AuditCandidate:
    split: str
    qid: str
    question: str
    origine: str
    strate: str
    type_question: str
    renvoi_externe: str
    famille_id: str
    article_principal: int
    articles_complementaires: tuple[int, ...]
    top5_numeros: tuple[int, ...]
    stage1_action: str
    stage1_prob_hc: float | None
    final_action: str
    reponse_reference: str = ""
    points_cles: str = ""
    nombres_cles: str = ""
    conditions_exceptions: str = ""
    erreurs_frequentes: str = ""

    @property
    def is_multi_articles(self) -> bool:
        return self.type_question == "multi_articles" or len(self.articles_complementaires) > 0

    @property
    def is_renvoi(self) -> bool:
        return self.renvoi_externe == "oui" or self.strate == "dans_le_champ__renvoi"


def _format_list(values: Any) -> str:
    if not values:
        return ""
    if isinstance(values, (list, tuple)):
        return " | ".join(str(v) for v in values)
    return str(values)


def _format_expected_articles(
    principal: int | None,
    complementaires: tuple[int, ...],
    articles_by_num: dict[int, ArticleDTO],
) -> str:
    if principal is None and not complementaires:
        return ""
    nums: list[int] = []
    if principal is not None:
        nums.append(principal)
    for n in complementaires:
        if n not in nums:
            nums.append(n)
    blocks: list[str] = []
    for num in nums:
        art = articles_by_num.get(num)
        if art is None:
            blocks.append(f"[Art. {num}] (introuvable)")
        else:
            blocks.append(f"[Art. {art.numero} — {art.titre} / {art.section}]\n{art.texte}")
    return "\n\n".join(blocks)


def _decision_to_record(
    qid: str,
    decision: CascadeDecisionDTO,
    *,
    retrieval_latency_ms: float = 0.0,
    stage1_prob_hc: float | None = None,
    stage1_tau_refus: float | None = None,
) -> dict[str, str]:
    verif = decision.verification
    if decision.decided_by == "stage1_retrieval" and verif is None and stage1_prob_hc is not None:
        raison = f"Refus amont (prob_hc={stage1_prob_hc:.3f}, tau_refus={stage1_tau_refus or 0.0:.3f})"
    else:
        raison = verif.raison if verif else (decision.error_message or "")
    return {
        "id": qid,
        "modele_llm": decision.model_used or "",
        "action_llm": decision.final_action,
        "decided_by": decision.decided_by,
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
    *,
    split: str,
    qid: str,
    origine: str,
    strate: str,
    type_question: str,
    renvoi_externe: str,
    double_annotation: str,
    relecture_juriste: str,
    question: str,
    article_principal: int | None,
    articles_complementaires: tuple[int, ...],
    top5_numeros: tuple[int, ...],
    articles_by_num: dict[int, ArticleDTO],
    reponse_reference: str,
    points_cles: str,
    nombres_cles: str,
    conditions_exceptions: str,
    erreurs_frequentes: str,
    rec: dict[str, Any],
) -> dict[str, str]:
    return {
        "split": split,
        "id": qid,
        "origine": origine,
        "strate": strate,
        "type_question": type_question,
        "renvoi_externe": renvoi_externe,
        "double_annotation": double_annotation,
        "relecture_juriste": relecture_juriste,
        "question": question,
        "article_principal": "" if article_principal is None else str(article_principal),
        "articles_complementaires": ",".join(str(n) for n in articles_complementaires),
        "top5_fournis": ",".join(str(n) for n in top5_numeros),
        "extraits_articles_attendus": _format_expected_articles(
            article_principal, articles_complementaires, articles_by_num
        ),
        "reponse_reference": reponse_reference,
        "points_cles": points_cles,
        "nombres_cles": nombres_cles,
        "conditions_exceptions": conditions_exceptions,
        "erreurs_frequentes": erreurs_frequentes,
        "modele_llm": str(rec["modele_llm"]),
        "action_llm": str(rec["action_llm"]),
        "decided_by": str(rec["decided_by"]),
        "articles_cites_llm": str(rec["articles_cites_llm"]),
        "citations_valides_auto": str(rec["citations_valides_auto"]),
        "renvoi_externe_detecte_llm": str(rec["renvoi_externe_detecte_llm"]),
        "latence_ms": str(rec["latence_ms"]),
        "reponse_llm": str(rec["reponse_llm"]),
        "raison_llm": str(rec["raison_llm"]),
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


def load_validation_candidates() -> list[AuditCandidate]:
    val_items = json.loads(DEFAULT_VALIDATION_PATH.read_text(encoding="utf-8"))
    cache_lines = [
        json.loads(line)
        for line in DEFAULT_VALIDATION_CACHE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cache_by_id = {str(r["question_id"]): r for r in cache_lines}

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
        comps = tuple(int(c["numero"]) if isinstance(c, dict) else int(c) for c in item.get("articles_complementaires", []))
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
                article_principal=int(item["article_principal"]),
                articles_complementaires=comps,
                top5_numeros=tuple(int(n) for n in cached["top5_numeros"]),
                stage1_action=str(cached["stage1_action"]),
                stage1_prob_hc=float(cached["stage1_prob_hc"]) if cached.get("stage1_prob_hc") is not None else None,
                final_action=str(cached["final_action"]),
                reponse_reference=str(item.get("reponse_reference", "")),
                points_cles=_format_list(item.get("points_cles")),
                nombres_cles=_format_list(item.get("nombres_cles")),
                conditions_exceptions=_format_list(item.get("conditions_exceptions")),
                erreurs_frequentes=_format_list(item.get("erreurs_frequentes")),
            )
        )
    return candidates


def load_test_candidates() -> list[AuditCandidate]:
    raw = json.loads(DEFAULT_TEST_RAW_RESULTS.read_text(encoding="utf-8"))
    per_q = raw["models"][SELECTED_MODEL_KEY]["per_question"]

    candidates: list[AuditCandidate] = []
    for item in per_q:
        strate = str(item.get("strate", ""))
        if not strate.startswith("dans_le_champ"):
            continue
        if item.get("final_action") != "repondre" or item.get("stage1_action") == "refuser_hors_champ":
            continue
        qid = str(item["id"])
        comps = tuple(int(n) for n in item.get("articles_complementaires", []))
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
                article_principal=int(item["article_principal"]),
                articles_complementaires=comps,
                top5_numeros=tuple(int(n) for n in item["top5_numeros"]),
                stage1_action=str(item["stage1_action"]),
                stage1_prob_hc=float(item["stage1_prob_hc"]) if item.get("stage1_prob_hc") is not None else None,
                final_action=str(item["final_action"]),
            )
        )
    return candidates


def select_stratified_sample(
    pool: list[AuditCandidate],
    n: int = 30,
    seed: int = 42,
) -> list[AuditCandidate]:
    """Sélectionne un échantillon stratifié déterministe de 30 réponses.

    Garanties (protocole §4.2) :
    - ≥ 6 questions à renvoi externe (cible ≥ 5),
    - majorité nette de questions `aveugle` (≥ 22/30 si possible),
    - forte représentation de `multi_articles`,
    - diversité maximale de `famille_id` pour éviter les doublons de paraphrases.
    """
    if len(pool) < n:
        raise ValueError(f"Pool insuffisant ({len(pool)} < {n}).")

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

    # 1. Garantir >= 6 renvois externes (en priorité aveugle)
    renvois = sorted(
        [c for c in ordered if c.is_renvoi],
        key=lambda c: (c.origine != "aveugle", not c.is_multi_articles),
    )
    for allow_fam in (False, True):
        for c in renvois:
            if sum(1 for x in chosen if x.is_renvoi) >= min(7, len(renvois)):
                break
            try_add(c, allow_same_family=allow_fam)

    # 2. Garantir des multi_articles aveugles (jusqu'à >= 12 au total)
    multi_av = [c for c in ordered if c.is_multi_articles and c.origine == "aveugle"]
    for allow_fam in (False, True):
        for c in multi_av:
            if len(chosen) >= n or sum(1 for x in chosen if x.is_multi_articles) >= 14:
                break
            try_add(c, allow_same_family=allow_fam)

    # 3. Compléter majoritairement avec des questions `aveugle` (cible ~23/30)
    target_aveugle = min(23, sum(1 for c in ordered if c.origine == "aveugle"))
    aveugles = [c for c in ordered if c.origine == "aveugle"]
    for allow_fam in (False, True):
        for c in aveugles:
            if len(chosen) >= n or sum(1 for x in chosen if x.origine == "aveugle") >= target_aveugle:
                break
            try_add(c, allow_same_family=allow_fam)

    # 4. Compléter jusqu'à n (priorité aux familles non représentées puis reliquat)
    for allow_fam in (False, True):
        for c in ordered:
            if len(chosen) >= n:
                break
            try_add(c, allow_same_family=allow_fam)

    return sorted(chosen[:n], key=lambda c: c.qid)


def assign_review_flags(sample: list[AuditCandidate]) -> tuple[set[str], set[str]]:
    """Marque 10 fiches pour double annotation et 10 fiches pour relecture juriste."""
    # Double annotation (10) : 3 renvois, 4 multi_articles sans renvoi, 3 factuelles/simples
    renvois = [c.qid for c in sample if c.is_renvoi]
    multis = [c.qid for c in sample if c.is_multi_articles and not c.is_renvoi]
    others = [c.qid for c in sample if not c.is_renvoi and not c.is_multi_articles]

    double_ids: list[str] = []
    for bucket, quota in ((renvois, 3), (multis, 4), (others, 3)):
        for qid in bucket[:quota]:
            if len(double_ids) < 10 and qid not in double_ids:
                double_ids.append(qid)
    for c in sample:
        if len(double_ids) >= 10:
            break
        if c.qid not in double_ids:
            double_ids.append(c.qid)

    # Relecture juriste (10) : prioriser tous les renvois + cas multi-articles clés
    juriste_ids: list[str] = []
    for bucket in (renvois, multis, others):
        for qid in bucket:
            if len(juriste_ids) >= 10:
                break
            if qid not in juriste_ids:
                juriste_ids.append(qid)

    return set(double_ids), set(juriste_ids)


def print_sample_summary(label: str, sample: list[AuditCandidate], double_ids: set[str], juriste_ids: set[str]) -> None:
    n_av = sum(1 for c in sample if c.origine == "aveugle")
    n_eq = sum(1 for c in sample if c.origine == "equipe")
    n_multi = sum(1 for c in sample if c.is_multi_articles)
    n_renvoi = sum(1 for c in sample if c.is_renvoi)
    n_fam = len({c.famille_id for c in sample})
    print(
        f"[{label}] n={len(sample)} | aveugle={n_av} ({100*n_av/len(sample):.0f}%) | "
        f"equipe={n_eq} | multi_articles={n_multi} | renvoi_externe={n_renvoi} | "
        f"familles={n_fam} | double_annot={len(double_ids)} | juriste={len(juriste_ids)}"
    )


def export_split(
    split_name: str,
    candidates: list[AuditCandidate],
    articles_by_num: dict[int, ArticleDTO],
    out_csv: Path,
    *,
    dry_run: bool,
    assistant: Any = None,
    call_delay_s: float = 0.0,
) -> None:
    sample = select_stratified_sample(candidates, n=30, seed=42)
    double_ids, juriste_ids = assign_review_flags(sample)
    print_sample_summary(split_name, sample, double_ids, juriste_ids)

    if dry_run:
        for cand in sample:
            _format_expected_articles(cand.article_principal, cand.articles_complementaires, articles_by_num)
        return

    cache_path = SCRATCH_DIR / f"audit_fidelite_{split_name}_cache.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_resp: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("decided_by") != "fallback_degraded":
                    cached_resp[str(rec["id"])] = rec

    rows_out: list[dict[str, str]] = []
    for idx, cand in enumerate(sample, 1):
        rec = cached_resp.get(cand.qid)
        if rec is None:
            arts = tuple(articles_by_num[n] for n in cand.top5_numeros if n in articles_by_num)
            req = GenerationRequestDTO(
                query=QueryInput(id=cand.qid, text=cand.question),
                articles=arts,
                stage1_action=cand.stage1_action,  # type: ignore[arg-type]
                stage1_prob_hc=cand.stage1_prob_hc,
            )
            decision = assistant.decide(req)
            rec = _decision_to_record(cand.qid, decision)
            if decision.decided_by == "fallback_degraded":
                raise RuntimeError(
                    f"Échec appel LLM sur {cand.qid} ({decision.error_message}). Vérifier le réseau/API."
                )
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [{split_name} {idx:2d}/30] {cand.qid} -> {rec['action_llm']} "
                f"({rec['decided_by']}, cites={rec['articles_cites_llm']}, {rec['latence_ms']} ms)"
            )
            if call_delay_s > 0.0 and idx < len(sample):
                time.sleep(call_delay_s)
        else:
            print(f"  [{split_name} {idx:2d}/30] {cand.qid} -> [cache] {rec['action_llm']}")

        rows_out.append(
            _build_csv_row(
                split=cand.split,
                qid=cand.qid,
                origine=cand.origine,
                strate=cand.strate,
                type_question=cand.type_question,
                renvoi_externe=cand.renvoi_externe,
                double_annotation="oui" if cand.qid in double_ids else "non",
                relecture_juriste="oui" if cand.qid in juriste_ids else "non",
                question=cand.question,
                article_principal=cand.article_principal,
                articles_complementaires=cand.articles_complementaires,
                top5_numeros=cand.top5_numeros,
                articles_by_num=articles_by_num,
                reponse_reference=cand.reponse_reference,
                points_cles=cand.points_cles,
                nombres_cles=cand.nombres_cles,
                conditions_exceptions=cand.conditions_exceptions,
                erreurs_frequentes=cand.erreurs_frequentes,
                rec=rec,
            )
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(AUDIT_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"CSV exporté : {out_csv} ({len(rows_out)} lignes)")


def _parse_int_optional(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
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


def load_custom_questions(input_path: Path) -> list[dict[str, Any]]:
    """Charge un jeu JSON arbitraire (hors test.json) pour exécution bout en bout."""
    assert_not_test_dataset(input_path)
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{input_path} doit contenir une liste JSON d'objets question.")
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw, 1):
        if not isinstance(entry, dict) or not str(entry.get("question", "")).strip():
            raise ValueError(f"Entrée #{idx} invalide dans {input_path} : champ 'question' requis.")
        qid = str(entry.get("id") or f"Q{idx:03d}")
        items.append({**entry, "id": qid, "question": str(entry["question"]).strip()})
    return items


def export_custom_input(
    input_path: Path,
    out_csv: Path,
    articles: list[ArticleDTO],
    articles_by_num: dict[int, ArticleDTO],
    *,
    limit: int | None = None,
    stratified: bool = False,
    dry_run: bool = False,
    assistant: Any = None,
    call_delay_s: float = 0.0,
) -> None:
    """Exécute la chaîne complète (recherche + Stage 1 + LLM) sur un fichier JSON personnalisé."""
    items = load_custom_questions(input_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit doit être >= 1.")
        if stratified and len(items) > limit:
            rng = random.Random(42)
            shuffled = list(items)
            rng.shuffle(shuffled)
            items = sorted(shuffled[:limit], key=lambda x: str(x["id"]))
        else:
            items = items[:limit]

    n_av = sum(1 for x in items if x.get("origine") == "aveugle")
    n_renvoi = sum(
        1
        for x in items
        if x.get("renvoi_externe") == "oui" or x.get("strate") == "dans_le_champ__renvoi"
    )
    print(
        f"[custom:{input_path.name}] n={len(items)} | aveugle={n_av} | "
        f"renvoi_externe={n_renvoi} | output={out_csv}"
    )

    if dry_run:
        for entry in items:
            _format_expected_articles(
                _parse_int_optional(entry.get("article_principal")),
                _parse_complementaires(entry.get("articles_complementaires")),
                articles_by_num,
            )
        return

    val_items = load_validation_questions_dto(DEFAULT_VALIDATION_PATH)
    sel_cfg = SelectedRetrievalConfig(
        stage1_features_cache_path=SCRATCH_DIR / "stage1_validation_features_cache.json"
    )
    pipeline = build_selected_retrieval_pipeline(sel_cfg, cascade_assistant=None)
    print("Indexation du corpus et calibration Stage 1 sur validation.json...")
    pipeline.fit(articles, val_items)

    cache_path = SCRATCH_DIR / f"audit_fidelite_custom_{input_path.stem}_cache.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_resp: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("decided_by") != "fallback_degraded":
                    cached_resp[str(rec["id"])] = rec

    rows_out: list[dict[str, str]] = []
    total = len(items)
    for idx, entry in enumerate(items, 1):
        qid = str(entry["id"])
        q_text = str(entry["question"])
        rec = cached_resp.get(qid)
        if rec is None:
            res = pipeline.evaluate_query(QueryInput(id=qid, text=q_text), articles_by_num)
            top5_arts = tuple(articles_by_num[n] for n in res.top5_numeros if n in articles_by_num)
            req = GenerationRequestDTO(
                query=QueryInput(id=qid, text=q_text),
                articles=top5_arts,
                stage1_action=res.stage1_action,
                stage1_prob_hc=res.stage1_prob_hc,
            )
            decision = assistant.decide(req)
            if decision.decided_by == "fallback_degraded":
                raise RuntimeError(
                    f"Échec appel LLM sur {qid} ({decision.error_message}). Vérifier le réseau/API."
                )
            rec = _decision_to_record(
                qid,
                decision,
                retrieval_latency_ms=res.retrieval_latency_ms,
                stage1_prob_hc=res.stage1_prob_hc,
                stage1_tau_refus=res.stage1_tau_refus,
            )
            rec["top5_fournis"] = ",".join(str(n) for n in res.top5_numeros)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [custom {idx:2d}/{total}] {qid} -> {rec['action_llm']} "
                f"({rec['decided_by']}, top5={rec['top5_fournis']}, cites={rec['articles_cites_llm']}, {rec['latence_ms']} ms)"
            )
            if call_delay_s > 0.0 and decision.decided_by == "stage2_llm" and idx < total:
                time.sleep(call_delay_s)
        else:
            print(f"  [custom {idx:2d}/{total}] {qid} -> [cache] {rec['action_llm']}")

        top5_nums = tuple(
            int(x) for x in str(rec.get("top5_fournis", "")).split(",") if x.strip()
        )
        rows_out.append(
            _build_csv_row(
                split=input_path.stem,
                qid=qid,
                origine=str(entry.get("origine", "")),
                strate=str(entry.get("strate", "")),
                type_question=str(entry.get("type_question", "")),
                renvoi_externe=str(entry.get("renvoi_externe", "")),
                double_annotation="oui" if idx <= 10 else "non",
                relecture_juriste="oui" if idx <= 10 else "non",
                question=q_text,
                article_principal=_parse_int_optional(entry.get("article_principal")),
                articles_complementaires=_parse_complementaires(
                    entry.get("articles_complementaires")
                ),
                top5_numeros=top5_nums,
                articles_by_num=articles_by_num,
                reponse_reference=str(entry.get("reponse_reference", "")),
                points_cles=_format_list(entry.get("points_cles")),
                nombres_cles=_format_list(entry.get("nombres_cles")),
                conditions_exceptions=_format_list(entry.get("conditions_exceptions")),
                erreurs_frequentes=_format_list(entry.get("erreurs_frequentes")),
                rec=rec,
            )
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(AUDIT_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"CSV exporté : {out_csv} ({len(rows_out)} lignes)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exporte des réponses LLM pour l'audit de fidélité (splits figés ou jeu JSON personnalisé)."
    )
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Chemin d'un fichier JSON de questions (exécute recherche + filtre Stage 1 + LLM de bout en bout).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Chemin du CSV de sortie en mode --input (défaut : reports/audit_fidelite_<nom>.csv).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limite le nombre de questions traitées en mode --input.")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Avec --input et --limit, tire un sous-échantillon aléatoire déterministe (graine 42).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Vérifie le chargement et la stratification sans appeler le LLM.")
    args = parser.parse_args()

    articles = load_articles_dto(DEFAULT_CORPUS_PATH)
    articles_by_num = {a.numero: a for a in articles}

    assistant = None
    call_delay_s = 0.0
    if not args.dry_run:
        init = try_build_cascade_assistant()
        if not init.ready or init.assistant is None or init.config is None:
            print(f"ERREUR : assistant LLM non prêt ({init.reason}).")
            return 1
        assistant = init.assistant
        call_delay_s = float(init.config.call_delay_s)
        print(f"Assistant prêt : modèles={init.models}, delay={call_delay_s}s")

    if args.input is not None:
        input_path = args.input if args.input.is_absolute() else (PROJECT_ROOT / args.input)
        out_csv = (
            args.output
            if args.output is None or args.output.is_absolute()
            else (PROJECT_ROOT / args.output)
        ) or (REPORTS_DIR / f"audit_fidelite_{input_path.stem}.csv")
        export_custom_input(
            input_path,
            out_csv,
            articles,
            articles_by_num,
            limit=args.limit,
            stratified=args.stratified,
            dry_run=args.dry_run,
            assistant=assistant,
            call_delay_s=call_delay_s,
        )
        return 0

    if args.split in ("validation", "both"):
        val_cands = load_validation_candidates()
        export_split(
            "validation",
            val_cands,
            articles_by_num,
            REPORTS_DIR / "audit_fidelite_validation_30.csv",
            dry_run=args.dry_run,
            assistant=assistant,
            call_delay_s=call_delay_s,
        )

    if args.split in ("test", "both"):
        test_cands = load_test_candidates()
        export_split(
            "test",
            test_cands,
            articles_by_num,
            REPORTS_DIR / "audit_fidelite_test_30.csv",
            dry_run=args.dry_run,
            assistant=assistant,
            call_delay_s=call_delay_s,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
