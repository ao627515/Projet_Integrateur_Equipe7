"""Analyse approfondie des erreurs d'évaluation.

Couvre les cinq axes d'analyse sur un jeu d'évaluation :
1. Scores par sous-groupe (origine, renvoi_externe, registre, difficulte,
   type_question, mono_vs_multi, theme_titre).
2. Stabilité sur les 16 paires de paraphrases (``famille_id``).
3. Décomposition des erreurs du 1er étage (retriever) contre le 2e étage (reranker).
4. Extraction et diagnostic des pires cas (échecs francs, inversions, sous-couverture).
5. Génération du graphique récapitulatif des erreurs.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_config"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.common.constants import (
    DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
    DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    DEFAULT_TOP_K,
)
from src.common.paths import FIGURES_DIR, assert_not_test_dataset
from src.retrieval.base import BaseRetriever
from src.retrieval.evaluation import (
    CASE_6_LABELS,
    classify_case_6,
    read_field,
    score_question_top_k,
)
from src.retrieval.representations import extract_question_text

DEFAULT_SUBGROUP_AXES: tuple[str, ...] = (
    "origine",
    "renvoi_externe",
    "registre",
    "difficulte",
    "type_question",
    "mono_vs_multi",
    "theme_titre",
)

_CASE_SEVERITY: dict[str, int] = {
    "S0_Refus_EchecFranc": 0,
    "S0_Refus_AmbiguCrit": 1,
    "S0_Refus_Inversion": 2,
    "S1_Refus_CouvInsuff": 3,
    "S1_Doute_Partiel": 4,
    "S1_Accepte_Complet": 5,
}


@dataclass(frozen=True)
class QuestionDiagnostic:
    """Diagnostic détaillé d'une question ``dans_le_champ`` aux étages 1 et 2."""

    id: str
    question: str
    origine: str
    renvoi_externe: str
    registre: str
    difficulte: str
    type_question: str
    theme_titre: str
    famille_id: str | None
    article_principal: int
    articles_complementaires: tuple[int, ...]
    top_k_final: tuple[int, ...]
    succes_final: float
    rappel_final: float
    case_6_final: str
    s1_final: float
    delta_12_final: float
    top_k_stage1: tuple[int, ...] = ()
    succes_stage1: float | None = None
    rappel_stage1: float | None = None
    rank_ap_stage1: int | None = None
    rank_ap_final: int | None = None
    in_stage1_candidates: bool | None = None
    stage_error_category: str = "single_stage"


@dataclass(frozen=True)
class SubgroupRow:
    """Métriques agrégées pour une modalité d'un axe de sous-groupe."""

    axe: str
    modalite: str
    n: int
    succes5_pct: float
    rappel5_pct: float
    couverture_insuffisante_pct: float
    echec_franc_pct: float
    succes5_stage1_pct: float | None = None
    rappel5_stage1_pct: float | None = None
    gain_succes5_pts: float | None = None


@dataclass(frozen=True)
class FamilyPairRow:
    """Analyse de stabilité d'une paire de paraphrases (``famille_id``)."""

    famille_id: str
    ids: tuple[str, str]
    article_principal: int
    registres: tuple[str, str]
    succes_pair: tuple[float, float]
    rappel_pair: tuple[float, float]
    statut_stabilite: str  # "stable_succes" (2/2), "instable" (1/2), "stable_echec" (0/2)
    ecart_rappel_pct: float
    jaccard_top5: float
    accord_rang1: bool


@dataclass(frozen=True)
class FamilyStabilitySummary:
    """Synthèse de stabilité sur l'ensemble des paires FAM (ex. 16 paires)."""

    n_paires: int
    n_stable_succes: int
    n_instable: int
    n_stable_echec: int
    taux_stabilite_succes5_pct: float
    taux_instabilite_pct: float
    taux_accord_rang1_pct: float
    jaccard_top5_moyen: float
    ecart_rappel_moyen_pct: float
    paires: tuple[FamilyPairRow, ...] = ()


@dataclass(frozen=True)
class StageComparisonSummary:
    """Décomposition des erreurs entre le 1er étage (retriever) et le 2e étage (reranker)."""

    n_in_scope: int
    candidate_k: int
    succes5_stage1_pct: float
    rappel5_stage1_pct: float
    succes5_stage2_pct: float
    rappel5_stage2_pct: float
    recall_at_k_stage1_pct: float
    n_succes_conserves: int
    n_gains_stage2: int
    n_regressions_stage2: int
    n_erreurs_stage1_absents_topk: int
    n_erreurs_stage2_presents_topk: int
    rang_moyen_ap_stage1: float | None
    rang_moyen_ap_stage2: float | None


@dataclass(frozen=True)
class ErrorAnalysisReport:
    """Rapport consolidé de l'analyse d'erreurs (section 6)."""

    model_name: str
    stage1_name: str | None
    n_in_scope: int
    top_k: int
    succes5_global_pct: float
    rappel5_global_pct: float
    case_6_counts: dict[str, int]
    diagnostics: tuple[QuestionDiagnostic, ...]
    subgroups: tuple[SubgroupRow, ...]
    family_stability: FamilyStabilitySummary
    stage_comparison: StageComparisonSummary | None
    worst_cases: tuple[QuestionDiagnostic, ...]
    figure_path: Path | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def load_evaluation_questions(
    path: Path,
    *,
    allow_test_dataset: bool = False,
) -> list[dict[str, Any]]:
    """Charge un fichier JSON de questions d'évaluation (protégé contre test.json par défaut)."""
    if not allow_test_dataset:
        assert_not_test_dataset(path)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Le fichier {path} doit contenir une liste JSON de questions.")
    return data


def _extract_rank(art_nums: Sequence[int], scores: np.ndarray, target_num: int) -> int | None:
    """Retourne le rang 1-indexé de ``target_num`` selon ``scores`` décroissants."""
    order = sorted(
        range(len(art_nums)),
        key=lambda idx: (-float(scores[idx]), int(art_nums[idx])),
    )
    for rank, idx in enumerate(order, start=1):
        if int(art_nums[idx]) == target_num:
            return rank
    return None


def _top_n_from_scores(art_nums: Sequence[int], scores: np.ndarray, n: int) -> list[int]:
    order = sorted(
        range(len(art_nums)),
        key=lambda idx: (-float(scores[idx]), int(art_nums[idx])),
    )
    return [int(art_nums[idx]) for idx in order[:n]]


def _resolve_stage1(
    retriever: BaseRetriever,
    stage1_retriever: BaseRetriever | None,
    candidate_k: int | None,
) -> tuple[BaseRetriever | None, int | None]:
    """Détecte automatiquement le 1er étage et ``candidate_k`` si ``retriever`` est un reranker."""
    if stage1_retriever is not None:
        eff_k = candidate_k or int(getattr(retriever, "candidate_k", 15))
        return stage1_retriever, eff_k
    base = getattr(retriever, "base_retriever", None)
    if base is not None:
        eff_k = candidate_k or int(getattr(retriever, "candidate_k", 15))
        return base, eff_k
    return None, None


def _classify_stage_error(
    succes_s1: float,
    succes_s2: float,
    in_candidates: bool,
) -> str:
    """Classe une question selon la dynamique 1er étage → 2e étage."""
    if succes_s1 >= 0.5 and succes_s2 >= 0.5:
        return "succes_conserve"
    if succes_s1 < 0.5 and succes_s2 >= 0.5:
        return "gain_etage2"
    if succes_s1 >= 0.5 and succes_s2 < 0.5:
        return "regression_etage2"
    if not in_candidates:
        return "erreur_etage1_absent_topk"
    return "erreur_etage2_non_promu"


def collect_question_diagnostics(
    retriever: BaseRetriever,
    items: Sequence[Any],
    *,
    stage1_retriever: BaseRetriever | None = None,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int | None = None,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> tuple[list[QuestionDiagnostic], BaseRetriever | None, int | None]:
    """Exécute ``retriever`` (et son 1er étage éventuel) sur toutes les questions ``dans_le_champ``."""
    s1_ret, eff_cand_k = _resolve_stage1(retriever, stage1_retriever, candidate_k)
    diagnostics: list[QuestionDiagnostic] = []

    for item in items:
        if read_field(item, "statut_champ") != "dans_le_champ":
            continue
        q_text = extract_question_text(item)
        ap = int(read_field(item, "article_principal"))
        comps = tuple(int(c) for c in (read_field(item, "articles_complementaires") or []))

        res_final = retriever.search(q_text, top_k=top_k)
        raw_top = res_final.top_numeros() if callable(res_final.top_numeros) else res_final.top_numeros
        top_final = tuple(int(n) for n in raw_top)
        s_final, r_final = score_question_top_k(item, top_final)
        case_final = classify_case_6(
            s_final,
            r_final,
            refusal_threshold=refusal_threshold,
            acceptable_threshold=acceptable_threshold,
        )
        rank_final = top_final.index(ap) + 1 if ap in top_final else None

        top_s1: tuple[int, ...] = ()
        s_s1: float | None = None
        r_s1: float | None = None
        rank_s1: int | None = None
        in_cand: bool | None = None
        stage_cat = "single_stage"

        if s1_ret is not None and eff_cand_k is not None:
            art_nums_s1, scores_s1 = s1_ret.score_all(q_text)
            top_s1 = tuple(_top_n_from_scores(art_nums_s1, scores_s1, top_k))
            cand_s1 = set(_top_n_from_scores(art_nums_s1, scores_s1, eff_cand_k))
            s_s1, r_s1 = score_question_top_k(item, top_s1)
            rank_s1 = _extract_rank(art_nums_s1, scores_s1, ap)
            in_cand = ap in cand_s1
            stage_cat = _classify_stage_error(s_s1, s_final, in_cand)

        diagnostics.append(
            QuestionDiagnostic(
                id=str(read_field(item, "id")),
                question=q_text,
                origine=str(read_field(item, "origine", "inconnu")),
                renvoi_externe=str(read_field(item, "renvoi_externe", "na")),
                registre=str(read_field(item, "registre", "non_renseigne") or "non_renseigne"),
                difficulte=str(read_field(item, "difficulte", "non_renseigne") or "non_renseigne"),
                type_question=str(
                    read_field(item, "type_question", "non_renseigne") or "non_renseigne"
                ),
                theme_titre=str(
                    read_field(item, "theme_titre", "non_renseigne") or "non_renseigne"
                ),
                famille_id=read_field(item, "famille_id") or None,
                article_principal=ap,
                articles_complementaires=comps,
                top_k_final=top_final,
                succes_final=s_final,
                rappel_final=r_final,
                case_6_final=case_final,
                s1_final=float(res_final.s1),
                delta_12_final=float(res_final.delta_12),
                top_k_stage1=top_s1,
                succes_stage1=s_s1,
                rappel_stage1=r_s1,
                rank_ap_stage1=rank_s1,
                rank_ap_final=rank_final,
                in_stage1_candidates=in_cand,
                stage_error_category=stage_cat,
            )
        )

    return diagnostics, s1_ret, eff_cand_k


def _subgroup_value(diag: QuestionDiagnostic, axe: str) -> str:
    if axe == "mono_vs_multi":
        return "multi_articles" if diag.articles_complementaires else "mono_article"
    return str(getattr(diag, axe, "non_renseigne"))


def compute_subgroup_scores(
    diagnostics: Sequence[QuestionDiagnostic],
    axes: Sequence[str] = DEFAULT_SUBGROUP_AXES,
) -> list[SubgroupRow]:
    """Calcule Succès@5, Rappel@5, couverture insuffisante et échecs francs par sous-groupe."""
    rows: list[SubgroupRow] = []
    for axe in axes:
        grouped: dict[str, list[QuestionDiagnostic]] = defaultdict(list)
        for d in diagnostics:
            grouped[_subgroup_value(d, axe)].append(d)

        for modalite in sorted(grouped.keys()):
            bucket = grouped[modalite]
            n = len(bucket)
            s5 = round(100.0 * sum(d.succes_final for d in bucket) / n, 1)
            r5 = round(100.0 * sum(d.rappel_final for d in bucket) / n, 1)
            couv_ins = round(
                100.0 * sum(1 for d in bucket if d.case_6_final == "S1_Refus_CouvInsuff") / n,
                1,
            )
            echec = round(
                100.0 * sum(1 for d in bucket if d.case_6_final == "S0_Refus_EchecFranc") / n,
                1,
            )
            has_s1 = all(d.succes_stage1 is not None and d.rappel_stage1 is not None for d in bucket)
            s5_s1 = (
                round(100.0 * sum(float(d.succes_stage1) for d in bucket) / n, 1)
                if has_s1
                else None
            )
            r5_s1 = (
                round(100.0 * sum(float(d.rappel_stage1) for d in bucket) / n, 1)
                if has_s1
                else None
            )
            gain = round(s5 - s5_s1, 1) if s5_s1 is not None else None
            rows.append(
                SubgroupRow(
                    axe=axe,
                    modalite=modalite,
                    n=n,
                    succes5_pct=s5,
                    rappel5_pct=r5,
                    couverture_insuffisante_pct=couv_ins,
                    echec_franc_pct=echec,
                    succes5_stage1_pct=s5_s1,
                    rappel5_stage1_pct=r5_s1,
                    gain_succes5_pts=gain,
                )
            )
    return rows


def compute_family_stability(
    diagnostics: Sequence[QuestionDiagnostic],
) -> FamilyStabilitySummary:
    """Mesure la stabilité sur les paires de paraphrases (``famille_id``, 16 paires FAM en test)."""
    by_family: dict[str, list[QuestionDiagnostic]] = defaultdict(list)
    for d in diagnostics:
        if d.famille_id:
            by_family[d.famille_id].append(d)

    paires: list[FamilyPairRow] = []
    for fam_id in sorted(by_family.keys()):
        members = sorted(by_family[fam_id], key=lambda x: x.id)
        if len(members) != 2:
            warnings.warn(
                f"Famille {fam_id!r} ignorée dans compute_family_stability : "
                f"{len(members)} question(s) trouvée(s), exactement 2 attendues.",
                UserWarning,
                stacklevel=2,
            )
            continue
        q1, q2 = members
        s_sum = int(q1.succes_final >= 0.5) + int(q2.succes_final >= 0.5)
        if s_sum == 2:
            statut = "stable_succes"
        elif s_sum == 1:
            statut = "instable"
        else:
            statut = "stable_echec"

        set1, set2 = set(q1.top_k_final), set(q2.top_k_final)
        union = set1 | set2
        jaccard = round(len(set1 & set2) / len(union), 3) if union else 0.0
        accord_r1 = bool(
            q1.top_k_final and q2.top_k_final and q1.top_k_final[0] == q2.top_k_final[0]
        )
        ecart_rappel = round(abs(q1.rappel_final - q2.rappel_final) * 100.0, 1)

        paires.append(
            FamilyPairRow(
                famille_id=fam_id,
                ids=(q1.id, q2.id),
                article_principal=q1.article_principal,
                registres=(q1.registre, q2.registre),
                succes_pair=(q1.succes_final, q2.succes_final),
                rappel_pair=(q1.rappel_final, q2.rappel_final),
                statut_stabilite=statut,
                ecart_rappel_pct=ecart_rappel,
                jaccard_top5=jaccard,
                accord_rang1=accord_r1,
            )
        )

    n_paires = len(paires)
    if n_paires == 0:
        return FamilyStabilitySummary(
            n_paires=0,
            n_stable_succes=0,
            n_instable=0,
            n_stable_echec=0,
            taux_stabilite_succes5_pct=0.0,
            taux_instabilite_pct=0.0,
            taux_accord_rang1_pct=0.0,
            jaccard_top5_moyen=0.0,
            ecart_rappel_moyen_pct=0.0,
            paires=(),
        )

    n_ok = sum(1 for p in paires if p.statut_stabilite == "stable_succes")
    n_inst = sum(1 for p in paires if p.statut_stabilite == "instable")
    n_ko = sum(1 for p in paires if p.statut_stabilite == "stable_echec")
    taux_stab = round(100.0 * (n_ok + n_ko) / n_paires, 1)
    taux_inst = round(100.0 * n_inst / n_paires, 1)
    taux_r1 = round(100.0 * sum(1 for p in paires if p.accord_rang1) / n_paires, 1)
    jacc_moy = round(sum(p.jaccard_top5 for p in paires) / n_paires, 3)
    ecart_moy = round(sum(p.ecart_rappel_pct for p in paires) / n_paires, 1)

    return FamilyStabilitySummary(
        n_paires=n_paires,
        n_stable_succes=n_ok,
        n_instable=n_inst,
        n_stable_echec=n_ko,
        taux_stabilite_succes5_pct=taux_stab,
        taux_instabilite_pct=taux_inst,
        taux_accord_rang1_pct=taux_r1,
        jaccard_top5_moyen=jacc_moy,
        ecart_rappel_moyen_pct=ecart_moy,
        paires=tuple(paires),
    )


def compute_stage_comparison(
    diagnostics: Sequence[QuestionDiagnostic],
    candidate_k: int,
) -> StageComparisonSummary | None:
    """Compare les erreurs imputables au 1er étage contre celles du 2e étage (Cross-Encoder)."""
    valid = [
        d
        for d in diagnostics
        if d.succes_stage1 is not None
        and d.rappel_stage1 is not None
        and d.in_stage1_candidates is not None
    ]
    if not valid:
        return None

    n = len(valid)
    s5_s1 = round(100.0 * sum(float(d.succes_stage1) for d in valid) / n, 1)
    r5_s1 = round(100.0 * sum(float(d.rappel_stage1) for d in valid) / n, 1)
    s5_s2 = round(100.0 * sum(d.succes_final for d in valid) / n, 1)
    r5_s2 = round(100.0 * sum(d.rappel_final for d in valid) / n, 1)
    rec_k_s1 = round(100.0 * sum(1 for d in valid if d.in_stage1_candidates) / n, 1)

    counts = defaultdict(int)
    for d in valid:
        counts[d.stage_error_category] += 1

    ranks_s1 = [d.rank_ap_stage1 for d in valid if d.rank_ap_stage1 is not None]
    ranks_s2 = [d.rank_ap_final for d in valid if d.rank_ap_final is not None]

    return StageComparisonSummary(
        n_in_scope=n,
        candidate_k=candidate_k,
        succes5_stage1_pct=s5_s1,
        rappel5_stage1_pct=r5_s1,
        succes5_stage2_pct=s5_s2,
        rappel5_stage2_pct=r5_s2,
        recall_at_k_stage1_pct=rec_k_s1,
        n_succes_conserves=counts["succes_conserve"],
        n_gains_stage2=counts["gain_etage2"],
        n_regressions_stage2=counts["regression_etage2"],
        n_erreurs_stage1_absents_topk=counts["erreur_etage1_absent_topk"],
        n_erreurs_stage2_presents_topk=counts["erreur_etage2_non_promu"],
        rang_moyen_ap_stage1=round(float(np.mean(ranks_s1)), 2) if ranks_s1 else None,
        rang_moyen_ap_stage2=round(float(np.mean(ranks_s2)), 2) if ranks_s2 else None,
    )


def select_worst_cases(
    diagnostics: Sequence[QuestionDiagnostic],
    limit: int = 15,
) -> list[QuestionDiagnostic]:
    """Sélectionne les pires cas triés par sévérité (échecs francs, inversions, sous-couverture)."""
    non_perfect = [d for d in diagnostics if d.case_6_final != "S1_Accepte_Complet"]
    ordered = sorted(
        non_perfect,
        key=lambda d: (
            _CASE_SEVERITY.get(d.case_6_final, 99),
            d.succes_final,
            d.rappel_final,
            -(d.rank_ap_stage1 or 999),
            d.id,
        ),
    )
    return ordered[: max(0, int(limit))]


def plot_error_analysis(
    report: ErrorAnalysisReport,
    output_path: Path | None = None,
) -> Path:
    """Génère le graphique multi-panneaux d'analyse des erreurs (sous-groupes, étages, FAM, 6 cas)."""
    sns.set_theme(style="whitegrid", context="notebook")
    out = output_path or (FIGURES_DIR / "fig_evaluation_analyse_erreurs.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5))
    fig.suptitle(
        f"Analyse des erreurs : {report.model_name} (n={report.n_in_scope} dans le champ)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panneau 1 : Scores par sous-groupes clés (origine, renvoi, registre, difficulte, mono/multi)
    ax1 = axes[0, 0]
    key_axes = ("origine", "renvoi_externe", "registre", "difficulte", "mono_vs_multi")
    sub_rows = [r for r in report.subgroups if r.axe in key_axes]
    if sub_rows:
        y = np.arange(len(sub_rows))
        labels = [f"{r.axe}: {r.modalite} (n={r.n})" for r in sub_rows]
        h = 0.36
        ax1.barh(
            y - h / 2,
            [r.succes5_pct for r in sub_rows],
            height=h,
            color="#2b6cb0",
            label="Succès@5 (%)",
        )
        ax1.barh(
            y + h / 2,
            [r.rappel5_pct for r in sub_rows],
            height=h,
            color="#dd6b20",
            label="Rappel@5 (%)",
        )
        ax1.axvline(
            report.succes5_global_pct,
            color="#1a365d",
            linestyle="--",
            linewidth=1.1,
            label=f"Global S@5 ({report.succes5_global_pct:.1f}%)",
        )
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 105)
        ax1.set_xlabel("Score (%)")
        ax1.set_title("1. Scores par sous-groupe")
        ax1.legend(loc="lower right", fontsize=8, frameon=True)
    else:
        ax1.text(0.5, 0.5, "Aucun sous-groupe disponible", ha="center", va="center")
        ax1.set_axis_off()

    # Panneau 2 : Erreurs 1er étage vs 2e étage
    ax2 = axes[0, 1]
    sc = report.stage_comparison
    if sc is not None:
        cat_labels = [
            "Succès conservés\n(S1=1, S2=1)",
            "Gains 2e étage\n(S1=0 → S2=1)",
            "Régressions 2e étage\n(S1=1 → S2=0)",
            f"Erreur 1er étage\n(absent top-{sc.candidate_k})",
            f"Erreur 2e étage\n(dans top-{sc.candidate_k}, hors top-5)",
        ]
        cat_vals = [
            sc.n_succes_conserves,
            sc.n_gains_stage2,
            sc.n_regressions_stage2,
            sc.n_erreurs_stage1_absents_topk,
            sc.n_erreurs_stage2_presents_topk,
        ]
        cat_colors = ["#2f855a", "#3182ce", "#d69e2e", "#c53030", "#805ad5"]
        y2 = np.arange(len(cat_labels))
        bars = ax2.barh(y2, cat_vals, color=cat_colors)
        for bar, val in zip(bars, cat_vals):
            ax2.text(
                bar.get_width() + 0.4,
                bar.get_y() + bar.get_height() / 2,
                f"{val} ({100.0 * val / max(1, sc.n_in_scope):.1f}%)",
                va="center",
                fontsize=8.5,
            )
        ax2.set_yticks(y2)
        ax2.set_yticklabels(cat_labels, fontsize=8.5)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(cat_vals + [1]) * 1.32)
        ax2.set_xlabel("Nombre de questions")
        ax2.set_title(
            f"2. 1er étage ({sc.succes5_stage1_pct:.1f}%) vs 2e étage ({sc.succes5_stage2_pct:.1f}%)"
            f" | Rappel@{sc.candidate_k} S1 = {sc.recall_at_k_stage1_pct:.1f}%"
        )
    else:
        ax2.text(
            0.5,
            0.5,
            "Système mono-étage\n(pas de comparaison 1er vs 2e étage)",
            ha="center",
            va="center",
            fontsize=10,
        )
        ax2.set_title("2. Comparaison 1er étage vs 2e étage")
        ax2.set_xticks([])
        ax2.set_yticks([])

    # Panneau 3 : Stabilité sur les paires FAM
    ax3 = axes[1, 0]
    fam = report.family_stability
    if fam.n_paires > 0:
        fam_labels = [
            "Stables succès (2/2)",
            "Instables (1/2)",
            "Stables échec (0/2)",
        ]
        fam_vals = [fam.n_stable_succes, fam.n_instable, fam.n_stable_echec]
        fam_colors = ["#2f855a", "#dd6b20", "#c53030"]
        x3 = np.arange(len(fam_labels))
        bars3 = ax3.bar(x3, fam_vals, color=fam_colors, width=0.55)
        for bar, val in zip(bars3, fam_vals):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.25,
                f"{val}/{fam.n_paires}\n({100.0 * val / fam.n_paires:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax3.set_xticks(x3)
        ax3.set_xticklabels(fam_labels, fontsize=9)
        ax3.set_ylim(0, max(fam_vals + [1]) * 1.32)
        ax3.set_ylabel("Nombre de paires FAM")
        ax3.set_title(
            f"3. Stabilité sur {fam.n_paires} paires FAM "
            f"(Jaccard top-5 = {fam.jaccard_top5_moyen:.2f}, accord rang 1 = {fam.taux_accord_rang1_pct:.1f}%)"
        )
    else:
        ax3.text(0.5, 0.5, "Aucune paire FAM présente dans ce jeu", ha="center", va="center")
        ax3.set_title("3. Stabilité sur les paires FAM")
        ax3.set_xticks([])
        ax3.set_yticks([])

    # Panneau 4 : Répartition des 6 cas Succès@5 × Rappel@5
    ax4 = axes[1, 1]
    c6_labels = list(CASE_6_LABELS)
    c6_vals = [report.case_6_counts.get(lbl, 0) for lbl in c6_labels]
    c6_colors = ["#2f855a", "#3182ce", "#d69e2e", "#b7791f", "#dd6b20", "#c53030"]
    y4 = np.arange(len(c6_labels))
    bars4 = ax4.barh(y4, c6_vals, color=c6_colors)
    for bar, val in zip(bars4, c6_vals):
        ax4.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({100.0 * val / max(1, report.n_in_scope):.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax4.set_yticks(y4)
    ax4.set_yticklabels(c6_labels, fontsize=8.5)
    ax4.invert_yaxis()
    ax4.set_xlim(0, max(c6_vals + [1]) * 1.32)
    ax4.set_xlabel("Nombre de questions")
    ax4.set_title("4. Matrice 6 cas (Succès@5 × Rappel@5)")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def format_worst_cases_records(worst_cases: Sequence[QuestionDiagnostic]) -> list[dict[str, Any]]:
    """Convertit les pires cas en dictionnaires prêts pour un DataFrame ou un tableau Markdown."""
    records: list[dict[str, Any]] = []
    for d in worst_cases:
        records.append(
            {
                "id": d.id,
                "cas_6": d.case_6_final,
                "origine": d.origine,
                "registre": d.registre,
                "difficulte": d.difficulte,
                "famille_id": d.famille_id or "",
                "article_principal": d.article_principal,
                "articles_complementaires": list(d.articles_complementaires),
                "top5_final": list(d.top_k_final),
                "top5_etage1": list(d.top_k_stage1),
                "rang_ap_etage1": d.rank_ap_stage1,
                "succes5": round(d.succes_final * 100.0, 1),
                "rappel5": round(d.rappel_final * 100.0, 1),
                "s1": round(d.s1_final, 4),
                "delta_12": round(d.delta_12_final, 4),
                "diagnostic_etage": d.stage_error_category,
                "question": d.question,
            }
        )
    return records


def _assemble_report(
    diagnostics: Sequence[QuestionDiagnostic],
    *,
    model_name: str,
    stage1_name: str | None,
    top_k: int,
    candidate_k: int | None,
    axes: Sequence[str],
    worst_limit: int,
    figure_path: Path | None,
    save_figure: bool,
    extra_metadata: Mapping[str, Any] | None = None,
) -> ErrorAnalysisReport:
    """Agrège les diagnostics en ``ErrorAnalysisReport`` et génère la figure si demandé."""
    n = len(diagnostics)
    s5_global = round(100.0 * sum(d.succes_final for d in diagnostics) / n, 1) if n else 0.0
    r5_global = round(100.0 * sum(d.rappel_final for d in diagnostics) / n, 1) if n else 0.0

    case_counts = {lbl: 0 for lbl in CASE_6_LABELS}
    for d in diagnostics:
        case_counts[d.case_6_final] = case_counts.get(d.case_6_final, 0) + 1

    subgroups = compute_subgroup_scores(diagnostics, axes=axes)
    fam_summary = compute_family_stability(diagnostics)
    has_stage1 = candidate_k is not None and any(d.top_k_stage1 for d in diagnostics)
    stage_comp = (
        compute_stage_comparison(diagnostics, candidate_k=candidate_k)
        if has_stage1 and candidate_k is not None
        else None
    )
    worst = select_worst_cases(diagnostics, limit=worst_limit)

    report = ErrorAnalysisReport(
        model_name=model_name,
        stage1_name=stage1_name if has_stage1 else None,
        n_in_scope=n,
        top_k=top_k,
        succes5_global_pct=s5_global,
        rappel5_global_pct=r5_global,
        case_6_counts=case_counts,
        diagnostics=tuple(diagnostics),
        subgroups=tuple(subgroups),
        family_stability=fam_summary,
        stage_comparison=stage_comp,
        worst_cases=tuple(worst),
        extra_metadata=dict(extra_metadata or {}),
    )

    if save_figure:
        saved = plot_error_analysis(report, output_path=figure_path)
        report = ErrorAnalysisReport(
            model_name=report.model_name,
            stage1_name=report.stage1_name,
            n_in_scope=report.n_in_scope,
            top_k=report.top_k,
            succes5_global_pct=report.succes5_global_pct,
            rappel5_global_pct=report.rappel5_global_pct,
            case_6_counts=report.case_6_counts,
            diagnostics=report.diagnostics,
            subgroups=report.subgroups,
            family_stability=report.family_stability,
            stage_comparison=report.stage_comparison,
            worst_cases=report.worst_cases,
            figure_path=saved,
            extra_metadata=report.extra_metadata,
        )

    return report


def collect_diagnostics_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int | None = None,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> tuple[list[QuestionDiagnostic], int | None]:
    """Construit les ``QuestionDiagnostic`` depuis les lignes ``per_question`` d'un export JSON."""
    has_stage1 = any(bool(r.get("stage1_top15_numeros")) for r in rows)
    eff_cand_k: int | None = candidate_k
    if has_stage1 and eff_cand_k is None:
        max_len = max(len(r.get("stage1_top15_numeros") or ()) for r in rows)
        eff_cand_k = max_len if max_len > 0 else 15

    diagnostics: list[QuestionDiagnostic] = []
    for row in rows:
        if row.get("statut_champ") != "dans_le_champ" or row.get("article_principal") is None:
            continue

        ap = int(row["article_principal"])
        comps = tuple(int(c) for c in (row.get("articles_complementaires") or ()))
        top_final = tuple(int(n) for n in (row.get("top5_numeros") or ())[:top_k])
        scores_final = [float(s) for s in (row.get("top5_scores") or ())]
        s1_val = scores_final[0] if scores_final else 0.0
        delta_12 = (scores_final[0] - scores_final[1]) if len(scores_final) >= 2 else 0.0

        row_for_scoring = {"article_principal": ap, "articles_complementaires": list(comps)}
        s_final, r_final = score_question_top_k(row_for_scoring, top_final)
        case_final = str(
            row.get("case_6")
            or classify_case_6(
                s_final,
                r_final,
                refusal_threshold=refusal_threshold,
                acceptable_threshold=acceptable_threshold,
            )
        )
        rank_final = top_final.index(ap) + 1 if ap in top_final else None

        top_s1: tuple[int, ...] = ()
        s_s1: float | None = None
        r_s1: float | None = None
        rank_s1: int | None = None
        in_cand: bool | None = None
        stage_cat = "single_stage"

        raw_s1 = [int(n) for n in (row.get("stage1_top15_numeros") or ())]
        if raw_s1 and eff_cand_k is not None:
            top_s1 = tuple(raw_s1[:top_k])
            cand_s1 = set(raw_s1[:eff_cand_k])
            s_s1, r_s1 = score_question_top_k(row_for_scoring, top_s1)
            rank_s1 = raw_s1.index(ap) + 1 if ap in raw_s1 else None
            in_cand = ap in cand_s1
            stage_cat = _classify_stage_error(s_s1, s_final, in_cand)

        diagnostics.append(
            QuestionDiagnostic(
                id=str(row["id"]),
                question=str(row.get("question") or row["id"]),
                origine=str(row.get("origine") or "inconnu"),
                renvoi_externe=str(row.get("renvoi_externe") or "na"),
                registre=str(row.get("registre") or "non_renseigne"),
                difficulte=str(row.get("difficulte") or "non_renseigne"),
                type_question=str(row.get("type_question") or "non_renseigne"),
                theme_titre=str(row.get("theme_titre") or "non_renseigne"),
                famille_id=row.get("famille_id") or None,
                article_principal=ap,
                articles_complementaires=comps,
                top_k_final=top_final,
                succes_final=s_final,
                rappel_final=r_final,
                case_6_final=case_final,
                s1_final=s1_val,
                delta_12_final=delta_12,
                top_k_stage1=top_s1,
                succes_stage1=s_s1,
                rappel_stage1=r_s1,
                rank_ap_stage1=rank_s1,
                rank_ap_final=rank_final,
                in_stage1_candidates=in_cand,
                stage_error_category=stage_cat,
            )
        )

    return diagnostics, eff_cand_k


def run_error_analysis_from_json(
    results_json_path: Path,
    *,
    model_name: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int | None = None,
    axes: Sequence[str] = DEFAULT_SUBGROUP_AXES,
    worst_limit: int = 15,
    figure_path: Path | None = None,
    save_figure: bool = True,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> ErrorAnalysisReport:
    """Exécute l'analyse d'erreurs directement depuis ``resultats_bruts_test.json`` sans ré-inférence."""
    payload = json.loads(Path(results_json_path).read_text(encoding="utf-8"))
    models = payload.get("models")
    if not isinstance(models, Mapping) or not models:
        raise ValueError(f"Format JSON invalide ou champ 'models' vide dans {results_json_path}.")

    chosen_name = model_name or payload.get("metadata", {}).get("selected_model_label")
    if not chosen_name or chosen_name not in models:
        selected_keys = [k for k, v in models.items() if isinstance(v, Mapping) and v.get("is_selected")]
        if chosen_name is None and selected_keys:
            chosen_name = selected_keys[0]
        elif chosen_name is None:
            chosen_name = next(iter(models))
        else:
            raise ValueError(f"Modèle {chosen_name!r} introuvable dans {results_json_path}.")

    block = models[chosen_name]
    rows = block.get("per_question", [])
    diagnostics, eff_cand_k = collect_diagnostics_from_rows(
        rows,
        top_k=top_k,
        candidate_k=candidate_k,
        refusal_threshold=refusal_threshold,
        acceptable_threshold=acceptable_threshold,
    )
    return _assemble_report(
        diagnostics,
        model_name=str(chosen_name),
        stage1_name=f"Hybride 1er étage (top-{eff_cand_k})" if eff_cand_k else None,
        top_k=top_k,
        candidate_k=eff_cand_k,
        axes=axes,
        worst_limit=worst_limit,
        figure_path=figure_path,
        save_figure=save_figure,
        extra_metadata={"source_json": str(results_json_path)},
    )


def run_error_analysis(
    retriever: BaseRetriever,
    items: Sequence[Any],
    *,
    stage1_retriever: BaseRetriever | None = None,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int | None = None,
    axes: Sequence[str] = DEFAULT_SUBGROUP_AXES,
    worst_limit: int = 15,
    figure_path: Path | None = None,
    save_figure: bool = True,
    refusal_threshold: float = DEFAULT_RAPPEL_REFUSAL_THRESHOLD,
    acceptable_threshold: float = DEFAULT_RAPPEL_ACCEPTABLE_THRESHOLD,
) -> ErrorAnalysisReport:
    """Exécute l'analyse complète des erreurs (sous-groupes, FAM, 1er/2e étage, pires cas, figure)."""
    diagnostics, s1_ret, eff_cand_k = collect_question_diagnostics(
        retriever,
        items,
        stage1_retriever=stage1_retriever,
        top_k=top_k,
        candidate_k=candidate_k,
        refusal_threshold=refusal_threshold,
        acceptable_threshold=acceptable_threshold,
    )
    return _assemble_report(
        diagnostics,
        model_name=str(getattr(retriever, "name", type(retriever).__name__)),
        stage1_name=str(getattr(s1_ret, "name", type(s1_ret).__name__)) if s1_ret else None,
        top_k=top_k,
        candidate_k=eff_cand_k,
        axes=axes,
        worst_limit=worst_limit,
        figure_path=figure_path,
        save_figure=save_figure,
    )


def _build_cli_retriever(mode: str, candidate_k: int) -> BaseRetriever:
    """Construit un moteur prêt à indexer pour l'exécution manuelle en ligne de commande."""
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.representations import RepresentationConfig

    enriched_cfg = RepresentationConfig(
        include_metadata=True,
        remove_stop=True,
        use_stemming=True,
        normalize_numbers=True,
    )
    if mode == "bm25":
        return BM25Retriever("BM25 enrichi", rep_config=enriched_cfg)

    if mode == "reranker":
        from src.retrieval.selected_pipeline import (
            SelectedRetrievalConfig,
            build_selected_retrieval_pipeline,
        )

        pipeline = build_selected_retrieval_pipeline(
            SelectedRetrievalConfig(candidate_k=candidate_k)
        )
        return pipeline.rerank_retriever

    from src.retrieval.catalog import build_semantic_retriever
    from src.retrieval.fusion import WeightedMinMaxFusion
    from src.retrieval.hybrid import HybridRetriever

    sem_ret = build_semantic_retriever()
    hybrid = HybridRetriever(
        "Hybride (BM25 0.1 + E5)",
        retrievers=[
            BM25Retriever("BM25_sub", rep_config=enriched_cfg),
            sem_ret,
        ],
        fusion_strategy=WeightedMinMaxFusion(),
        weights=[0.1, 0.9],
        confidence_retriever_idx=1,
    )
    return hybrid


def _format_plain_table(
    records: Sequence[Any],
    columns: Sequence[str] | None = None,
) -> str:
    """Formate une table alignée en texte brut sans dépendance à pandas."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        if isinstance(rec, Mapping):
            rows.append(dict(rec))
        elif is_dataclass(rec):
            rows.append(asdict(rec))
        else:
            rows.append(dict(vars(rec)))
    if not rows:
        return ""
    cols = list(columns) if columns is not None else list(rows[0].keys())
    str_rows = [
        ["" if row.get(col) is None else str(row.get(col)) for col in cols]
        for row in rows
    ]
    widths = [
        max(len(col), *(len(r[idx]) for r in str_rows))
        for idx, col in enumerate(cols)
    ]
    header = "  ".join(col.ljust(widths[idx]) for idx, col in enumerate(cols))
    body = [
        "  ".join(val.ljust(widths[idx]) for idx, val in enumerate(r))
        for r in str_rows
    ]
    return "\n".join([header, *body])


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée CLI pour exécuter l'analyse d'erreurs et observer les graphiques."""
    import argparse

    from src.common.paths import DEFAULT_CORPUS_PATH, DEFAULT_TEST_PATH, DEFAULT_VALIDATION_PATH
    from src.retrieval.schemas import load_articles_dto

    parser = argparse.ArgumentParser(
        description="Analyse d'erreurs : sous-groupes, 16 paires FAM, 1er vs 2e étage, pires cas et graphique."
    )
    parser.add_argument(
        "--dataset",
        choices=("validation", "test"),
        default="validation",
        help="Jeu à analyser (défaut: validation ; test exige --allow-test-dataset).",
    )
    parser.add_argument(
        "--allow-test-dataset",
        action="store_true",
        help="Autorise explicitement la lecture de test.json lors de l'évaluation finale.",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "hybrid", "reranker"),
        default="bm25",
        help="Système à évaluer : bm25 (rapide ~2s), hybrid ou reranker (2 étages).",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--worst-limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None, help="Chemin du graphique PNG.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Ouvre automatiquement le graphique PNG généré.",
    )
    args = parser.parse_args(argv)

    data_path = DEFAULT_TEST_PATH if args.dataset == "test" else DEFAULT_VALIDATION_PATH
    out_fig = args.output or (FIGURES_DIR / f"fig_analyse_erreurs_{args.dataset}_{args.mode}.png")

    articles = load_articles_dto(DEFAULT_CORPUS_PATH)
    items = load_evaluation_questions(data_path, allow_test_dataset=args.allow_test_dataset)
    retriever = _build_cli_retriever(args.mode, candidate_k=args.candidate_k)
    retriever.index(articles)

    report = run_error_analysis(
        retriever,
        items,
        top_k=args.top_k,
        candidate_k=args.candidate_k if args.mode == "reranker" else None,
        worst_limit=args.worst_limit,
        figure_path=out_fig,
        save_figure=True,
    )

    print(
        f"\n=== {report.model_name} ({args.dataset}.json, n={report.n_in_scope} dans le champ) ==="
    )
    print(f"Succès@{report.top_k} global : {report.succes5_global_pct:.1f} %")
    print(f"Rappel@{report.top_k} global : {report.rappel5_global_pct:.1f} %")
    print(f"Matrice 6 cas       : {report.case_6_counts}")

    print("\n--- 1. Scores par sous-groupe ---")
    cols = ["axe", "modalite", "n", "succes5_pct", "rappel5_pct", "echec_franc_pct"]
    if report.stage_comparison is not None:
        cols.extend(["succes5_stage1_pct", "gain_succes5_pts"])
    print(_format_plain_table(report.subgroups, cols))

    print("\n--- 2. Stabilité sur les paires FAM ---")
    fam = report.family_stability
    if fam.n_paires > 0:
        print(
            f"Paires={fam.n_paires} | Stables succès (2/2)={fam.n_stable_succes} | "
            f"Instables (1/2)={fam.n_instable} | Stables échec (0/2)={fam.n_stable_echec} | "
            f"Jaccard top-5={fam.jaccard_top5_moyen:.3f} | Accord rang 1={fam.taux_accord_rang1_pct:.1f}%"
        )
        print(_format_plain_table(fam.paires))
    else:
        print("Aucune paire FAM dans ce jeu (les 16 paires FAM sont dans test.json).")

    if report.stage_comparison is not None:
        sc = report.stage_comparison
        print("\n--- 3. Erreurs 1er étage vs 2e étage ---")
        print(
            f"1er étage S@5={sc.succes5_stage1_pct:.1f}% (R@{sc.candidate_k}={sc.recall_at_k_stage1_pct:.1f}%) "
            f"-> 2e étage S@5={sc.succes5_stage2_pct:.1f}%"
        )
        print(
            f"Conservés={sc.n_succes_conserves} | Gains={sc.n_gains_stage2} | "
            f"Régressions={sc.n_regressions_stage2} | "
            f"Err. 1er étage (absent top-{sc.candidate_k})={sc.n_erreurs_stage1_absents_topk} | "
            f"Err. 2e étage (non promu)={sc.n_erreurs_stage2_presents_topk}"
        )

    print(f"\n--- 4. Top {len(report.worst_cases)} pires cas ---")
    worst_records = format_worst_cases_records(report.worst_cases)
    if worst_records:
        print(
            _format_plain_table(
                worst_records,
                ["id", "cas_6", "origine", "registre", "article_principal", "top5_final", "diagnostic_etage"],
            )
        )

    print(f"\nGraphique enregistré dans : {report.figure_path}")
    if args.show and report.figure_path is not None:
        if hasattr(os, "startfile"):
            os.startfile(str(report.figure_path))


__all__ = [
    "DEFAULT_SUBGROUP_AXES",
    "ErrorAnalysisReport",
    "FamilyPairRow",
    "FamilyStabilitySummary",
    "QuestionDiagnostic",
    "StageComparisonSummary",
    "SubgroupRow",
    "collect_diagnostics_from_rows",
    "collect_question_diagnostics",
    "compute_family_stability",
    "compute_stage_comparison",
    "compute_subgroup_scores",
    "format_worst_cases_records",
    "load_evaluation_questions",
    "main",
    "plot_error_analysis",
    "run_error_analysis",
    "run_error_analysis_from_json",
    "select_worst_cases",
]


if __name__ == "__main__":
    main()
