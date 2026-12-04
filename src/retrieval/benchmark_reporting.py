"""DTO de résultats et rendu CSV / Markdown pour la comparaison des modèles de plongements."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from src.retrieval.benchmark_catalog import (
    METHODOLOGICAL_JUSTIFICATION,
    MODEL_CARDS,
    REFERENCE_LEXICAL_ID,
)


@dataclass(frozen=True, slots=True)
class BenchmarkSystemResult:
    """Résultats complets (performance, incertitude et coûts) d'un système évalué."""

    system_id: str
    label: str
    category: str
    model_id: str
    licence: str
    usage_commercial: bool
    dimension: int | None
    taille_go_reference: float
    taille_cache_mo: float | None
    device_actif: str
    n_aveugle: int
    n_global: int
    succes5_aveugle: float
    succes5_aveugle_std: float
    ic95_succes5_aveugle_bas: float
    ic95_succes5_aveugle_haut: float
    rappel5_aveugle: float
    rappel5_aveugle_std: float
    ic95_rappel5_aveugle_bas: float
    ic95_rappel5_aveugle_haut: float
    succes5_global: float
    rappel5_global: float
    delta_bm25_enrichi_s5: float | None
    ic95_delta_bm25_s5_bas: float | None
    ic95_delta_bm25_s5_haut: float | None
    gain_bm25_s5_etabli: bool | None
    perte_bm25_s5_etablie: bool | None
    delta_bm25_enrichi_r5: float | None
    ic95_delta_bm25_r5_bas: float | None
    ic95_delta_bm25_r5_haut: float | None
    delta_e5_large_s5: float | None
    ic95_delta_e5_s5_bas: float | None
    ic95_delta_e5_s5_haut: float | None
    delta_hybride_e5_s5: float | None
    ic95_delta_hybride_s5_bas: float | None
    ic95_delta_hybride_s5_haut: float | None
    gain_hybride_s5_etabli: bool | None
    temps_indexation_s: float
    latence_moy_ms: float
    latence_mediane_ms: float
    latence_p95_ms: float
    latence_max_ms: float
    part_gt_10s_pct: float
    pretraitement: str
    source_citation: str
    notes: str
    donnees_entrainement: str = ""
    parametres: str = ""
    version_legere: str = ""
    model_card_url: str = ""


def _format_ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "N/A"
    return f"[{low:+.1f} ; {high:+.1f}]"


def _format_metric_ci(val: float, low: float, high: float) -> str:
    return f"{val:.1f} % [{low:.1f} ; {high:.1f}]"


def _format_significance_flag(gain_etabli: bool | None, perte_etablie: bool | None) -> str:
    if gain_etabli:
        return " (gain établi)"
    if perte_etablie:
        return " (perte établie)"
    return " (non établi)"


def render_csv(results: Sequence[BenchmarkSystemResult]) -> str:
    """Sérialise les résultats du benchmark en CSV UTF-8."""
    if not results:
        return ""
    rows = [asdict(r) for r in results]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def render_markdown_report(
    results: Sequence[BenchmarkSystemResult],
    metadata: Mapping[str, Any],
    comparaisons_cles: Mapping[str, Any] | None = None,
) -> str:
    """Génère le rapport Markdown comparatif (performances, coûts, fiches modèles et choix)."""
    lines: list[str] = [
        "# Comparaison des modèles de plongements pré-entraînés contre BM25",
        "",
        "Nous évaluons ici la recherche d'articles sur la loi n° 013-2026/ALP du 6 mai 2026 "
        "portant Code du travail au Burkina Faso (441 articles, promulguée par décret "
        "n° 2026-0613/PF du 25 mai 2026, publiée au Journal Officiel Spécial N°23 du 29 mai 2026). "
        "L'objectif est de comparer plusieurs modèles de plongements (embeddings, vecteurs numériques "
        "qui représentent le sens des phrases) face à BM25 (recherche statistique par mots-clés) "
        "et à notre chaîne hybride avec Cross-Encoder (modèle qui relit conjointement la question et "
        "chaque article candidat pour en affiner l'ordre).",
        "",
        f"- **Jeu évalué** : `validation.json` uniquement ({metadata['n_validation_total']} questions dont "
        f"{metadata['n_in_scope']} `dans_le_champ` et {metadata['n_aveugle']} `aveugle`, "
        f"contre {metadata['n_articles']} articles ; zéro accès à `test.json`).",
        f"- **Protocole et métriques** : validation croisée `StratifiedGroupKFold` à {metadata['n_splits']} plis "
        f"(80 % / 20 %, groupés par `famille_id`, graine `{metadata['random_state']}`). "
        "`Succès@5` mesure la part de questions dont l'article principal figure dans les 5 premiers résultats, "
        "et `Rappel@5` mesure la part moyenne de tous les articles attendus présents dans ces 5 résultats. "
        f"Les intervalles de confiance (IC 95 %) sont obtenus par bootstrap apparié tiré par famille "
        f"({metadata['bootstrap_iterations']} rééchantillonnages aléatoires avec remise de familles entières).",
        f"- **Matériel** : {metadata['hardware']}.",
        "",
        "## 1. Tableau comparatif (performance ± IC 95 % et coûts)",
        "",
        "| Système | Succès@5 aveugle (IC 95 %) | Rappel@5 aveugle (IC 95 %) | Écart vs BM25 enrichi (IC 95 %) | Taille réf. (cache) | Indexation | Latence moy / P95 | Licence (commercial) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ref_lexical_id = str(metadata.get("reference_lexicale") or REFERENCE_LEXICAL_ID)
    for r in results:
        if r.system_id == ref_lexical_id:
            delta_str = "Référence"
        elif r.delta_bm25_enrichi_s5 is None:
            delta_str = "N/A"
        else:
            flag = _format_significance_flag(r.gain_bm25_s5_etabli, r.perte_bm25_s5_etablie)
            delta_str = (
                f"{r.delta_bm25_enrichi_s5:+.1f} pts "
                f"{_format_ci(r.ic95_delta_bm25_s5_bas, r.ic95_delta_bm25_s5_haut)}{flag}"
            )
        cache_txt = f" ({r.taille_cache_mo:.0f} Mo)" if r.taille_cache_mo is not None else ""
        size_str = f"{r.taille_go_reference:.2f} Go{cache_txt}" if r.taille_go_reference >= 0.01 else "< 1 Mo"
        comm_str = "Oui" if r.usage_commercial else "**Non**"
        lines.append(
            f"| {r.label} | {_format_metric_ci(r.succes5_aveugle, r.ic95_succes5_aveugle_bas, r.ic95_succes5_aveugle_haut)} "
            f"| {_format_metric_ci(r.rappel5_aveugle, r.ic95_rappel5_aveugle_bas, r.ic95_rappel5_aveugle_haut)} "
            f"| {delta_str} | {size_str} | {r.temps_indexation_s:.2f} s "
            f"| {r.latence_moy_ms:.1f} / {r.latence_p95_ms:.1f} ms | {r.licence} ({comm_str}) |"
        )

    if comparaisons_cles:
        comparison_lines: list[str] = []
        for comp_key, comp_entry in comparaisons_cles.items():
            if not isinstance(comp_entry, Mapping):
                continue
            parts: list[str] = []
            for metric_key, metric_label in (
                ("succes5_aveugle", "Succès@5 aveugle"),
                ("rappel5_aveugle", "Rappel@5 aveugle"),
            ):
                delta_info = comp_entry.get(metric_key)
                if isinstance(delta_info, Mapping):
                    flag = _format_significance_flag(delta_info.get("gain_etabli"), delta_info.get("perte_etablie"))
                    parts.append(
                        f"{metric_label} : {delta_info['ecart_pts']:+.1f} pts "
                        f"{_format_ci(delta_info.get('ic95_bas'), delta_info.get('ic95_haut'))}{flag}"
                    )
            if parts:
                comp_label = str(comp_entry.get("label") or comp_key)
                comparison_lines.append(f"- **{comp_label}** : " + " ; ".join(parts) + ".")
        if comparison_lines:
            lines.extend(["", *comparison_lines])

    lines.extend(
        [
            "",
            "## 2. Fiches des modèles pré-entraînés (Annexe A)",
            "",
            "| Système | Modèle exact | Dim. | Prétraitement attendu | Citation / Source | Remarque |",
            "| :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
    )
    for r in results:
        dim_str = str(r.dimension) if r.dimension is not None else "Sans objet"
        lines.append(
            f"| {r.label} | `{r.model_id}` | {dim_str} | {r.pretraitement} | {r.source_citation} | {r.notes} |"
        )

    lines.extend(["", "### Fiches détaillées par modèle (critères de l'Annexe A)", ""])
    for r in results:
        card_fallback = MODEL_CARDS.get(r.system_id)
        donnees = r.donnees_entrainement or (card_fallback.donnees_entrainement if card_fallback else "") or "Non renseigné"
        params = r.parametres or (card_fallback.parametres if card_fallback else "") or "Non renseigné"
        legere = r.version_legere or (card_fallback.version_legere if card_fallback else "") or "Non renseigné"
        url = r.model_card_url or (card_fallback.model_card_url if card_fallback else "")
        cache_txt = f" ; cache mesuré : {r.taille_cache_mo:.1f} Mo" if r.taille_cache_mo is not None else ""
        size_txt = f"{r.taille_go_reference:.2f} Go" if r.taille_go_reference >= 0.01 else "< 1 Mo"
        comm_txt = "Oui" if r.usage_commercial else "Non"
        dim_txt = f" ; dim. {r.dimension}" if r.dimension is not None else ""
        card_link = f"[{r.source_citation}]({url})" if url else r.source_citation
        lines.extend(
            [
                f"#### {r.label} (`{r.model_id}`)",
                f"- **Données d'entraînement** : {donnees}.",
                f"- **Licence (usage commercial)** : {r.licence} ({comm_txt}).",
                f"- **Taille** : {params} ; référence disque : {size_txt}{dim_txt}{cache_txt}.",
                f"- **Temps sur notre machine** : indexation {r.temps_indexation_s:.2f} s ; latence moy {r.latence_moy_ms:.1f} ms / P95 {r.latence_p95_ms:.1f} ms (`{r.device_actif}`).",
                f"- **Prétraitement attendu** : {r.pretraitement}.",
                f"- **Version plus légère / alternative** : {legere}.",
                f"- **Source et fiche officielle (model card)** : {card_link}.",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Justification méthodologique",
            "",
            f"- **Transfert progressif et affinage** : {METHODOLOGICAL_JUSTIFICATION['pas_d_affinage_profond']}",
            f"- **Exclusion de `camembert-base` brut** : {METHODOLOGICAL_JUSTIFICATION['exclusion_camembert_brut']}",
            f"- **Strict respect du protocole** : {METHODOLOGICAL_JUSTIFICATION['protocole_validation_stricte']}",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "BenchmarkSystemResult",
    "render_csv",
    "render_markdown_report",
]
