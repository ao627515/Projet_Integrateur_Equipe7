"""Génération des graphiques statistiques comparant les moteurs sur validation.json."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Mapping

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_config"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.common.paths import FIGURES_DIR
from src.retrieval.evaluation import CASE_6_LABELS
from src.retrieval.refusal_benchmark import RefusalBenchmarkRow
from src.retrieval.schemas import CVSummaryDTO, RefusalReportDTO
from src.retrieval.tuning import TuningResult


def _short_model_label(name: str) -> str:
    return (
        name.replace(" (baseline officielle)", "")
        .replace("Modele ", "M")
        .replace("Ref ", "R")
        .replace("Reglage OOF : ", "OOF ")
        .replace("paraphrase-multilingual-", "multi-")
    )


def _save_figure(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _parse_kv_label(label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for match in re.finditer(r"([a-zA-Z0-9_]+)\s*=\s*([^,\s]+)", label):
        parsed[match.group(1)] = match.group(2)
    return parsed


def plot_model_comparison(
    summaries: Mapping[str, CVSummaryDTO],
    figures_dir: Path = FIGURES_DIR,
    ref_line_name: str = "Ref 1 : TF-IDF brut",
) -> Path:
    """Produit le graphique comparatif Succès@5 et Rappel@5 sur le sous-ensemble aveugle."""
    sns.set_theme(style="whitegrid", context="notebook")
    names = list(summaries.keys())
    labels = [_short_model_label(n) for n in names]
    y = np.arange(len(names))

    fig_h = max(5.2, 0.56 * len(names) + 1.2)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    h = 0.36
    s5_m = [summaries[n].succes5_aveugle_mean for n in names]
    s5_sd = [summaries[n].succes5_aveugle_std for n in names]
    r5_m = [summaries[n].rappel5_aveugle_mean for n in names]
    r5_sd = [summaries[n].rappel5_aveugle_std for n in names]
    max_bar = max([m + sd for m, sd in zip(s5_m, s5_sd)] + [m + sd for m, sd in zip(r5_m, r5_sd)] + [45.0])
    xlim_top = float(min(100.0, max(62.0, np.ceil((max_bar + 14.0) / 5.0) * 5.0)))

    ax.barh(y - h / 2, s5_m, height=h, xerr=s5_sd, capsize=3, label="Succès@5 aveugle (%)", color="#2b6cb0")
    ax.barh(y + h / 2, r5_m, height=h, xerr=r5_sd, capsize=3, label="Rappel@5 aveugle (%)", color="#dd6b20")
    if ref_line_name in summaries:
        ax.axvline(
            summaries[ref_line_name].rappel5_aveugle_mean,
            color="#4a5568",
            linestyle="--",
            linewidth=1.2,
            label=f"Meilleure ref. Rappel@5 ({summaries[ref_line_name].rappel5_aveugle_mean:.1f}%)",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xlim_top)
    ax.set_xlabel("Score moyen sur 5 plis StratifiedGroupKFold (%)")
    ax.set_title("Validation : comparaison des références et modèles candidats (sous-ensemble aveugle)")
    ax.legend(loc="upper right", frameon=True)
    return _save_figure(fig, figures_dir / "fig_modelisation_comparaison.png")


def plot_aveugle_vs_equipe(
    summaries: Mapping[str, CVSummaryDTO],
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Produit le graphique comparant Rappel@5 sur questions aveugle vs equipe."""
    sns.set_theme(style="whitegrid", context="notebook")
    names = list(summaries.keys())
    labels = [_short_model_label(n) for n in names]
    x = np.arange(len(names))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    r5_av = [summaries[n].rappel5_aveugle_mean for n in names]
    r5_eq = [summaries[n].rappel5_equipe_mean for n in names]
    max_y = max(r5_av + r5_eq + [36.0])
    ylim_top = float(min(100.0, max(48.0, np.ceil((max_y + 12.0) / 5.0) * 5.0)))
    ax.bar(x - w / 2, r5_av, width=w, label="Rappel@5 aveugle (principal)", color="#2f855a")
    ax.bar(x + w / 2, r5_eq, width=w, label="Rappel@5 equipe (secondaire)", color="#718096")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0, ylim_top)
    ax.set_ylabel("Rappel@5 moyen (%)")
    ax.set_title("Écart de performance entre questions aveugle et equipe")
    ax.legend(loc="upper left", frameon=True)
    return _save_figure(fig, figures_dir / "fig_modelisation_aveugle_vs_equipe.png")


def _select_hybrid_tuning_spec(
    tuning_results: Mapping[str, TuningResult],
) -> tuple[str | None, dict[str, list[tuple[float, float]]]]:
    """Retourne le nom et les courbes de la meilleure grille hybride disponible."""
    hybrid_entries: list[tuple[float, str, dict[str, list[tuple[float, float]]]]] = []
    for tname, tres in tuning_results.items():
        curves: dict[str, list[tuple[float, float]]] = {}
        for label, summary in tres.candidate_summaries:
            kv = _parse_kv_label(label)
            if "w_bm25" not in kv:
                continue
            mode = kv.get("mode", "rrf")
            series = f"RRF (k={kv['k']})" if mode == "rrf" and "k" in kv else "Weighted Min-Max"
            curves.setdefault(series, []).append((float(kv["w_bm25"]), summary.rappel5_aveugle_mean))
        if curves:
            hybrid_entries.append((tres.oof_summary.rappel5_aveugle_mean, tname, curves))
    if not hybrid_entries:
        return None, {}
    hybrid_entries.sort(key=lambda row: row[0], reverse=True)
    return hybrid_entries[0][1], hybrid_entries[0][2]


def plot_tuning_surfaces(
    tuning_results: Mapping[str, TuningResult],
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Produit la figure à 2 panneaux des surfaces de réglage BM25 (k1, b) et Hybride (mode, w)."""
    sns.set_theme(style="whitegrid", context="notebook")
    bm25_points: dict[tuple[float, float], float] = {}
    for tres in tuning_results.values():
        for label, summary in tres.candidate_summaries:
            kv = _parse_kv_label(label)
            if "k1" in kv and "b" in kv:
                bm25_points[(float(kv["k1"]), float(kv["b"]))] = summary.rappel5_aveugle_mean

    hybrid_title, hybrid_curves = _select_hybrid_tuning_spec(tuning_results)
    fig, (ax_bm25, ax_hyb) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    if bm25_points:
        k1_vals = sorted({k for k, _ in bm25_points})
        b_vals = sorted({b for _, b in bm25_points})
        grid = np.array([[bm25_points.get((k1, b), np.nan) for b in b_vals] for k1 in k1_vals])
        sns.heatmap(
            grid,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            xticklabels=[f"{b:.2f}" for b in b_vals],
            yticklabels=[f"{k1:.1f}" for k1 in k1_vals],
            cbar_kws={"label": "Rappel@5 aveugle (%)"},
            ax=ax_bm25,
        )
        ax_bm25.set_xlabel("Paramètre b")
        ax_bm25.set_ylabel("Paramètre k1")
        ax_bm25.set_title("Grille BM25 enrichi : Rappel@5 aveugle (%)")
    else:
        ax_bm25.text(0.5, 0.5, "Aucune grille BM25 disponible", ha="center", va="center")
        ax_bm25.set_axis_off()

    if hybrid_curves:
        palette = ["#2b6cb0", "#3182ce", "#63b3ed", "#dd6b20", "#2f855a"]
        best_pt: tuple[float, float, str] | None = None
        all_y: list[float] = []
        for idx, (series_name, pts) in enumerate(sorted(hybrid_curves.items())):
            pts_sorted = sorted(pts, key=lambda item: item[0])
            xs = [p[0] for p in pts_sorted]
            ys = [p[1] for p in pts_sorted]
            all_y.extend(ys)
            color = "#c53030" if "Weighted" in series_name else palette[idx % len(palette)]
            marker = "s" if "Weighted" in series_name else "o"
            ax_hyb.plot(xs, ys, marker=marker, linewidth=2.0, label=series_name, color=color)
            for w_val, score_val in pts_sorted:
                if best_pt is None or score_val > best_pt[1]:
                    best_pt = (w_val, score_val, series_name)
        if best_pt is not None:
            ax_hyb.scatter([best_pt[0]], [best_pt[1]], s=110, color="#c53030", zorder=5, edgecolor="white")
            x_min = min(w for pts in hybrid_curves.values() for w, _ in pts)
            x_max = max(w for pts in hybrid_curves.values() for w, _ in pts)
            if best_pt[0] <= x_min + 0.05:
                ha_align, dx = "left", 4
            elif best_pt[0] >= x_max - 0.05:
                ha_align, dx = "right", -4
            else:
                ha_align, dx = "center", 0
            ax_hyb.annotate(
                f"Optimum {best_pt[1]:.1f}% (w={best_pt[0]:.1f})",
                xy=(best_pt[0], best_pt[1]),
                xytext=(dx, 9),
                textcoords="offset points",
                ha=ha_align,
                fontsize=9,
                fontweight="bold",
                color="#9b2c2c",
            )
            ax_hyb.set_xlim(x_min - 0.03, x_max + 0.03)
        y_lo = max(0.0, float(np.floor((min(all_y) - 3.0) / 2.0) * 2.0))
        y_hi = min(100.0, float(np.ceil((max(all_y) + 3.0) / 2.0) * 2.0))
        short_hyb = _short_model_label(hybrid_title or "Hybride")
        ax_hyb.set_xlabel("Poids BM25 (w_bm25, complément second moteur)")
        ax_hyb.set_ylabel("Rappel@5 aveugle (%)")
        ax_hyb.set_title(f"{short_hyb} : fusion et w_bm25")
        ax_hyb.set_ylim(y_lo, y_hi)
        ax_hyb.legend(loc="lower right", frameon=True, fontsize=8.5)
    else:
        ax_hyb.text(0.5, 0.5, "Aucune grille Hybride disponible", ha="center", va="center")
        ax_hyb.set_axis_off()

    return _save_figure(fig, figures_dir / "fig_modelisation_tuning_surfaces.png")


def plot_matrix_and_refusal(
    summaries: Mapping[str, CVSummaryDTO],
    refusal_reports: Mapping[str, RefusalReportDTO],
    best_model_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Produit la figure à 2 panneaux : matrice à 6 cas du meilleur modèle et taux de refus OOF."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig_h = max(4.8, 0.44 * len(refusal_reports) + 1.1)
    fig, (ax_mat, ax_ref) = plt.subplots(1, 2, figsize=(12.2, fig_h))
    best_sum = summaries[best_model_name]
    case_counts = [best_sum.case_6_counts[c] for c in CASE_6_LABELS]
    case_short = [
        "S1 Complet\n(>=0.80)",
        "S1 Partiel\n(0.40-0.80)",
        "S1 Couv.Insuff\n(<=0.40)",
        "S0 Inversion\n(>=0.80)",
        "S0 Ambigu\n(0.40-0.80)",
        "S0 Echec\n(<=0.40)",
    ]
    colors_mat = ["#2f855a", "#d69e2e", "#c53030", "#805ad5", "#dd6b20", "#718096"]
    ax_mat.barh(np.arange(len(case_short)), case_counts, color=colors_mat)
    ax_mat.set_yticks(np.arange(len(case_short)))
    ax_mat.set_yticklabels(case_short)
    ax_mat.invert_yaxis()
    ax_mat.set_xlabel(f"Nombre de questions (sur {best_sum.n_in_scope})")
    ax_mat.set_title(f"Matrice à 6 cas ({_short_model_label(best_model_name)})")
    for idx, val in enumerate(case_counts):
        ax_mat.text(val + 1.0, idx, f"{val}", va="center", fontsize=9)

    ref_names = list(refusal_reports.keys())
    ref_labels = [_short_model_label(n) for n in ref_names]
    yr = np.arange(len(ref_names))
    hc_pct = [refusal_reports[n].refus_hors_champ_oof_pct for n in ref_names]
    fr_pct = [refusal_reports[n].faux_refus_oof_pct for n in ref_names]
    ax_ref.barh(yr - 0.18, hc_pct, height=0.34, label="Refus hors champ OOF (%)", color="#3182ce")
    ax_ref.barh(yr + 0.18, fr_pct, height=0.34, label="Faux refus OOF (%)", color="#e53e3e")
    ax_ref.axvline(80.0, color="#3182ce", linestyle="--", linewidth=1.1, label="Cible refus >= 80%")
    ax_ref.axvline(10.0, color="#e53e3e", linestyle=":", linewidth=1.1, label="Plafond faux refus <= 10%")
    ax_ref.set_yticks(yr)
    ax_ref.set_yticklabels(ref_labels)
    ax_ref.invert_yaxis()
    ax_ref.set_xlim(0, 95)
    ax_ref.set_xlabel("Taux hors-pli (%)")
    ax_ref.set_title("Calibration exploratoire du refus (hors-pli)")
    ax_ref.legend(loc="lower right", fontsize=8, frameon=True)
    return _save_figure(fig, figures_dir / "fig_modelisation_matrice_et_refus.png")


def generate_validation_figures(
    summaries: Mapping[str, CVSummaryDTO],
    refusal_reports: Mapping[str, RefusalReportDTO],
    best_model_name: str,
    figures_dir: Path = FIGURES_DIR,
    ref_line_name: str = "Ref 1 : TF-IDF brut",
    tuning_results: Mapping[str, TuningResult] | None = None,
) -> list[Path]:
    """Produit les figures statistiques PNG dans figures_dir et retourne leurs chemins."""
    paths = [
        plot_model_comparison(summaries, figures_dir=figures_dir, ref_line_name=ref_line_name),
        plot_aveugle_vs_equipe(summaries, figures_dir=figures_dir),
        plot_matrix_and_refusal(
            summaries, refusal_reports, best_model_name=best_model_name, figures_dir=figures_dir
        ),
    ]
    if tuning_results:
        paths.append(plot_tuning_surfaces(tuning_results, figures_dir=figures_dir))
    return paths


def plot_refusal_benchmark(
    rows: list[RefusalBenchmarkRow],
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Produit la figure d'ablation du refus : courbes ROC hors-pli et barres comparatives."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_roc, ax_bar) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    palette = ["#718096", "#dd6b20", "#3182ce", "#2f855a"]
    for idx, row in enumerate(rows):
        color = palette[idx % len(palette)]
        ax_roc.plot(
            row.fpr,
            row.tpr,
            linewidth=2.2,
            color=color,
            label=f"{row.method} (AUC={row.auc_roc_oof:.3f})",
        )
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#a0aec0", linewidth=1.0, label="Aléatoire (0.500)")
    ax_roc.axvline(0.10, color="#e53e3e", linestyle=":", linewidth=1.2, label="Plafond faux refus (10 %)")
    ax_roc.axhline(0.80, color="#2f855a", linestyle="--", linewidth=1.1, label="Cible refus HC (80 %)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("Taux de faux refus sur dans_le_champ (FPR)")
    ax_roc.set_ylabel("Taux de refus correct hors_champ (TPR)")
    ax_roc.set_title("Séparation ROC hors-pli : hors_champ vs dans_le_champ")
    ax_roc.legend(loc="lower right", fontsize=8, frameon=True)

    y = np.arange(len(rows))
    hc_vals = [r.refus_hors_champ_oof_pct for r in rows]
    fr_vals = [r.faux_refus_oof_pct for r in rows]
    dt_vals = [r.prudence_doute_oof_pct for r in rows]
    h = 0.25
    ax_bar.barh(y - h, hc_vals, height=h, color="#3182ce", label="Refus hors_champ (%)")
    ax_bar.barh(y, dt_vals, height=h, color="#d69e2e", label="Prudence doute (%)")
    ax_bar.barh(y + h, fr_vals, height=h, color="#e53e3e", label="Faux refus (%)")
    ax_bar.axvline(80.0, color="#3182ce", linestyle="--", linewidth=1.1)
    ax_bar.axvline(10.0, color="#e53e3e", linestyle=":", linewidth=1.1)
    for idx, r in enumerate(rows):
        ax_bar.text(r.refus_hors_champ_oof_pct + 1.2, idx - h, f"{r.refus_hors_champ_oof_pct:.1f}%", va="center", fontsize=8.5)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([r.method for r in rows])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 105)
    ax_bar.set_xlabel("Taux hors-pli (%)")
    ax_bar.set_title("Ablation de détection hors champ et zone de doute")
    ax_bar.legend(loc="lower right", fontsize=8, frameon=True)

    return _save_figure(fig, figures_dir / "fig_modelisation_refus_ablation.png")


def plot_refusal_3zones(
    row: RefusalBenchmarkRow,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Produit la figure à 2 panneaux des 3 zones : matrice 3×3 et distributions avec seuils."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_cm, ax_dist) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    if row.confusion_3x3:
        cm = np.asarray(row.confusion_3x3, dtype=int)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pcts = 100.0 * cm / row_sums
        sns.heatmap(
            pcts,
            annot=False,
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            cbar=False,
            ax=ax_cm,
            xticklabels=["Répondre", "Clarification", "Refus HC"],
            yticklabels=["Dans le champ", "Doute", "Hors champ"],
        )
        for r_idx in range(cm.shape[0]):
            for c_idx in range(cm.shape[1]):
                val = int(cm[r_idx, c_idx])
                pct = float(pcts[r_idx, c_idx])
                txt_color = "white" if pct >= 50.0 else "#1a202c"
                ax_cm.text(
                    c_idx + 0.5,
                    r_idx + 0.5,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=txt_color,
                )
        ax_cm.set_xlabel("Action décidée")
        ax_cm.set_ylabel("Statut réel")
        ax_cm.set_title(f"Matrice 3×3 : {row.method}")
    else:
        ax_cm.text(0.5, 0.5, "Matrice 3×3 indisponible", ha="center", va="center")
        ax_cm.set_axis_off()

    score_map = dict(row.oof_scores_by_statut)
    all_vals = [v for vals in score_map.values() for v in vals]
    if all_vals:
        lo, hi = float(min(all_vals)), float(max(all_vals))
        if row.tau_doute_med is not None and 0.0 <= lo and hi <= 1.0:
            bins = np.linspace(0.0, 1.0, 21)
        elif abs(hi - lo) < 1e-9:
            bins = np.linspace(lo - 0.5, hi + 0.5, 11)
        else:
            bins = np.linspace(lo, hi, 21)

        series_cfg = (
            ("dans_le_champ", "#2f855a", "Dans le champ"),
            ("doute", "#d69e2e", "Doute"),
            ("hors_champ", "#3182ce", "Hors champ"),
        )
        for st_key, color, label in series_cfg:
            vals = score_map.get(st_key, ())
            if not vals:
                continue
            ax_dist.hist(
                vals,
                bins=bins,
                density=True,
                alpha=0.35,
                color=color,
                edgecolor=color,
                linewidth=1.2,
                label=f"{label} (n={len(vals)})",
            )
        if row.tau_doute_med is not None:
            ax_dist.axvline(
                row.tau_doute_med,
                color="#d69e2e",
                linestyle="--",
                linewidth=1.8,
                label=f"τ_doute méd. = {row.tau_doute_med:.3f}",
            )
        if row.tau_refus_med is not None:
            ax_dist.axvline(
                row.tau_refus_med,
                color="#e53e3e",
                linestyle=":",
                linewidth=2.0,
                label=f"τ_refus méd. = {row.tau_refus_med:.3f}",
            )
        ax_dist.set_xlabel(
            "Probabilité OOF P(hors_champ)" if row.tau_doute_med is not None else "Score OOF (-s1)"
        )
        ax_dist.set_ylabel("Densité")
        ax_dist.set_title("Séparation des 3 statuts et seuils médians")
        ax_dist.legend(loc="upper center", fontsize=8, frameon=True)
    else:
        ax_dist.text(0.5, 0.5, "Scores OOF indisponibles", ha="center", va="center")
        ax_dist.set_axis_off()

    return _save_figure(fig, figures_dir / "fig_modelisation_refus_3zones.png")


__all__ = [
    "generate_validation_figures",
    "plot_aveugle_vs_equipe",
    "plot_matrix_and_refusal",
    "plot_model_comparison",
    "plot_refusal_3zones",
    "plot_refusal_benchmark",
    "plot_tuning_surfaces",
]
