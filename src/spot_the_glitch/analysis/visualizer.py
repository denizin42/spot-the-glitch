"""Visualizers, notebook plotting utilities, and table generators for UISE 2027."""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.error_analyzer import FailureReport


def _short_model_label(model_name: str) -> str:
    """Shorten verbose HF model IDs in tables and plot labels for readability."""

    def _replace_probe(match: re.Match[str]) -> str:
        inner = match.group(1).lower()
        if "siglip" in inner and "clip" in inner:
            return "CLIP+SigLIP (1280d)"
        if "siglip" in inner:
            return "SigLIP-base-p16"
        return "CLIP ViT-B/32"

    return re.sub(r"clip-linear-probe\(([^)]*)\)", _replace_probe, model_name)


_SHORT_CATEGORY_NAMES: Dict[str, str] = {
    "clipping": "Clipping",
    "animation_pose": "Animation / Pose",
    "texture": "Texture",
    "ui": "UI / HUD",
    "other": "Other Glitch",
    "clean": "Clean",
}


def build_comparison_dataframe(benchmark_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a structured pandas DataFrame comparing model accuracy, FPR, F1, and cost."""
    rows = []
    for res in benchmark_results:
        fpr = res.get("false_positive_rate", 0.0)
        rows.append(
            {
                "Model / Baseline": _short_model_label(str(res.get("model", "Unknown"))),
                "Paradigm": res.get("paradigm", "zero-shot"),
                "Accuracy (%)": round(res.get("accuracy", 0.0) * 100.0, 2),
                "FPR (%)": round(fpr * 100.0, 2),
                "FPR < 5%?": "PASS" if fpr < 0.05 else "FAIL",
                "FNR (%)": round(res.get("false_negative_rate", 0.0) * 100.0, 2),
                "Precision": round(res.get("precision", 0.0), 3),
                "Recall": round(res.get("recall", 0.0), 3),
                "F1": round(res.get("f1", 0.0), 3),
                "Cost / 1k Images ($)": round(res.get("cost_per_image_usd", 0.0) * 1000.0, 4),
            }
        )
    return pd.DataFrame(rows)


def build_taxonomy_matrix_dataframe(
    reports_by_model: Dict[str, FailureReport],
    drop_empty: bool = True,
) -> pd.DataFrame:
    """Build a compact Model x Category recall matrix (%) instead of stacked long tables."""
    if not reports_by_model:
        return pd.DataFrame()

    first_report = next(iter(reports_by_model.values()))
    active_cats = [
        (cat_key, stats.get("total", 0))
        for cat_key, stats in first_report.category_stats.items()
        if not drop_empty or stats.get("total", 0) > 0
    ]

    rows = []
    for model_label, report in reports_by_model.items():
        row: Dict[str, Any] = {"Model / Paradigm": _short_model_label(model_label)}
        recalls: List[float] = []
        for cat_key, total in active_cats:
            rec_pct = round(report.category_stats.get(cat_key, {}).get("recall", 0.0) * 100.0, 1)
            short_cat = _SHORT_CATEGORY_NAMES.get(cat_key, cat_key)
            row[f"{short_cat} (n={total}) %"] = rec_pct
            recalls.append(rec_pct)
        row["Macro Avg Recall (%)"] = round(sum(recalls) / max(1, len(recalls)), 1)
        row["Missed (FN)"] = len(report.false_negative_samples)
        row["False Alarms (FP)"] = len(report.false_positive_samples)
        rows.append(row)

    return pd.DataFrame(rows)


def plot_dataset_gallery(
    samples: List[Any], max_samples: int = 8, cols: int = 4
) -> matplotlib.figure.Figure:
    """Plot a grid of gameplay screenshots with their ground-truth glitch labels."""
    subset = samples[:max_samples]
    n = len(subset)
    rows = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < n:
            sample = subset[idx]
            img = sample.load_image()
            ax.imshow(img)
            status = "GLITCH" if sample.is_glitched else "CLEAN"
            color = "#d62728" if sample.is_glitched else "#2ca02c"
            ax.set_title(
                f"{sample.sample_id}\n[{status}: {sample.glitch_type.display_name}]",
                fontsize=9,
                fontweight="bold",
                color=color,
            )
            ax.axis("off")
        else:
            ax.axis("off")

    fig.suptitle(
        "Gameplay Visual QA Samples (Clean vs. 4 Glitch Categories)", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    return fig


def plot_clip_probe_scaling(split_results: List[Dict[str, Any]]) -> matplotlib.figure.Figure:
    """Plot frozen-backbone linear-probe Accuracy, F1, and FPR across training split sizes."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in split_results:
        label = _short_model_label(str(row.get("model", "CLIP ViT-B/32")))
        grouped.setdefault(label, []).append(row)

    backbone_names = list(grouped.keys()) or ["CLIP ViT-B/32"]
    n_panels = len(backbone_names)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(7.0 if n_panels == 1 else 6.2 * n_panels, 4.4), sharey=True
    )
    axes_list = [axes] if n_panels == 1 else list(axes)

    for ax, backbone in zip(axes_list, backbone_names):
        rows = sorted(grouped.get(backbone, []), key=lambda r: r.get("split", 0.0))
        splits = [r.get("split", 0.0) * 100.0 for r in rows]
        accs = [r.get("accuracy", 0.0) * 100.0 for r in rows]
        fprs = [r.get("false_positive_rate", 0.0) * 100.0 for r in rows]
        f1s = [r.get("f1", 0.0) * 100.0 for r in rows]

        ax.plot(splits, accs, marker="o", linewidth=2, label="Accuracy (%)")
        ax.plot(splits, f1s, marker="s", linewidth=2, linestyle="--", label="F1 Score (%)")
        ax.plot(
            splits, fprs, marker="^", linewidth=2, color="#d62728", label="False Positive Rate (FPR %)"
        )
        ax.axhline(
            5.0, color="#d62728", linestyle=":", alpha=0.7, label="5% FPR Alert-Fatigue Threshold"
        )
        ax.set_xlabel("Training Data Split (%)", fontsize=10)
        ax.set_title(
            "RQ1: CLIP Linear-Probe Performance vs. Labeled Training Split"
            if n_panels == 1
            else f"{backbone} (Frozen Backbone)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylim(-5, 105)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8.5)

    axes_list[0].set_ylabel("Percentage (%)", fontsize=10)
    if n_panels > 1:
        fig.suptitle(
            "RQ1: Frozen-Weight Linear-Probe Scaling (CLIP ViT-B/32 vs. SigLIP-base-p16)",
            fontsize=12,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters in table cells."""
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def _plot_acc_f1_fpr_bars(
    ax: Any,
    x: np.ndarray,
    accs: List[float],
    f1s: List[float],
    fprs: List[float],
    width: float = 0.25,
) -> Tuple[Any, Any, Any]:
    """Render grouped Accuracy, F1, and FPR bars with the 5% Max FPR target line."""
    b_acc = ax.bar(x - width, accs, width, label="Accuracy (%)", color="#1f77b4")
    b_f1 = ax.bar(x, f1s, width, label="F1 Score (%)", color="#2ca02c")
    b_fpr = ax.bar(x + width, fprs, width, label="False Positive Rate (%)", color="#d62728")
    ax.axhline(5.0, color="#d62728", linestyle="--", linewidth=1.25, label="5% Max FPR Target")
    return b_acc, b_f1, b_fpr


def plot_model_comparison(benchmark_results: List[Dict[str, Any]]) -> matplotlib.figure.Figure:
    """Plot grouped bar chart comparing Accuracy, F1, and FPR across baselines and VLM paradigms."""
    labels = [
        f"{_short_model_label(str(r.get('model', 'Model')))}\n({r.get('paradigm', '')})"
        for r in benchmark_results
    ]
    accs = [r.get("accuracy", 0.0) * 100.0 for r in benchmark_results]
    f1s = [r.get("f1", 0.0) * 100.0 for r in benchmark_results]
    fprs = [r.get("false_positive_rate", 0.0) * 100.0 for r in benchmark_results]

    x = np.arange(len(labels))

    fig_w = max(10.2, 1.15 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 5.2 if len(labels) > 6 else 4.8))
    _plot_acc_f1_fpr_bars(ax, x, accs, f1s, fprs)

    ax.set_xticks(x)
    if len(labels) > 6:
        ax.set_xticklabels(labels, fontsize=8.5, rotation=22, ha="right")
    else:
        ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_ylim(0, 122)
    ax.set_title(
        "RQ1 & RQ2: CLIP Baseline vs. VLM Prompting Paradigms", fontsize=11, fontweight="bold"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def plot_cost_vs_accuracy_pareto(
    benchmark_results: List[Dict[str, Any]],
) -> matplotlib.figure.Figure:
    """Plot Cost ($ per 1k images) vs. Accuracy (%) Pareto frontier without overlapping labels."""
    markers = ["o", "s", "D", "^", "v", "P", "X", "*", "h", "d"]

    points = [
        (
            r.get("cost_per_image_usd", r.get("cost_per_image", 0.0)) * 1000.0,
            r.get("accuracy", 0.0) * 100.0,
            f"{_short_model_label(str(r.get('model', 'Model')))} ({r.get('paradigm', '')})",
            str(r.get("paradigm", "")),
        )
        for r in benchmark_results
    ]
    n_pts = len(points)
    n_legend_rows = max(1, (n_pts + 1) // 2)
    fig_h = 5.4 + 0.28 * max(0, n_legend_rows - 2)
    fig, ax = plt.subplots(figsize=(8.8 if n_pts > 6 else 7.6, fig_h))

    max_cost = max((p[0] for p in points), default=0.1)
    x_span = max(0.05, max_cost)

    # Scatter in original order so legend order matches benchmark_results
    for idx, (cost_1k, acc, full_label, _paradigm) in enumerate(points):
        marker = markers[idx % len(markers)]
        ax.scatter(cost_1k, acc, s=95, marker=marker, label=full_label, zorder=3)

    # Sort bottom-to-top within horizontal clusters so leader lines never cross or overlap
    cluster_width = max(x_span * 0.14, 1e-6)
    indexed_sorted = sorted(
        enumerate(points),
        key=lambda item: (round(item[1][0] / cluster_width), item[1][1]),
    )
    placed_labels: List[Tuple[float, float]] = []
    min_y_gap = 6.4
    max_label_y = 100.0

    for _idx, (cost_1k, acc, _full_label, paradigm) in indexed_sorted:
        near_right = max_cost > 0 and cost_1k > 0.65 * max_cost
        ha = "right" if near_right else "left"
        label_x = cost_1k - x_span * 0.045 if near_right else cost_1k + x_span * 0.045
        label_y = acc

        # Shift upward if any previously placed label in the same horizontal cluster is too close
        x_thresh = 0.24 if near_right else 0.15
        while any(
            abs(cost_1k - px) / x_span < x_thresh and abs(label_y - py) < min_y_gap
            for px, py in placed_labels
        ):
            label_y += min_y_gap

        max_label_y = max(max_label_y, label_y)
        short_tag = f"{paradigm} ({acc:.1f}%)" if paradigm else f"{acc:.1f}%"
        ax.annotate(
            short_tag,
            xy=(cost_1k, acc),
            xytext=(label_x, label_y),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=8.3,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.75, "alpha": 0.75},
        )
        placed_labels.append((cost_1k, label_y))

    x_pad = max(0.015, x_span * 0.16)
    ax.set_xlim(-x_pad * 0.6, max_cost + x_pad)
    ax.set_ylim(0, max(104.0, max_label_y + 6.0))
    ax.set_xlabel("Inference Cost per 1,000 Images ($ USD)", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=8.2,
        frameon=True,
    )
    ax.set_title(
        "RQ2: Cost vs. Detection Accuracy Trade-Off",
        fontsize=11.5,
        fontweight="bold",
        pad=12 + 15 * n_legend_rows,
    )
    fig.tight_layout()
    return fig


def plot_taxonomy_recall(reports_by_model: Dict[str, FailureReport]) -> matplotlib.figure.Figure:
    """Plot detection recall (%) across the 4 glitch taxonomy categories for each evaluated model."""
    model_names = list(reports_by_model.keys())
    first_report = next(iter(reports_by_model.values()))
    categories = [
        stats.get("display_name", k).replace(" / ", "\n")
        for k, stats in first_report.category_stats.items()
    ]
    cat_keys = list(first_report.category_stats.keys())

    x = np.arange(len(categories))
    width = 0.8 / max(1, len(model_names))

    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    for idx, model_name in enumerate(model_names):
        rep = reports_by_model[model_name]
        recalls = [rep.category_stats.get(k, {}).get("recall", 0.0) * 100.0 for k in cat_keys]
        offset = (idx - (len(model_names) - 1) / 2.0) * width
        short_name = _short_model_label(model_name)
        ax.bar(x + offset, recalls, width, label=short_name)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.5)
    ax.set_ylabel("Detection Recall (%)", fontsize=10)
    ax.set_ylim(0, 126)
    ax.set_title(
        "RQ3: Glitch Detection Recall Across the Glitch Taxonomy",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True)
    fig.tight_layout()
    return fig


def plot_tuning_progression(ablation_rows: List[Dict[str, Any]]) -> matplotlib.figure.Figure:
    """Plot step-by-step tuning progression with explicit ΔAcc and ΔFPR vs. row 0 baseline."""
    base_acc = float(ablation_rows[0].get("accuracy", 0.0)) * 100.0 if ablation_rows else 0.0
    base_fpr = float(ablation_rows[0].get("false_positive_rate", 0.0)) * 100.0 if ablation_rows else 0.0

    stages = []
    for i, r in enumerate(ablation_rows):
        label = str(r.get("stage", f"Step {i}"))
        if i > 0:
            d_acc = float(r.get("accuracy", 0.0)) * 100.0 - base_acc
            d_fpr = float(r.get("false_positive_rate", 0.0)) * 100.0 - base_fpr
            label = f"{label}\n(ΔAcc {d_acc:+.1f}%, ΔFPR {d_fpr:+.1f}%)"
        stages.append(label)

    accs = [float(r.get("accuracy", 0.0)) * 100.0 for r in ablation_rows]
    f1s = [float(r.get("f1", 0.0)) * 100.0 for r in ablation_rows]
    fprs = [float(r.get("false_positive_rate", 0.0)) * 100.0 for r in ablation_rows]

    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(max(10.8, 1.75 * len(stages)), 5.3))
    b_acc, b_f1, b_fpr = _plot_acc_f1_fpr_bars(ax, x, accs, f1s, fprs)

    for bars in (b_acc, b_f1, b_fpr):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        stages,
        fontsize=8.2,
        rotation=14 if len(stages) > 4 else 0,
        ha="right" if len(stages) > 4 else "center",
    )
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_ylim(0, 118)
    ax.set_title(
        "Controlled Tuning Progression & Deltas vs. Baseline (Accuracy, F1, FPR)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def plot_all_vs_all_matrix(
    stage1_standalone: Dict[str, Dict[str, float]],
    stage2_standalone: Dict[str, Dict[str, float]],
    fsm_matrix_df: pd.DataFrame,
) -> matplotlib.figure.Figure:
    """Plot an All-vs-All 2D Comparison Heatmap (Stage 1 Local x Stage 2 Cloud VLM).

    Top row = standalone cloud VLMs (no Stage 1); left column = standalone local probes
    (no Stage 2); interior cells = Two-Tier FSM combinations. Colored by F1 with crisp
    borders highlighting every cell that achieves FPR < 5%.
    """
    from matplotlib.patches import Rectangle

    row_labels = ["None (Standalone VLM)", *list(stage1_standalone.keys())]
    col_labels = ["None (Standalone Local)", *list(stage2_standalone.keys())]

    n_rows, n_cols = len(row_labels), len(col_labels)
    f1_grid = np.full((n_rows, n_cols), np.nan, dtype=float)
    text_grid: List[List[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    pass_grid = np.zeros((n_rows, n_cols), dtype=bool)

    best_cell: Optional[Tuple[int, int]] = None
    best_score = (-1, -1.0)

    def _consider_best(r_i: int, c_j: int, fpr_pct: float, f1_val: float) -> None:
        nonlocal best_cell, best_score
        score = (1 if fpr_pct < 5.0 else 0, f1_val)
        if score > best_score:
            best_score = score
            best_cell = (r_i, c_j)

    # Top row: Standalone VLMs
    for c_idx, s2_name in enumerate(col_labels[1:], start=1):
        m = stage2_standalone[s2_name]
        acc, fpr, f1 = m["accuracy"] * 100.0, m["false_positive_rate"] * 100.0, m["f1"]
        f1_grid[0, c_idx] = f1
        pass_grid[0, c_idx] = fpr < 5.0
        text_grid[0][c_idx] = f"{acc:.1f}%\nFPR {fpr:.1f}%"
        _consider_best(0, c_idx, fpr, f1)

    # Left column: Standalone Local Probes
    for r_idx, s1_name in enumerate(row_labels[1:], start=1):
        m = stage1_standalone[s1_name]
        acc, fpr, f1 = m["accuracy"] * 100.0, m["false_positive_rate"] * 100.0, m["f1"]
        f1_grid[r_idx, 0] = f1
        pass_grid[r_idx, 0] = fpr < 5.0
        text_grid[r_idx][0] = f"{acc:.1f}%\nFPR {fpr:.1f}%"
        _consider_best(r_idx, 0, fpr, f1)

    # Interior grid: Two-Tier FSM combinations
    row_index = {name: i for i, name in enumerate(row_labels)}
    col_index = {name: j for j, name in enumerate(col_labels)}
    for _, row in fsm_matrix_df.iterrows():
        r_i = row_index.get(str(row["Stage 1 (Local)"]))
        c_j = col_index.get(str(row["Stage 2 (VLM)"]))
        if r_i is None or c_j is None:
            continue
        acc = float(row["Acc (%)"])
        fpr = float(row["FPR (%)"])
        f1 = float(row["F1"])
        f1_grid[r_i, c_j] = f1
        passed = fpr < 5.0
        pass_grid[r_i, c_j] = passed
        text_grid[r_i][c_j] = f"{acc:.1f}%\nFPR {fpr:.1f}%"
        _consider_best(r_i, c_j, fpr, f1)

    fig, ax = plt.subplots(figsize=(max(10.0, 1.05 * n_cols), max(5.8, 0.82 * n_rows)))
    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad(color="#f0f0f0")
    im = ax.imshow(f1_grid, cmap=cmap, vmin=0.45, vmax=0.95, aspect="auto")

    for r_i in range(n_rows):
        for c_j in range(n_cols):
            txt = text_grid[r_i][c_j]
            if not txt:
                ax.text(c_j, r_i, "—", ha="center", va="center", color="#999999", fontsize=9)
                continue
            val = f1_grid[r_i, c_j]
            is_best = best_cell == (r_i, c_j)
            if is_best:
                txt = f"★ {txt}"
            text_color = "white" if (not np.isnan(val) and val >= 0.80) else "#111111"
            ax.text(
                c_j,
                r_i,
                txt,
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold" if (is_best or pass_grid[r_i, c_j]) else "normal",
                color=text_color,
            )
            if is_best:
                ax.add_patch(
                    Rectangle((c_j - 0.48, r_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#d97706", lw=2.6)
                )
            elif pass_grid[r_i, c_j]:
                ax.add_patch(
                    Rectangle((c_j - 0.48, r_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#15803d", lw=1.4)
                )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9.5, rotation=24, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.set_xlabel("Stage 2 Cloud VLM (Left Col = Standalone Local Probe)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Stage 1 Local Gate (Top Row = Standalone VLM)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "All-vs-All Comparison Matrix: Accuracy & FPR (Color = F1 | Green Box = <5% FPR | ★ = Best)",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cbar.set_label("F1 Score", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    fig.tight_layout(pad=0.6)
    return fig


def plot_fsm_triage_and_matrix(
    end_state_counts: Dict[str, int],
    fsm_matrix_df: pd.DataFrame,
    top_k: int = 8,
    confusion_counts: Optional[Dict[str, int]] = None,
) -> matplotlib.figure.Figure:
    """Plot a 2-panel visual summary for Step 7A: FSM System Outputs + Top Stage 1 x Stage 2 Combos."""
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.08, 1.55]}
    )

    # Left Panel: FSM System Outputs Horizontal Bar (with optional ground-truth confusion overlay)
    state_order = ["VERIFIED_CLEAN", "FLAGGED_GLITCH", "SUPPRESSED_ALERT", "QUARANTINED_ERROR"]
    state_labels = {
        "VERIFIED_CLEAN": "Predicted Clean\n(FSM: Verified Clean)",
        "FLAGGED_GLITCH": "Predicted Glitch\n(FSM: Flagged Glitch)",
        "SUPPRESSED_ALERT": "Suppressed Alert\n(Below Conf. Gate)",
        "QUARANTINED_ERROR": "Quarantined Error",
    }
    state_colors = {
        "VERIFIED_CLEAN": "#2ca02c",
        "FLAGGED_GLITCH": "#1f77b4",
        "SUPPRESSED_ALERT": "#ff7f0e",
        "QUARANTINED_ERROR": "#d62728",
    }
    counts = [int(end_state_counts.get(s, 0)) for s in state_order]
    total = max(1, sum(counts))
    y_pos = np.arange(len(state_order))
    bars = ax_left.barh(y_pos, counts, color=[state_colors[s] for s in state_order], height=0.55)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels([state_labels[s] for s in state_order], fontsize=8.5)
    ax_left.invert_yaxis()
    ax_left.set_xlabel("Screenshots (Count)", fontsize=9.5)
    ax_left.set_xlim(0, max(counts, default=1) * (1.72 if confusion_counts else 1.40) + 1)
    ax_left.set_title("Best Two-Tier FSM System Outputs", fontsize=10.5, fontweight="bold")
    ax_left.grid(axis="x", linestyle="--", alpha=0.4)
    for state_key, bar, cnt in zip(state_order, bars, counts):
        suffix = ""
        if confusion_counts:
            if state_key == "VERIFIED_CLEAN":
                suffix = f" [TN={confusion_counts.get('tn', 0)}, FN={confusion_counts.get('fn', 0)}]"
            elif state_key == "FLAGGED_GLITCH":
                suffix = f" [TP={confusion_counts.get('tp', 0)}, FP={confusion_counts.get('fp', 0)}]"
        ax_left.annotate(
            f"{cnt} ({cnt / total * 100.0:.1f}%){suffix}",
            xy=(cnt, bar.get_y() + bar.get_height() / 2.0),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
        )

    # Right Panel: Top Stage 1 x Stage 2 Combinations (Accuracy & F1 with FPR + Cost tags)
    top_df = fsm_matrix_df.head(top_k).copy()
    combo_labels = [
        f"{row['Stage 1 (Local)']}  →  {row['Stage 2 (VLM)']}"
        for _, row in top_df.iterrows()
    ]
    y_c = np.arange(len(combo_labels))
    accs = top_df["Acc (%)"].astype(float).tolist()
    bar_colors = [
        "#1b9e77" if str(row.get("<5% FPR", "No")) == "Yes" else "#999999"
        for _, row in top_df.iterrows()
    ]
    c_bars = ax_right.barh(y_c, accs, color=bar_colors, height=0.58)
    ax_right.set_yticks(y_c)
    ax_right.set_yticklabels(combo_labels, fontsize=8.3)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("End-to-End Accuracy (%)", fontsize=9.5)
    ax_right.set_xlim(0, 105)
    ax_right.set_xticks([0, 20, 40, 60, 80, 100])
    ax_right.set_title(
        f"Top {len(combo_labels)} Two-Tier FSM Combinations (Green = Meets <5% FPR)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_right.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, (_, row) in zip(c_bars, top_df.iterrows()):
        w = bar.get_width()
        tag = f"Acc {row['Acc (%)']:.1f}% | FPR {row['FPR (%)']:.1f}% | F1 {row['F1']:.2f} | ${row['Est. $/1k']:.2f}/1k"
        inside = w >= 60.0
        ax_right.annotate(
            tag,
            xy=(w, bar.get_y() + bar.get_height() / 2.0),
            xytext=(-6, 0) if inside else (4, 0),
            textcoords="offset points",
            va="center",
            ha="right" if inside else "left",
            fontsize=7.6,
            color="white" if inside else "#111111",
            fontweight="bold" if (inside or bar is c_bars[0]) else "normal",
        )

    fig.tight_layout()
    return fig


def generate_uise_latex_table(benchmark_results: List[Dict[str, Any]]) -> str:
    r"""Generate LaTeX table code for UISE 2027 paper submission comparing models and baselines.

    Columns: Model | Type | Acc (%) | FPR (%) | F1 | Cost / 1k Img ($)
    """
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Glitch Detection Benchmark: Vision-Language Models vs. Lightweight CLIP Baseline}",
        r"\label{tab:glitch_benchmark}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Model / Baseline} & \textbf{Paradigm} & \textbf{Acc (\%)} & \textbf{FPR (\%)} & \textbf{F1} & \textbf{Cost / 1k (\$)} \\",
        r"\midrule",
    ]

    for res in benchmark_results:
        name = _escape_latex(_short_model_label(str(res.get("model", "Unknown"))))
        paradigm = _escape_latex(str(res.get("paradigm", "Zero-Shot")))
        acc = f"{res.get('accuracy', 0.0) * 100:.1f}"
        fpr = f"{res.get('false_positive_rate', 0.0) * 100:.1f}"
        f1 = f"{res.get('f1', 0.0):.2f}"
        cost_1k = f"{res.get('cost_per_image_usd', 0.0) * 1000.0:.4f}"
        lines.append(f"{name} & {paradigm} & {acc} & {fpr} & {f1} & \\${cost_1k} \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def print_ascii_summary(title: str, metrics: Dict[str, Any]) -> None:
    """Print clean terminal summary box."""
    print("=" * 60)
    print(f"  {title.upper()}")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<28}: {v:10.4f}")
        else:
            print(f"  {k:<28}: {v}")
    print("=" * 60)


def _versioned_path(
    output_dir: Union[str, Path], name: str, ext: str, version: str
) -> Tuple[Path, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sem_tag = format_semver_tag(version)
    clean_name = name.removesuffix(ext)
    return out_dir / f"{sem_tag}_{clean_name}{ext}", sem_tag


def save_versioned_figure(
    fig: matplotlib.figure.Figure,
    name: str,
    output_dir: Union[str, Path],
    version: str = __version__,
    dpi: int = 150,
) -> Path:
    """Save a matplotlib Figure with a semantic version tag prefix (e.g., v0.2.0_<name>.png)."""
    out_path, _ = _versioned_path(output_dir, name, ".png", version)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return out_path


def save_versioned_latex_table(
    benchmark_results: List[Dict[str, Any]],
    name: str,
    output_dir: Union[str, Path],
    version: str = __version__,
) -> Path:
    """Save a UISE 2027 LaTeX benchmark table with a semantic version tag prefix (e.g., v0.2.0_<name>.tex)."""
    out_path, sem_tag = _versioned_path(output_dir, name, ".tex", version)
    latex_str = generate_uise_latex_table(benchmark_results)
    header_comment = f"% Generated by spot-the-glitch {sem_tag}\n"
    out_path.write_text(header_comment + latex_str + "\n", encoding="utf-8")
    return out_path
