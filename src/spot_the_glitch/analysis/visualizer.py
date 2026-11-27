"""Visualizers, notebook plotting utilities, and table generators for UISE 2027."""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.error_analyzer import FailureReport


def _short_model_label(model_name: str) -> str:
    """Shorten verbose HF model IDs in tables and plot labels for readability."""
    return re.sub(r"clip-linear-probe\([^)]*\)", "CLIP ViT-B/32", model_name)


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
    """Plot CLIP linear-probe Accuracy and False Positive Rate across training split sizes."""
    splits = [r.get("split", 0.0) * 100.0 for r in split_results]
    accs = [r.get("accuracy", 0.0) * 100.0 for r in split_results]
    fprs = [r.get("false_positive_rate", 0.0) * 100.0 for r in split_results]
    f1s = [r.get("f1", 0.0) * 100.0 for r in split_results]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(splits, accs, marker="o", linewidth=2, label="Accuracy (%)")
    ax.plot(splits, f1s, marker="s", linewidth=2, linestyle="--", label="F1 Score (%)")
    ax.plot(
        splits, fprs, marker="^", linewidth=2, color="#d62728", label="False Positive Rate (FPR %)"
    )
    ax.axhline(
        5.0, color="#d62728", linestyle=":", alpha=0.7, label="5% FPR Alert-Fatigue Threshold"
    )

    ax.set_xlabel("Training Data Split (%)", fontsize=10)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_title(
        "RQ1: CLIP Linear-Probe Performance vs. Labeled Training Split",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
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
    width = 0.25

    fig_w = max(10.2, 1.15 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 5.2 if len(labels) > 6 else 4.8))
    ax.bar(x - width, accs, width, label="Accuracy (%)", color="#1f77b4")
    ax.bar(x, f1s, width, label="F1 Score (%)", color="#2ca02c")
    ax.bar(x + width, fprs, width, label="False Positive Rate (%)", color="#d62728")
    ax.axhline(5.0, color="#d62728", linestyle="--", linewidth=1.2, label="5% Max FPR Target")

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
