"""Tests for notebook plotting and table visualization utilities."""

import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd

from spot_the_glitch.analysis.error_analyzer import ErrorAnalyzer
from spot_the_glitch.analysis.visualizer import (
    build_comparison_dataframe,
    generate_uise_latex_table,
    plot_all_vs_all_matrix,
    plot_clip_probe_scaling,
    plot_cost_vs_accuracy_pareto,
    plot_dataset_gallery,
    plot_fsm_triage_and_matrix,
    plot_model_comparison,
    plot_taxonomy_recall,
    plot_tuning_progression,
    save_versioned_figure,
    save_versioned_latex_table,
)
from spot_the_glitch.datasets.registry import get_dataset

matplotlib.use("Agg")


def test_build_comparison_dataframe():
    results = [
        {
            "model": "CLIP-Linear-Probe (20%)",
            "paradigm": "supervised-probe",
            "accuracy": 0.75,
            "false_positive_rate": 0.10,
            "f1": 0.78,
            "cost_per_image_usd": 0.0,
        },
        {
            "model": "gemini-2.5-flash",
            "paradigm": "zero-shot",
            "accuracy": 0.88,
            "false_positive_rate": 0.04,
            "f1": 0.89,
            "cost_per_image_usd": 0.00015,
        },
    ]
    df = build_comparison_dataframe(results)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "Accuracy (%)" in df.columns
    assert "FPR (%)" in df.columns


def test_notebook_plot_functions_return_figures():
    dataset = get_dataset("sample")
    samples = dataset.samples

    fig_gallery = plot_dataset_gallery(samples, max_samples=4)
    assert isinstance(fig_gallery, matplotlib.figure.Figure)

    split_results = [
        {"split": 0.05, "accuracy": 0.62, "false_positive_rate": 0.20, "f1": 0.60},
        {"split": 0.10, "accuracy": 0.70, "false_positive_rate": 0.15, "f1": 0.68},
        {"split": 0.20, "accuracy": 0.78, "false_positive_rate": 0.08, "f1": 0.76},
    ]
    fig_scaling = plot_clip_probe_scaling(split_results)
    assert isinstance(fig_scaling, matplotlib.figure.Figure)

    benchmark_results = [
        {
            "model": "CLIP-Probe (20%)",
            "paradigm": "linear-probe",
            "accuracy": 0.78,
            "false_positive_rate": 0.08,
            "f1": 0.76,
            "cost_per_image_usd": 0.0,
        },
        {
            "model": "Mock-VLM",
            "paradigm": "zero-shot",
            "accuracy": 0.85,
            "false_positive_rate": 0.04,
            "f1": 0.86,
            "cost_per_image_usd": 0.0002,
        },
    ]
    fig_comp = plot_model_comparison(benchmark_results)
    assert isinstance(fig_comp, matplotlib.figure.Figure)

    fig_pareto = plot_cost_vs_accuracy_pareto(benchmark_results)
    assert isinstance(fig_pareto, matplotlib.figure.Figure)

    analyzer = ErrorAnalyzer()
    preds = [{"is_glitched": s.is_glitched, "glitch_type": s.glitch_type.value} for s in samples]
    report = analyzer.analyze(samples, preds)
    fig_tax = plot_taxonomy_recall({"Mock-VLM (Zero-Shot)": report})
    assert isinstance(fig_tax, matplotlib.figure.Figure)

    latex = generate_uise_latex_table(benchmark_results)
    assert "\\begin{table}" in latex


def test_save_versioned_artifacts(tmp_path):
    dataset = get_dataset("sample")
    fig = plot_dataset_gallery(dataset.samples, max_samples=2)
    fig_path = save_versioned_figure(fig, "dataset_gallery", tmp_path, version="0.2.0")
    assert fig_path.exists()
    assert fig_path.name == "v0.2.0_dataset_gallery.png"

    benchmark_results = [
        {
            "model": "Mock-VLM",
            "paradigm": "zero-shot",
            "accuracy": 0.85,
            "false_positive_rate": 0.04,
            "f1": 0.86,
            "cost_per_image_usd": 0.0002,
        }
    ]
    tex_path = save_versioned_latex_table(
        benchmark_results, "uise_benchmark_table", tmp_path, version="0.2.0"
    )
    assert tex_path.exists()
    assert tex_path.name == "v0.2.0_uise_benchmark_table.tex"


def test_plot_clip_probe_scaling_axes_and_lines():
    split_results = [
        {"split": 0.05, "accuracy": 0.60, "false_positive_rate": 0.20, "f1": 0.58},
        {"split": 0.20, "accuracy": 0.80, "false_positive_rate": 0.05, "f1": 0.78},
    ]
    fig = plot_clip_probe_scaling(split_results)
    ax = fig.axes[0]
    assert "CLIP Linear-Probe" in ax.get_title()
    assert len(ax.lines) == 4  # Accuracy, F1, FPR, and 5% threshold line
    assert list(ax.lines[0].get_xdata()) == [5.0, 20.0]
    assert list(ax.lines[0].get_ydata()) == [60.0, 80.0]


def test_plot_dataset_gallery_single_and_empty_samples():
    dataset = get_dataset("sample")
    fig_one = plot_dataset_gallery(dataset.samples[:1], max_samples=1)
    assert isinstance(fig_one, matplotlib.figure.Figure)

    fig_zero = plot_dataset_gallery([], max_samples=4)
    assert isinstance(fig_zero, matplotlib.figure.Figure)


def test_plot_tuning_progression_and_fsm_triage_return_figures():
    """Verify tuning deltas, FSM 0-105% axis limit, and All-vs-All best-cell selection."""
    ablation_rows = [
        {"stage": "Baseline CLIP-50%", "accuracy": 0.733, "false_positive_rate": 0.352, "f1": 0.762},
        {"stage": "Step 1: Calibrated CLIP", "accuracy": 0.847, "false_positive_rate": 0.014, "f1": 0.832},
        {"stage": "Step 2: CLIP+SigLIP", "accuracy": 0.840, "false_positive_rate": 0.028, "f1": 0.826},
        {"stage": "Best Two-Tier FSM", "accuracy": 0.913, "false_positive_rate": 0.000, "f1": 0.910},
    ]
    fig_prog = plot_tuning_progression(ablation_rows)
    assert isinstance(fig_prog, matplotlib.figure.Figure)
    tick_texts = [t.get_text() for t in fig_prog.axes[0].get_xticklabels()]
    assert "ΔAcc +11.4%" in tick_texts[1]
    assert "ΔFPR -33.8%" in tick_texts[1]
    plt.close(fig_prog)

    end_counts = {"VERIFIED_CLEAN": 82, "FLAGGED_GLITCH": 66, "SUPPRESSED_ALERT": 2, "QUARANTINED_ERROR": 0}
    fsm_df = pd.DataFrame([
        {
            "Stage 1 (Local)": "CLIP+SigLIP cal-fpr5",
            "Stage 2 (VLM)": "gemini-3.8-flash (few-shot)",
            "Escalated (%)": 52.0,
            "Acc (%)": 91.3,
            "FPR (%)": 0.0,
            "<5% FPR": "Yes",
            "Recall (%)": 83.5,
            "F1": 0.910,
            "Est. $/1k": 0.722,
        },
        {
            "Stage 1 (Local)": "CLIP cal-fpr5",
            "Stage 2 (VLM)": "gpt-6-luna (ref)",
            "Escalated (%)": 46.7,
            "Acc (%)": 75.3,
            "FPR (%)": 0.0,
            "<5% FPR": "Yes",
            "Recall (%)": 53.2,
            "F1": 0.694,
            "Est. $/1k": 0.129,
        },
    ])
    fig_fsm = plot_fsm_triage_and_matrix(end_counts, fsm_df, top_k=5)
    assert isinstance(fig_fsm, matplotlib.figure.Figure)
    assert len(fig_fsm.axes) == 2
    assert fig_fsm.axes[1].get_xlim()[1] <= 105.0
    plt.close(fig_fsm)

    fig_all = plot_all_vs_all_matrix(
        stage1_standalone={
            "CLIP+SigLIP cal-fpr5": {"accuracy": 0.84, "false_positive_rate": 0.028, "f1": 0.826},
            "CLIP cal-fpr5": {"accuracy": 0.847, "false_positive_rate": 0.014, "f1": 0.832},
        },
        stage2_standalone={
            "gemini-3.8-flash (few-shot)": {"accuracy": 0.727, "false_positive_rate": 0.437, "f1": 0.771},
            "gpt-6-luna (ref)": {"accuracy": 0.640, "false_positive_rate": 0.408, "f1": 0.667},
        },
        fsm_matrix_df=fsm_df,
    )
    assert isinstance(fig_all, matplotlib.figure.Figure)
    cell_texts = [t.get_text() for t in fig_all.axes[0].texts]
    assert any("★ 91.3%" in txt for txt in cell_texts)
    assert not any("★ 75.3%" in txt for txt in cell_texts)
    plt.close(fig_all)

    # Verify standalone local probe wins ★ if it beats all interior FSM cells
    fig_standalone_win = plot_all_vs_all_matrix(
        stage1_standalone={
            "CLIP cal-fpr5": {"accuracy": 0.96, "false_positive_rate": 0.01, "f1": 0.96},
        },
        stage2_standalone={
            "gpt-6-luna (ref)": {"accuracy": 0.64, "false_positive_rate": 0.408, "f1": 0.667},
        },
        fsm_matrix_df=fsm_df.iloc[1:2],
    )
    standalone_texts = [t.get_text() for t in fig_standalone_win.axes[0].texts]
    assert any("★ 96.0%" in txt for txt in standalone_texts)
    plt.close(fig_standalone_win)


def test_generate_uise_latex_table_escapes_special_chars():
    benchmark_results = [
        {
            "model": "clip_probe",
            "paradigm": "linear-probe-20%",
            "accuracy": 0.70,
            "false_positive_rate": 0.45,
            "f1": 0.74,
            "cost_per_image_usd": 0.000005,
        },
        {
            "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
            "paradigm": "linear-probe-50%",
            "accuracy": 0.73,
            "false_positive_rate": 0.35,
            "f1": 0.76,
            "cost_per_image_usd": 0.000005,
        },
    ]
    latex = generate_uise_latex_table(benchmark_results)
    assert r"clip\_probe" in latex
    assert r"linear-probe-20\%" in latex
    assert "linear-probe-20% &" not in latex
    assert "CLIP ViT-B/32" in latex
    assert "openai/clip-vit-base-patch32" not in latex


def test_plot_cost_vs_accuracy_pareto_adds_legend_and_right_padding():
    benchmark_results = [
        {
            "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
            "paradigm": "linear-probe-20%",
            "accuracy": 0.68,
            "cost_per_image_usd": 0.000005,
        },
        {
            "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
            "paradigm": "linear-probe-50%",
            "accuracy": 0.733,
            "cost_per_image_usd": 0.000005,
        },
        {
            "model": "gemini-2.5-flash-lite",
            "paradigm": "zero-shot",
            "accuracy": 0.673,
            "cost_per_image_usd": 0.000064,
        },
        {
            "model": "gemini-2.5-flash-lite",
            "paradigm": "reference-based",
            "accuracy": 0.613,
            "cost_per_image_usd": 0.000242,
        },
    ]
    fig = plot_cost_vs_accuracy_pareto(benchmark_results)
    ax = fig.axes[0]
    assert ax.get_legend() is not None
    x_min, x_max = ax.get_xlim()
    assert x_min < 0.0
    assert x_max > 0.242 * 1.08
    # Rightmost point annotation should be right-aligned to prevent clipping past the right spine
    rightmost_ann = ax.texts[-1]
    assert rightmost_ann.get_ha() == "right"


def test_build_taxonomy_matrix_dataframe_pivots_and_drops_empty_categories():
    from spot_the_glitch.analysis.taxonomy import GlitchCategory
    from spot_the_glitch.analysis.visualizer import build_taxonomy_matrix_dataframe

    dataset = get_dataset("sample")
    samples = dataset.samples
    analyzer = ErrorAnalyzer(
        target_categories=[*GlitchCategory.benchmark_glitch_types(), GlitchCategory.OTHER]
    )
    preds = [{"is_glitched": s.is_glitched, "glitch_type": s.glitch_type.value} for s in samples]
    rep = analyzer.analyze(samples, preds)

    matrix_df = build_taxonomy_matrix_dataframe(
        {"clip-linear-probe(openai/clip-vit-base-patch32) (linear-probe-20%)": rep},
        drop_empty=True,
    )
    assert len(matrix_df) == 1
    assert matrix_df.loc[0, "Model / Paradigm"] == "CLIP ViT-B/32 (linear-probe-20%)"
    assert "Macro Avg Recall (%)" in matrix_df.columns
    assert "Missed (FN)" in matrix_df.columns
    assert "False Alarms (FP)" in matrix_df.columns
    assert not any("Other" in c for c in matrix_df.columns)  # 0 samples in sample dataset -> dropped


def test_short_model_label_distinguishes_clip_siglip_and_fused():
    from spot_the_glitch.analysis.visualizer import _short_model_label

    assert _short_model_label("clip-linear-probe(openai/clip-vit-base-patch32)") == "CLIP ViT-B/32"
    assert (
        _short_model_label("clip-linear-probe(google/siglip-base-patch16-224)") == "SigLIP-base-p16"
    )
    assert (
        _short_model_label(
            "clip-linear-probe(openai/clip-vit-base-patch32+google/siglip-base-patch16-224)"
        )
        == "CLIP+SigLIP (1280d)"
    )


def test_plot_clip_probe_scaling_renders_side_by_side_for_multiple_backbones():
    from spot_the_glitch.analysis.visualizer import plot_clip_probe_scaling

    multi_results = [
        {
            "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
            "split": 0.20,
            "accuracy": 0.68,
            "false_positive_rate": 0.49,
            "f1": 0.73,
        },
        {
            "model": "clip-linear-probe(openai/clip-vit-base-patch32)",
            "split": 0.50,
            "accuracy": 0.73,
            "false_positive_rate": 0.35,
            "f1": 0.76,
        },
        {
            "model": "clip-linear-probe(google/siglip-base-patch16-224)",
            "split": 0.20,
            "accuracy": 0.63,
            "false_positive_rate": 0.58,
            "f1": 0.70,
        },
        {
            "model": "clip-linear-probe(google/siglip-base-patch16-224)",
            "split": 0.50,
            "accuracy": 0.65,
            "false_positive_rate": 0.59,
            "f1": 0.73,
        },
    ]
    fig = plot_clip_probe_scaling(multi_results)
    assert len(fig.axes) == 2
    titles = [ax.get_title() for ax in fig.axes]
    assert any("CLIP ViT-B/32" in t for t in titles)
    assert any("SigLIP-base-p16" in t for t in titles)
    plt.close(fig)


def test_plot_fsm_triage_and_matrix_annotates_ground_truth_confusion_counts():
    import pandas as pd

    from spot_the_glitch.analysis.visualizer import plot_fsm_triage_and_matrix

    fsm_df = pd.DataFrame(
        [
            {
                "Stage 1 (Local)": "CLIP+SigLIP fpr5",
                "Stage 2 (VLM)": "gemini-3.8-flash (few-shot)",
                "Acc (%)": 91.3,
                "FPR (%)": 0.0,
                "F1": 0.91,
                "<5% FPR": "Yes",
                "Est. $/1k": 0.72,
            }
        ]
    )
    fig = plot_fsm_triage_and_matrix(
        {"VERIFIED_CLEAN": 84, "FLAGGED_GLITCH": 66, "SUPPRESSED_ALERT": 0, "QUARANTINED_ERROR": 0},
        fsm_df,
        confusion_counts={"tn": 71, "fp": 0, "fn": 13, "tp": 66},
    )
    ax_left = fig.axes[0]
    assert "System Outputs" in ax_left.get_title()
    texts = [t.get_text() for t in ax_left.texts]
    assert any("TN=71, FN=13" in txt for txt in texts)
    assert any("TP=66, FP=0" in txt for txt in texts)
    plt.close(fig)
