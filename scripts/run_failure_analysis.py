#!/usr/bin/env python3
"""CLI script to run glitch taxonomy failure analysis on benchmark results."""

import argparse
import json
import sys
from pathlib import Path

# Add src to pythonpath
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.visualizer import (
    generate_uise_latex_table,
    save_versioned_latex_table,
)
from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.models.vlm_mock import MockVLMDetector


def main():
    parser = argparse.ArgumentParser(
        description="Run failure taxonomy breakdown across clipping, animation/pose, texture, and UI"
    )
    parser.add_argument(
        "--results",
        type=str,
        default=None,
        help="Path to saved evaluation JSON results file",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run on latest mock outputs or sample fixtures",
    )
    args = parser.parse_args()

    results_file = None
    if args.results:
        results_file = Path(args.results)
    else:
        # Search outputs/ for newest eval file
        outputs_dir = Path("outputs")
        candidates = sorted(
            outputs_dir.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if candidates:
            results_file = candidates[0]

    if not results_file or not results_file.exists():
        print("[Notice] No evaluation results JSON found yet. Generating sample benchmark run...")
        try:
            ds = get_dataset("sample")
            evaluator = BenchmarkEvaluator(detector=MockVLMDetector())
            evaluator.evaluate(ds.samples, paradigm="zero-shot")
            results_file = sorted(
                Path("outputs").glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True
            )[0]
        except NotImplementedError as exc:
            print(
                f"[PENDING TODO] Complete the core implementation stubs to run failure analysis:\n  -> {exc}"
            )
            return

    print(f"\n=== Loading Evaluation Results: {results_file} ===")
    with open(results_file, "r") as f:
        data = json.load(f)

    artifact_ver = data.get("artifact_version", format_semver_tag(__version__))
    print(f"Artifact Version: {artifact_ver}")
    print(f"Model: {data.get('model')} | Paradigm: {data.get('paradigm')}")
    print(
        f"Accuracy: {data.get('accuracy', 0) * 100:.2f}% | FPR: {data.get('false_positive_rate', 0) * 100:.2f}%"
    )
    print(f"Cost per Image: ${data.get('cost_per_image_usd', 0):.6f}\n")

    breakdown = data.get("taxonomy_breakdown", {})
    print("----------------------------------------------------------------------")
    print(f"{'Category':<35} | {'Ground Truth':<12} | {'Detected':<8} | {'Recall':<8}")
    print("----------------------------------------------------------------------")
    for cat_name, stats in breakdown.items():
        disp = stats.get("display_name", cat_name)
        tot = stats.get("total", 0)
        det = stats.get("detected", 0)
        rec = f"{stats.get('recall', 0) * 100:.1f}%"
        print(f"{disp:<35} | {tot:<12} | {det:<8} | {rec:<8}")
    print("----------------------------------------------------------------------")

    # Generate and save versioned UISE 2027 LaTeX table
    latex = generate_uise_latex_table([data])
    tex_path = save_versioned_latex_table(
        [data], "uise_benchmark_table", Path("reports/tables"), version=artifact_ver
    )
    print(f"\n[Generated LaTeX Table for UISE 2027 Submission -> {tex_path}]")
    print(latex)


if __name__ == "__main__":
    main()
