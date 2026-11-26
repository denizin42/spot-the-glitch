#!/usr/bin/env python3
"""CLI script to train and evaluate the CLIP Linear Probe baseline on a small data split."""

import argparse
import sys
from pathlib import Path

# Add src to pythonpath
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.models.clip_baseline import CLIPLinearProbeDetector


def main():
    parser = argparse.ArgumentParser(
        description="Run CLIP Linear Probe baseline on game glitch benchmarks"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sample",
        choices=["sample", "synthetic", "videogameqa", "glitchbench", "refglitch"],
        help="Dataset name to evaluate on",
    )
    parser.add_argument(
        "--split",
        type=float,
        default=0.20,
        help="Fraction of data used for training the linear probe (e.g. 0.05, 0.10, 0.20)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP model backbone name",
    )
    parser.add_argument(
        "--c-param",
        type=float,
        default=1.0,
        help="Logistic regression inverse regularization strength C",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force fast deterministic feature fallback for dry runs",
    )
    args = parser.parse_args()

    print("=== Running CLIP Linear Probe Baseline ===")
    print(f"Dataset: {args.dataset}")
    print(f"Train Split Ratio: {args.split:.0%}")
    print(f"Model: {args.model_name}")

    # Load dataset
    ds = get_dataset(args.dataset)
    samples = ds.samples
    try:
        print(f"Loaded {len(samples)} samples. Distribution: {ds.get_distribution()}")

        # Initialize CLIP detector
        detector = CLIPLinearProbeDetector(
            model_name=args.model_name,
            c_param=args.c_param,
        )

        # Split dataset into disjoint train pool and held-out eval set (no data leakage)
        train_pool, eval_samples = ds.stratified_split(train_ratio=0.50, random_seed=42)

        # Train linear probe on small split of train_pool
        train_info = detector.fit(train_pool, train_split=args.split)
        print(
            f"[Training] Fit linear probe on {train_info['training_samples']} samples in {train_info['training_time_sec']}s"
        )

        # Evaluate on held-out eval_samples
        evaluator = BenchmarkEvaluator(detector=detector)
        results = evaluator.evaluate(
            eval_samples, paradigm=f"clip-probe-split{int(args.split * 100)}"
        )
        print(
            f"\n[Summary] Accuracy: {results['accuracy'] * 100:.2f}%, FPR: {results['false_positive_rate'] * 100:.2f}%, F1: {results['f1']:.4f}"
        )
    except NotImplementedError as exc:
        print(
            f"[PENDING TODO] Complete the core implementation stubs to run CLIP baseline:\n  -> {exc}"
        )


if __name__ == "__main__":
    main()
