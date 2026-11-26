#!/usr/bin/env python3
"""CLI script to benchmark Vision-Language Models (Gemini, OpenAI, Mock) on game glitch datasets."""

import argparse
import sys
from pathlib import Path

# Add src to pythonpath
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch.datasets.registry import get_dataset
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.models import get_detector


def main():
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    except ImportError:
        pass
    parser = argparse.ArgumentParser(
        description="Benchmark VLMs for automated visual glitch detection in games"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mock-vlm",
        help="VLM model identifier (e.g. gemini-2.5-flash, gemini-1.5-pro, gpt-4o, mock-vlm)",
    )
    parser.add_argument(
        "--paradigm",
        type=str,
        default="zero-shot",
        choices=["zero-shot", "few-shot", "reference-based"],
        help="Prompting paradigm to test",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sample",
        choices=["sample", "synthetic", "videogameqa", "glitchbench", "refglitch"],
        help="Dataset name to evaluate on",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of samples to evaluate",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock VLM (no API keys or costs)",
    )
    args = parser.parse_args()

    print("=== Starting VLM Benchmark Evaluation ===")
    print(f"Model: {args.model} (Mock: {args.mock})")
    print(f"Paradigm: {args.paradigm}")
    print(f"Dataset: {args.dataset}")

    # Load dataset
    ds = get_dataset(args.dataset)
    samples = ds.samples
    if args.limit:
        samples = samples[: args.limit]

    print(f"Loaded {len(samples)} samples to evaluate.")

    # Initialize model
    detector = get_detector(
        name=args.model,
        paradigm=args.paradigm,
        mock=args.mock or ("mock" in args.model),
    )

    # Run evaluation
    evaluator = BenchmarkEvaluator(detector=detector)
    try:
        results = evaluator.evaluate(samples, paradigm=args.paradigm)
        print(
            f"\nBenchmark ({results.get('artifact_version', 'v0.2.0')}) successfully executed and saved to outputs/ directory."
        )
    except NotImplementedError as exc:
        print(
            f"[PENDING TODO] Complete the core implementation stubs to run VLM benchmark:\n  -> {exc}"
        )


if __name__ == "__main__":
    main()
