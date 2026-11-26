#!/usr/bin/env python3
"""Backfill saved Spot the Glitch benchmark outputs into local MLflow SQLite tracking."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spot_the_glitch.evaluation.mlflow_tracker import MLflowExperimentTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync saved outputs/eval_*.json runs and figures into local MLflow."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Optional SemVer filter (e.g., v1.1.0). Omit to sync all versions.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="spot-the-glitch",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to sqlite:///mlruns/mlflow.db).",
    )
    parser.add_argument(
        "--include-mock",
        action="store_true",
        help="Include mock-vlm dry-run JSON artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracker = MLflowExperimentTracker(
        experiment_name=args.experiment,
        tracking_uri=args.tracking_uri,
    )
    rows = tracker.sync_outputs_dir(
        outputs_dir=args.outputs_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        version_filter=args.version,
        include_mock=args.include_mock,
    )
    if not rows:
        print("No matching evaluation artifacts found to sync.")
        return

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nTracking URI : {tracker.tracking_uri}")
    print(f"Experiment   : {tracker.experiment_name}")
    print("Launch UI    : make mlflow-ui")


if __name__ == "__main__":
    main()
