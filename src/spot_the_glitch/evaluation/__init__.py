"""Evaluation module for metrics, cost tracking, and benchmarking."""

from spot_the_glitch.evaluation.cost_tracker import PRICING_TABLE, CostTracker, ModelPricing
from spot_the_glitch.evaluation.evaluator import BenchmarkEvaluator
from spot_the_glitch.evaluation.metrics import calculate_metrics, compute_counts
from spot_the_glitch.evaluation.mlflow_tracing import (
    disable_mlflow_tracing,
    enable_mlflow_tracing,
)
from spot_the_glitch.evaluation.mlflow_tracker import MLflowExperimentTracker

__all__ = [
    "calculate_metrics",
    "compute_counts",
    "CostTracker",
    "ModelPricing",
    "PRICING_TABLE",
    "BenchmarkEvaluator",
    "MLflowExperimentTracker",
    "enable_mlflow_tracing",
    "disable_mlflow_tracing",
]
