"""End-to-end benchmark evaluation orchestrator."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, *args, **kwargs):
        return iterable


from spot_the_glitch import __version__, format_semver_tag
from spot_the_glitch.analysis.error_analyzer import ErrorAnalyzer
from spot_the_glitch.analysis.taxonomy import GlitchCategory
from spot_the_glitch.analysis.visualizer import print_ascii_summary
from spot_the_glitch.datasets.base import GlitchSample
from spot_the_glitch.evaluation.cost_tracker import CostTracker
from spot_the_glitch.evaluation.metrics import calculate_metrics
from spot_the_glitch.models.base import BaseGlitchDetector, PredictionResult


class BenchmarkEvaluator:
    """Orchestrates model execution, metric calculation, cost tracking, and failure analysis."""

    def __init__(
        self,
        detector: BaseGlitchDetector,
        cost_tracker: Optional[CostTracker] = None,
        output_dir: Optional[Path] = None,
        artifact_version: str = __version__,
    ):
        self.detector = detector
        self.cost_tracker = cost_tracker or CostTracker(model_name=detector.model_name)
        self.error_analyzer = ErrorAnalyzer(
            target_categories=[*GlitchCategory.benchmark_glitch_types(), GlitchCategory.OTHER]
        )
        self.output_dir = output_dir or Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_version = format_semver_tag(artifact_version)

    def evaluate(
        self,
        samples: List[GlitchSample],
        paradigm: str = "zero-shot",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run benchmark evaluation over given samples."""
        self.cost_tracker.reset()
        predictions: List[PredictionResult] = []
        pred_dicts: List[Dict[str, Any]] = []

        if hasattr(self.detector, "paradigm"):
            self.detector.paradigm = paradigm  # type: ignore[attr-defined]

        if verbose:
            print(
                f"\n[Evaluator] Running {self.detector.model_name} ({paradigm}) on {len(samples)} samples..."
            )

        for sample in tqdm(
            samples, desc=f"Evaluating {self.detector.model_name}", disable=not verbose
        ):
            res = self.detector.predict(sample)
            predictions.append(res)
            pred_dicts.append(res.to_dict())

            # Track tokens & cost
            self.cost_tracker.record_inference(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                image_count=1,
            )

        y_true = [s.is_glitched for s in samples]
        y_pred = [p.is_glitched for p in predictions]

        metrics = calculate_metrics(y_true, y_pred)
        cost_summary = self.cost_tracker.get_summary()
        failure_report = self.error_analyzer.analyze(samples, pred_dicts)

        full_results = {
            "artifact_version": self.artifact_version,
            "model": self.detector.model_name,
            "paradigm": paradigm,
            "dataset_samples": len(samples),
            **metrics,
            **cost_summary,
            "taxonomy_breakdown": failure_report.category_stats,
            "predictions": pred_dicts,
        }

        # Save results artifact with semantic version prefix
        safe_model_name = self.detector.model_name.replace("/", "_")
        out_file = (
            self.output_dir / f"eval_{self.artifact_version}_{safe_model_name}_{paradigm}.json"
        )
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)

        if hasattr(self.detector, "paradigm"):
            self.detector.paradigm = paradigm  # type: ignore[attr-defined]

        if verbose:
            print_ascii_summary(
                f"{self.detector.model_name} Benchmark Results ({self.artifact_version})",
                {
                    "Artifact Version": self.artifact_version,
                    "Accuracy": f"{metrics['accuracy'] * 100:.2f}%",
                    "False Positive Rate (FPR)": f"{metrics['false_positive_rate'] * 100:.2f}%",
                    "False Negative Rate (FNR)": f"{metrics['false_negative_rate'] * 100:.2f}%",
                    "Precision": f"{metrics['precision']:.4f}",
                    "Recall": f"{metrics['recall']:.4f}",
                    "F1 Score": f"{metrics['f1']:.4f}",
                    "Cost per Image": f"${cost_summary['cost_per_image_usd']:.6f}",
                    "Total Spent": f"${cost_summary['total_cost_usd']:.4f}",
                    "Saved Artifact": str(out_file),
                },
            )
            print("\n[Taxonomy Failure Breakdown]")
            print(failure_report.to_markdown_table())

        return full_results
