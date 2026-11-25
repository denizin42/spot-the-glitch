"""Categorizes missed glitches and model failure modes across the glitch taxonomy."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd

from spot_the_glitch.analysis.taxonomy import GlitchCategory

if TYPE_CHECKING:
    pass


@dataclass
class FailureReport:
    """Detailed error analysis report broken down by glitch taxonomy."""

    category_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    false_negative_samples: List[Dict[str, Any]] = field(default_factory=list)
    false_positive_samples: List[Dict[str, Any]] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-category statistics to a pandas DataFrame."""
        rows = []
        for cat_name, stats in self.category_stats.items():
            rows.append(
                {
                    "Category": stats.get("display_name", cat_name),
                    "Total Ground Truth": stats.get("total", 0),
                    "Detected (TP)": stats.get("detected", 0),
                    "Missed (FN)": stats.get("missed", 0),
                    "Recall (%)": round(stats.get("recall", 0.0) * 100, 1),
                }
            )
        return pd.DataFrame(rows)

    def to_markdown_table(self) -> str:
        """Generate formatted Markdown table for reports and papers."""
        try:
            df = self.to_dataframe()
            return df.to_markdown(index=False)
        except (ImportError, Exception):
            # Pure Python fallback without tabulate
            lines = [
                "| Category | Total Ground Truth | Detected (TP) | Missed (FN) | Recall (%) |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for cat_name, stats in self.category_stats.items():
                disp = stats.get("display_name", cat_name)
                tot = stats.get("total", 0)
                det = stats.get("detected", 0)
                mis = stats.get("missed", 0)
                rec = round(stats.get("recall", 0.0) * 100, 1)
                lines.append(f"| {disp} | {tot} | {det} | {mis} | {rec}% |")
            return "\n".join(lines)


class ErrorAnalyzer:
    """Analyzes benchmark model predictions across the 4 key glitch categories."""

    def __init__(self, target_categories: Optional[List[GlitchCategory]] = None):
        self.categories = target_categories or GlitchCategory.benchmark_glitch_types()

    def analyze(
        self,
        samples: List[Any],
        predictions: List[Dict[str, Any]],
    ) -> FailureReport:
        """Compare ground truth samples against predictions and generate failure breakdown.

        TODO (Issue #5 - RQ3 4-Category Failure Taxonomy Analysis):
            Requirements:
            - Raise `ValueError` if `samples` and `predictions` differ in length.
            - Initialize `category_stats` in a `FailureReport` for every category in
              `self.categories` (`total`, `detected`, `missed`, `recall`).
            - Tally per-category detection counts for glitched samples, record missed
              glitches in `false_negative_samples`, and record false alarms on clean
              samples in `false_positive_samples`.
            - Compute per-category recall (guarding against zero-sample categories).
        """
        if len(samples) != len(predictions):
            raise ValueError(
                f"Length mismatch: {len(samples)} samples vs {len(predictions)} predictions"
            )

        failure_report = FailureReport()
        failure_report.category_stats = {
            cat.value: {
                "display_name": cat.display_name,
                "total": 0,
                "detected": 0,
                "missed": 0,
                "recall": 0.0,
            }
            for cat in self.categories
        }

        for sample, prediction in zip(samples, predictions):
            gt = bool(sample.is_glitched)
            pred = bool(prediction.get("is_glitched", False))
            cat_key = sample.glitch_type.value

            if gt:
                if cat_key in failure_report.category_stats:
                    stats = failure_report.category_stats[cat_key]
                    stats["total"] += 1
                    if pred:
                        stats["detected"] += 1
                    else:
                        stats["missed"] += 1
                if not pred:
                    failure_report.false_negative_samples.append(
                        {
                            "sample_id": sample.sample_id,
                            "category": cat_key,
                            "image_path": str(sample.image_path),
                        }
                    )
            elif pred:
                failure_report.false_positive_samples.append(
                    {
                        "sample_id": sample.sample_id,
                        "predicted_type": prediction.get("glitch_type", "unknown"),
                        "image_path": str(sample.image_path),
                    }
                )

        for stats in failure_report.category_stats.values():
            if stats["total"] > 0:
                stats["recall"] = stats["detected"] / stats["total"]

        return failure_report
