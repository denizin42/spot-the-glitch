"""Categorizes missed glitches and model failure modes across the glitch taxonomy."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional
import pandas as pd

from spot_the_glitch.analysis.taxonomy import GlitchCategory

if TYPE_CHECKING:
    from spot_the_glitch.datasets.base import GlitchSample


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
            rows.append({
                "Category": stats.get("display_name", cat_name),
                "Total Ground Truth": stats.get("total", 0),
                "Detected (TP)": stats.get("detected", 0),
                "Missed (FN)": stats.get("missed", 0),
                "Recall (%)": round(stats.get("recall", 0.0) * 100, 1),
            })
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
        """Compare ground truth samples against predictions and generate failure breakdown."""
        if len(samples) != len(predictions):
            raise ValueError(f"Mismatch: {len(samples)} samples vs {len(predictions)} predictions")

        report = FailureReport()

        # Initialize category stats
        for cat in self.categories:
            report.category_stats[cat.value] = {
                "display_name": cat.display_name,
                "total": 0,
                "detected": 0,
                "missed": 0,
                "recall": 0.0,
            }

        for sample, pred in zip(samples, predictions):
            pred_glitched = pred.get("is_glitched", False)
            pred_type = GlitchCategory.from_str(pred.get("glitch_type", "other"))
            true_glitched = sample.is_glitched
            true_cat = sample.glitch_type

            # Analyze Glitched samples
            if true_glitched:
                cat_key = true_cat.value if true_cat in self.categories else GlitchCategory.OTHER.value
                if cat_key not in report.category_stats:
                    report.category_stats[cat_key] = {
                        "display_name": true_cat.display_name,
                        "total": 0,
                        "detected": 0,
                        "missed": 0,
                        "recall": 0.0,
                    }

                report.category_stats[cat_key]["total"] += 1

                if pred_glitched:
                    report.category_stats[cat_key]["detected"] += 1
                else:
                    report.category_stats[cat_key]["missed"] += 1
                    report.false_negative_samples.append({
                        "sample_id": sample.sample_id,
                        "game": sample.game_name,
                        "true_category": true_cat.value,
                        "image_path": str(sample.image_path),
                        "model_explanation": pred.get("explanation", ""),
                    })

            # Analyze Clean samples for False Positives
            else:
                if pred_glitched:
                    report.false_positive_samples.append({
                        "sample_id": sample.sample_id,
                        "game": sample.game_name,
                        "hallucinated_category": pred_type.value,
                        "image_path": str(sample.image_path),
                        "model_explanation": pred.get("explanation", ""),
                    })

        # Calculate recall per category
        for cat_key, stat in report.category_stats.items():
            tot = stat["total"]
            det = stat["detected"]
            stat["recall"] = (det / tot) if tot > 0 else 0.0

        return report
