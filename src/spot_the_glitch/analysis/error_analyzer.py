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
            1. Validate `len(samples) == len(predictions)` (raise `ValueError` on mismatch).
            2. Initialize `report = FailureReport()` with `report.category_stats[cat.value]`
               for each category in `self.categories` (`total=0`, `detected=0`, `missed=0`, `recall=0.0`).
            3. Iterate over `zip(samples, predictions)`:
               - For glitched ground-truth samples (`sample.is_glitched == True`):
                 increment `"total"`. If `pred.get("is_glitched")` is True, increment `"detected"`;
                 otherwise increment `"missed"` and append a record to `report.false_negative_samples`.
               - For clean ground-truth samples (`sample.is_glitched == False`):
                 if `pred.get("is_glitched")` is True, append a record to `report.false_positive_samples`.
            4. Compute per-category recall: `stat["recall"] = stat["detected"] / stat["total"]` (or `0.0`).
            5. Return `report`.
        """
        raise NotImplementedError("TODO (Issue #5): Implement ErrorAnalyzer.analyze")
