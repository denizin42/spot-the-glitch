"""Evaluation metrics for visual glitch detection benchmarks (accuracy, FPR, FNR, F1)."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class ClassificationCounts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn


def compute_counts(y_true: List[bool], y_pred: List[bool]) -> ClassificationCounts:
    """Calculate TP, FP, TN, FN given boolean true and predicted labels.

    TODO (Issue #3 - Confusion Matrix Counts):
        Iterate over paired `(yt, yp)` in `zip(y_true, y_pred)` and tally:
        - `tp`: True Positive (`yt` is True and `yp` is True)
        - `fp`: False Positive (`yt` is False and `yp` is True — False Alarm on clean frame)
        - `tn`: True Negative (`yt` is False and `yp` is False)
        - `fn`: False Negative (`yt` is True and `yp` is False — Missed Glitch)
    """
    raise NotImplementedError("TODO (Issue #3): Implement compute_counts in metrics.py")


def calculate_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, float]:
    """Calculate full suite of QA metrics.

    Key metrics reported for UISE 2027:
    - Accuracy: (TP + TN) / N
    - False Positive Rate (FPR): FP / (FP + TN)  [Critical for < 5% alert-fatigue target]
    - False Negative Rate (FNR): FN / (FN + TP)  [Missed glitches]
    - Precision: TP / (TP + FP)
    - Recall (Sensitivity): TP / (TP + FN)
    - Specificity: TN / (TN + FP)
    - F1 Score: 2 * (Precision * Recall) / (Precision + Recall)

    TODO (Issue #3 - QA Oracle Metrics):
        1. Raise `ValueError` if `len(y_true) != len(y_pred)`.
        2. Handle empty inputs (`len(y_true) == 0`) by returning 0.0 for all metrics and 0 for counts.
        3. Call `compute_counts(y_true, y_pred)` and compute the 7 formulas above (rounding floats to 4 decimals).
        4. Note: `make mutation-test` injects 5 mathematical mutants against this function!
    """
    raise NotImplementedError("TODO (Issue #3): Implement calculate_metrics in metrics.py")
