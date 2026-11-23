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
        Compare each true label against its corresponding predicted label and
        tally true positives, false positives, true negatives, and false negatives
        into a `ClassificationCounts` object.
    """
    _ = [left == right for left, right in zip(y_true, y_pred)]
    raise NotImplementedError("TODO (Issue #3): Implement compute_counts in metrics.py")


def calculate_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, float]:
    """Calculate full suite of QA metrics.

    TODO (Issue #3 - QA Oracle Metrics):
        Requirements:
        - Raise `ValueError` if `y_true` and `y_pred` have different lengths.
        - Handle empty inputs by returning `0.0` for all rates and `0` for `"total_samples"`.
        - Compute accuracy, false positive rate, false negative rate, precision,
          recall, specificity, and F1 score, guarding every denominator against zero.
        - Round floating-point metrics to 4 decimal places.
        - Return keys: `"accuracy"`, `"false_positive_rate"`, `"false_negative_rate"`,
          `"precision"`, `"recall"`, `"specificity"`, `"f1_score"`, `"total_samples"`.
    """
    raise NotImplementedError("TODO (Issue #3): Implement calculate_metrics in metrics.py")
