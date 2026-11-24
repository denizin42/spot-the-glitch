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
    classification_counts = ClassificationCounts()
    for actual, predicted in zip(y_true, y_pred):
        if actual and predicted:
            classification_counts.tp += 1
        elif not actual and predicted:
            classification_counts.fp += 1
        elif not actual and not predicted:
            classification_counts.tn += 1
        elif actual and not predicted:
            classification_counts.fn += 1
    return classification_counts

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
    accuracy = 0.0
    false_positive_rate = 0.0
    false_negative_rate = 0.0
    precision = 0.0
    recall = 0.0
    specificity = 0.0
    f1_score = 0.0
    total_samples = 0
    tp = 0
    fp = 0
    tn = 0
    fn = 0

    if len(y_true) != len(y_pred):
        raise ValueError("Length of datasets don't match")

    if not y_true and not y_pred:
        return {"accuracy": accuracy, "false_positive_rate": false_positive_rate, "false_negative_rate": false_negative_rate, "precision": precision, "recall": recall, "specificity": specificity, "f1": f1_score, "total_samples": total_samples, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


    classification_counts = compute_counts(y_true, y_pred)
    tp = classification_counts.tp
    tn = classification_counts.tn
    fp = classification_counts.fp
    fn = classification_counts.fn
    total_samples = classification_counts.total
    if total_samples > 0:
        accuracy = (tp + tn) / total_samples
    if (fp + tn) > 0:
        false_positive_rate = round(fp / (fp + tn), 4)
    if (fn + tp) > 0:
        false_negative_rate = round(fn / (fn + tp), 4)
    if (tp + fp) > 0:
        precision = round(tp / (tp + fp), 4)
    if (tp + fn) > 0:
        recall = round(tp / (tp + fn), 4)
    if (tn + fp) > 0:
        specificity = round(tn / (tn + fp), 4)
    if (precision + recall) > 0:
        f1_score = round((2 * precision * recall) / (precision + recall), 4)

    return {"accuracy": accuracy, "false_positive_rate": false_positive_rate, "false_negative_rate": false_negative_rate, "precision": precision, "recall": recall, "specificity": specificity, "f1": round(f1_score, 4), "total_samples": total_samples, "tp": tp, "fp": fp, "tn": tn, "fn": fn}
