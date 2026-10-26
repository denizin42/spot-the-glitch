"""Evaluation metrics for visual glitch detection benchmarks (accuracy, FPR, FNR, F1)."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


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
    """Calculate TP, FP, TN, FN given boolean true and predicted labels."""
    counts = ClassificationCounts()
    for yt, yp in zip(y_true, y_pred):
        if yt and yp:
            counts.tp += 1
        elif not yt and yp:
            counts.fp += 1
        elif not yt and not yp:
            counts.tn += 1
        elif yt and not yp:
            counts.fn += 1
    return counts


def calculate_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, float]:
    """Calculate full suite of QA metrics.

    Key metrics reported for UISE 2027:
    - Accuracy
    - False Positive Rate (FPR): FP / (FP + TN)
    - False Negative Rate (FNR): FN / (FN + TP)
    - Precision
    - Recall (Sensitivity)
    - Specificity
    - F1 Score
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} targets vs {len(y_pred)} predictions")

    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "total_samples": 0,
        }

    c = compute_counts(y_true, y_pred)
    total = c.total

    acc = (c.tp + c.tn) / total if total > 0 else 0.0

    # FPR = FP / (FP + TN) -> False alarms on clean frames
    actual_negatives = c.fp + c.tn
    fpr = (c.fp / actual_negatives) if actual_negatives > 0 else 0.0

    # FNR = FN / (FN + TP) -> Missed glitches
    actual_positives = c.fn + c.tp
    fnr = (c.fn / actual_positives) if actual_positives > 0 else 0.0

    # Precision & Recall
    predicted_positives = c.tp + c.fp
    prec = (c.tp / predicted_positives) if predicted_positives > 0 else 0.0
    rec = (c.tp / actual_positives) if actual_positives > 0 else 0.0

    # Specificity = TN / (TN + FP)
    spec = (c.tn / actual_negatives) if actual_negatives > 0 else 0.0

    # F1
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "accuracy": round(float(acc), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1), 4),
        "tp": c.tp,
        "fp": c.fp,
        "tn": c.tn,
        "fn": c.fn,
        "total_samples": total,
    }
