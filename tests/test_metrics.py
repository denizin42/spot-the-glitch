"""Tests for evaluation metrics (Accuracy, False Positive Rate, FNR, F1)."""

import pytest

from spot_the_glitch.evaluation.metrics import calculate_metrics, compute_counts


def test_compute_counts():
    y_true = [True, True, False, False]
    y_pred = [True, False, False, True]

    counts = compute_counts(y_true, y_pred)
    assert counts.tp == 1
    assert counts.fn == 1
    assert counts.tn == 1
    assert counts.fp == 1
    assert counts.total == 4


def test_calculate_metrics_values():
    y_true = [True, True, True, False, False]
    y_pred = [True, True, False, False, True]

    metrics = calculate_metrics(y_true, y_pred)
    # TP=2, FN=1, TN=1, FP=1, Total=5
    # Acc = 3/5 = 0.60
    assert metrics["accuracy"] == 0.60
    # FPR = FP / (FP + TN) = 1 / (1 + 1) = 0.50
    assert metrics["false_positive_rate"] == 0.50
    # FNR = FN / (FN + TP) = 1 / (1 + 2) = 0.3333
    assert abs(metrics["false_negative_rate"] - 0.3333) < 0.001
    # Precision = 2 / 3 = 0.6667
    assert abs(metrics["precision"] - 0.6667) < 0.001
    # Recall = 2 / 3 = 0.6667
    assert abs(metrics["recall"] - 0.6667) < 0.001


def test_empty_metrics():
    metrics = calculate_metrics([], [])
    assert metrics["accuracy"] == 0.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["total_samples"] == 0


def test_calculate_metrics_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        calculate_metrics([True, False], [True])


def test_calculate_metrics_zero_denominator_guards():
    # All predictions False -> tp + fp == 0 (precision=0.0); all ground truth True -> fp + tn == 0
    metrics = calculate_metrics([True, True], [False, False])
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["specificity"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["false_negative_rate"] == 1.0
