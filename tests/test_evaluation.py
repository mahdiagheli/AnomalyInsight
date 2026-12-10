
import numpy as np
import pytest

from anomalyinsight.detectors.evaluation import evaluate_predictions
from anomalyinsight.errors import AnomalyInsightError


def test_evaluates_binary_predictions():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    row_ids = np.arange(4)

    metrics = evaluate_predictions(y_true, scores, labels, row_ids)

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_ignores_synthetic_rows():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    row_ids = np.array([0, 1, -1, 2])

    metrics = evaluate_predictions(y_true, scores, labels, row_ids)

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics


def test_returns_empty_metrics_without_ground_truth():
    metrics = evaluate_predictions(
        y_true=None,
        scores=np.array([0.1, 0.9]),
        labels=np.array([0, 1]),
        row_ids=np.array([0, 1]),
    )

    assert metrics == {}


def test_skips_auc_for_single_class_ground_truth():
    y_true = np.array([0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3])
    labels = np.array([0, 1, 0])
    row_ids = np.arange(3)

    metrics = evaluate_predictions(y_true, scores, labels, row_ids)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert "roc_auc" not in metrics
    assert "pr_auc" not in metrics


def test_rejects_invalid_ground_truth_labels():
    with pytest.raises(AnomalyInsightError) as exc:
        evaluate_predictions(
            y_true=np.array([0, 2]),
            scores=np.array([0.1, 0.9]),
            labels=np.array([0, 1]),
            row_ids=np.array([0, 1]),
        )

    assert exc.value.code == "INVALID_GROUND_TRUTH_LABELS"


def test_rejects_mismatched_input_lengths():
    with pytest.raises(AnomalyInsightError) as exc:
        evaluate_predictions(
            y_true=np.array([0, 1]),
            scores=np.array([0.1, 0.9]),
            labels=np.array([0, 1]),
            row_ids=np.array([0]),
        )

    assert exc.value.code == "INVALID_EVALUATION_INPUT"
