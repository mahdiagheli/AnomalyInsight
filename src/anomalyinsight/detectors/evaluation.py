
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from anomalyinsight.errors import AnomalyInsightError


def evaluate_predictions(
    y_true: np.ndarray | None,
    scores: np.ndarray,
    labels: np.ndarray,
    row_ids: np.ndarray,
) -> dict[str, Any]:


    if y_true is None:
        return {}

    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    row_ids = np.asarray(row_ids)

    n = len(row_ids)

    if any(len(arr) != n for arr in (y_true, scores, labels)):
        raise AnomalyInsightError(
            "طول y_true، scores، labels و row_ids باید برابر باشد.",
            code="INVALID_EVALUATION_INPUT",
        )

    if not np.isfinite(scores).all():
        raise AnomalyInsightError(
            "scores شامل NaN یا inf است.",
            code="INVALID_EVALUATION_SCORES",
        )

    if not np.isin(y_true, [0, 1]).all():
        raise AnomalyInsightError(
            "مقادیر y_true باید فقط صفر و یک باشند.",
            code="INVALID_GROUND_TRUTH_LABELS",
        )

    if not np.isin(labels, [0, 1]).all():
        raise AnomalyInsightError(
            "مقادیر labels باید فقط صفر و یک باشند.",
            code="INVALID_PREDICTED_LABELS",
        )

    real_mask = row_ids >= 0

    y_true = y_true[real_mask].astype(np.int64)
    scores = scores[real_mask]
    labels = labels[real_mask].astype(np.int64)

    if len(y_true) == 0:
        return {}

    metrics: dict[str, Any] = {
        "precision": float(
            precision_score(y_true, labels, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, labels, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, labels, zero_division=0)
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, scores)
        )
        metrics["pr_auc"] = float(
            average_precision_score(y_true, scores)
        )

    return metrics
