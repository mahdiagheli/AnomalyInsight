
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from anomalyinsight.errors import AnomalyInsightError

if TYPE_CHECKING:
    from anomalyinsight.contracts import PreparedData


_RESERVED_COLUMNS = {
    "row_id",
    "score",
    "label",
    "timestamp",
    "entity_id",
    "anomaly_type",
}


def _resolve_feature_names(columns: list[str]) -> list[str]:
    """Resolve collisions between feature names and output columns."""
    used = set(_RESERVED_COLUMNS)
    resolved = []

    for column in columns:
        name = str(column)

        if name in used:
            name = f"feature__{name}"

        base_name = name
        suffix = 1

        while name in used:
            name = f"{base_name}__{suffix}"
            suffix += 1

        resolved.append(name)
        used.add(name)

    return resolved


def build_records(
    prepared: PreparedData,
    scores: np.ndarray,
    labels: np.ndarray,
    anomaly_type: np.ndarray | None = None,
) -> pd.DataFrame:

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    row_ids = np.asarray(prepared.row_ids)

    n = prepared.n_rows

    if not isinstance(prepared.X_raw, pd.DataFrame):
        raise AnomalyInsightError(
            "X_raw باید از نوع DataFrame باشد.",
            code="INVALID_RAW_DATA",
        )

    if len(prepared.X_raw) != n:
        raise AnomalyInsightError(
            "تعداد ردیف‌های X_raw با داده‌های آماده‌شده برابر نیست.",
            code="INVALID_RAW_DATA",
        )

    if scores.ndim != 1 or labels.ndim != 1:
        raise AnomalyInsightError(
            "Score و Label باید آرایه‌های یک‌بعدی باشند.",
            code="INVALID_DETECTION_OUTPUT",
        )

    if len(scores) != n or len(labels) != n:
        raise AnomalyInsightError(
            "تعداد Score و Label با تعداد نمونه‌های ورودی برابر نیست.",
            code="INVALID_DETECTION_OUTPUT",
            details={
                "expected": n,
                "scores": len(scores),
                "labels": len(labels),
            },
        )

    try:
        scores = scores.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise AnomalyInsightError(
            "Scoreهای تولیدشده باید عددی باشند.",
            code="INVALID_SCORES",
        ) from exc

    if not np.isfinite(scores).all():
        raise AnomalyInsightError(
            "Scoreها نباید شامل NaN یا مقادیر بی‌نهایت باشند.",
            code="INVALID_SCORES",
        )

    if not np.isin(labels, [0, 1]).all():
        raise AnomalyInsightError(
            "Label فقط می‌تواند شامل مقادیر 0 و 1 باشد.",
            code="INVALID_LABELS",
        )

    labels = labels.astype(np.int8)

    if row_ids.ndim != 1 or len(row_ids) != n:
        raise AnomalyInsightError(
            "ساختار row_ids معتبر نیست.",
            code="INVALID_ROW_IDS",
        )

    if not np.issubdtype(row_ids.dtype, np.integer):
        raise AnomalyInsightError(
            "شناسه ردیف‌ها باید عدد صحیح باشد.",
            code="INVALID_ROW_IDS",
        )

    if np.any(row_ids < -1):
        raise AnomalyInsightError(
            "شناسه ردیف‌ها نمی‌تواند کمتر از -1 باشد.",
            code="INVALID_ROW_IDS",
        )

    real_mask = row_ids >= 0

    if len(np.unique(row_ids[real_mask])) != real_mask.sum():
        raise AnomalyInsightError(
            "شناسه ردیف‌های واقعی نباید تکراری باشد.",
            code="INVALID_ROW_IDS",
        )

    # Build detection output for real rows only.
    records = pd.DataFrame({
        "row_id": row_ids[real_mask].astype(np.int64),
        "score": scores[real_mask],
        "label": labels[real_mask],
    })

    optional_fields = {
        "timestamp": prepared.timestamps,
        "entity_id": prepared.entity_ids,
        "anomaly_type": anomaly_type,
    }

    for column, values in optional_fields.items():
        if values is None:
            continue

        values = np.asarray(values)

        if values.ndim != 1 or len(values) != n:
            raise AnomalyInsightError(
                f"ساختار ستون {column} معتبر نیست.",
                code="INVALID_DETECTION_OUTPUT",
                details={
                    "field": column,
                    "expected": n,
                    "actual": len(values),
                },
            )

        records[column] = values[real_mask]

    # Attach original, unscaled feature values.
    feature_data = prepared.X_raw.iloc[
        np.flatnonzero(real_mask)
    ].reset_index(drop=True)

    feature_names = _resolve_feature_names(
        list(feature_data.columns)
    )

    feature_data.columns = feature_names

    records = pd.concat(
        [records.reset_index(drop=True), feature_data],
        axis=1,
    )

    return records.reset_index(drop=True)
