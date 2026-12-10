
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from anomalyinsight.errors import AnomalyInsightError


@dataclass
class DetectionSummary:
    total_samples: int
    anomaly_count: int
    normal_count: int
    anomaly_ratio: float

    @classmethod
    def from_records(cls, records: pd.DataFrame) -> DetectionSummary:
        if not isinstance(records, pd.DataFrame):
            raise AnomalyInsightError(
                "records باید از نوع DataFrame باشد.",
                code="INVALID_DETECTION_RECORDS",
            )

        if "label" not in records.columns:
            raise AnomalyInsightError(
                "ستون label در records وجود ندارد.",
                code="MISSING_LABEL_COLUMN",
            )

        labels = records["label"]

        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise AnomalyInsightError(
                "مقادیر label باید فقط شامل صفر و یک باشند.",
                code="INVALID_LABELS",
            )

        total_samples = len(records)
        anomaly_count = int((labels == 1).sum())
        normal_count = int((labels == 0).sum())

        anomaly_ratio = (
            anomaly_count / total_samples
            if total_samples > 0
            else 0.0
        )

        return cls(
            total_samples=total_samples,
            anomaly_count=anomaly_count,
            normal_count=normal_count,
            anomaly_ratio=anomaly_ratio,
        )


@dataclass
class DetectionResult:
    records: pd.DataFrame
    summary: DetectionSummary
    algorithm: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


    @classmethod
    def from_records(
        cls,
        records: pd.DataFrame,
        algorithm: str,
        params: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> DetectionResult:
        summary = DetectionSummary.from_records(records)

        return cls(
            records=records.copy(),
            summary=summary,
            algorithm=algorithm,
            params=params.copy() if params is not None else {},
            metrics=metrics.copy() if metrics is not None else {},
            metadata=metadata.copy() if metadata is not None else {},
            warnings=warnings.copy() if warnings is not None else [],
        )

    def to_dataframe(self) -> pd.DataFrame:
        return self.records.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": self.records.to_dict(orient="records"),
            "summary": {
                "total_samples": self.summary.total_samples,
                "anomaly_count": self.summary.anomaly_count,
                "normal_count": self.summary.normal_count,
                "anomaly_ratio": self.summary.anomaly_ratio,
            },
            "algorithm": self.algorithm,
            "params": self.params.copy(),
            "metrics": self.metrics.copy(),
            "metadata": self.metadata.copy(),
            "warnings": self.warnings.copy(),
        }
