
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from anomalyinsight.contracts import PreparedData
from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.detectors.registry import registry
from anomalyinsight.detectors.validation import validate_parameters


@dataclass
class DetectionRequest:
    prepared: PreparedData
    algorithm: str
    params: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.prepared, PreparedData):
            raise AnomalyInsightError(
                "prepared باید یک نمونه از PreparedData باشد.",
                code="INVALID_PREPARED_DATA",
            )

        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise AnomalyInsightError(
                "نام الگوریتم باید یک رشته غیرخالی باشد.",
                code="INVALID_ALGORITHM_ID",
            )

        if not isinstance(self.params, dict):
            raise AnomalyInsightError(
                "params باید از نوع dict باشد.",
                code="INVALID_PARAMETERS",
            )

        detector_class = registry.get(self.algorithm)

        if self.prepared.kind not in detector_class.supported_kinds:
            raise AnomalyInsightError(
                f"الگوریتم {self.algorithm} از نوع داده "
                f"{self.prepared.kind} پشتیبانی نمی‌کند.",
                code="UNSUPPORTED_DATA_KIND",
                details={
                    "algorithm": self.algorithm,
                    "data_kind": self.prepared.kind,
                    "supported_kinds": list(detector_class.supported_kinds),
                },
            )

        self.params = validate_parameters(
            detector_class.parameter_schema,
            self.params,
        )
