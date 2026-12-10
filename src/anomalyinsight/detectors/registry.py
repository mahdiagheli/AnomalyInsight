
from __future__ import annotations

from copy import deepcopy
from typing import Any

from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.detectors.base import BaseDetector


class AlgorithmRegistry:
    """
    Central registry for anomaly detection algorithms.
    """

    def __init__(self) -> None:
        self._algorithms: dict[str, type[BaseDetector]] = {}

    def register(self, detector_class: type[BaseDetector]) -> None:
        if not isinstance(detector_class, type) or not issubclass(
            detector_class, BaseDetector
        ):
            raise AnomalyInsightError(
                "الگوریتم باید از BaseDetector ارث‌بری کرده باشد.",
                code="INVALID_DETECTOR",
            )

        if detector_class is BaseDetector:
            raise AnomalyInsightError(
                "کلاس پایه را نمی‌توان به‌عنوان الگوریتم ثبت کرد.",
                code="INVALID_DETECTOR",
            )

        algorithm_id = getattr(detector_class, "algorithm_id", None)

        if not isinstance(algorithm_id, str) or not algorithm_id.strip():
            raise AnomalyInsightError(
                "الگوریتم باید شناسه معتبر داشته باشد.",
                code="INVALID_ALGORITHM_ID",
            )

        required_attributes = (
            "display_name",
            "description",
            "supported_kinds",
            "parameter_schema",
        )

        for attribute in required_attributes:
            if not hasattr(detector_class, attribute):
                raise AnomalyInsightError(
                    f"مشخصه {attribute} برای الگوریتم تعریف نشده است.",
                    code="INVALID_ALGORITHM_METADATA",
                )

        if algorithm_id in self._algorithms:
            raise AnomalyInsightError(
                f"الگوریتم {algorithm_id} قبلاً ثبت شده است.",
                code="ALGORITHM_ALREADY_REGISTERED",
            )

        self._algorithms[algorithm_id] = detector_class

    def get(self, algorithm_id: str) -> type[BaseDetector]:
        detector_class = self._algorithms.get(algorithm_id)

        if detector_class is None:
            raise AnomalyInsightError(
                f"الگوریتم {algorithm_id} پیدا نشد.",
                code="ALGORITHM_NOT_FOUND",
                details={"algorithm_id": algorithm_id},
            )

        return detector_class

    def list_algorithms(
        self,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        algorithms = []

        for detector_class in self._algorithms.values():
            if kind is not None and kind not in detector_class.supported_kinds:
                continue

            algorithms.append(detector_class.get_info())

        return deepcopy(algorithms)

    def get_algorithm_info(self, algorithm_id: str) -> dict[str, Any]:
        detector_class = self.get(algorithm_id)
        return deepcopy(detector_class.get_info())


registry = AlgorithmRegistry()


def register_detector(detector_class: type[BaseDetector]) -> None:
    registry.register(detector_class)


def get_detector_class(algorithm_id: str) -> type[BaseDetector]:
    return registry.get(algorithm_id)


def list_algorithms(
    kind: str | None = None,
) -> list[dict[str, Any]]:
    return registry.list_algorithms(kind)


def get_algorithm_info(algorithm_id: str) -> dict[str, Any]:
    return registry.get_algorithm_info(algorithm_id)
