
from __future__ import annotations

from typing import Any

from anomalyinsight.contracts import PreparedData
from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.detectors.base import BaseDetector
from anomalyinsight.detectors.registry import registry
from anomalyinsight.detectors.contracts import (
    DetectionRequest,
    DetectionResult,
    build_records,
)
from anomalyinsight.detectors.evaluation import evaluate_predictions

class DetectionEngine:

    def detect(
        self,
        prepared: PreparedData,
        algorithm: str,
        params: dict[str, Any] | None = None,
    ) -> DetectionResult:
        if not isinstance(prepared, PreparedData):
            raise AnomalyInsightError(
                "prepared باید یک نمونه از PreparedData باشد.",
                code="INVALID_PREPARED_DATA",
            )

        prepared.validate()

        request = DetectionRequest(
            prepared=prepared,
            algorithm=algorithm,
            params=params if params is not None else {},
        )

        request.validate()
        detector_class: type[BaseDetector] = registry.get(
            request.algorithm
        )

        try:
            detector = detector_class(params=request.params)
            output = detector.fit_predict(request.prepared)

        except AnomalyInsightError:
            raise

        except Exception as exc:
            raise AnomalyInsightError(
                "اجرای الگوریتم تشخیص ناهنجاری با خطا مواجه شد.",
                code="DETECTION_FAILED",
                details={
                    "algorithm": request.algorithm,
                    "error_type": type(exc).__name__,
                },
            ) from exc
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise AnomalyInsightError(
                "خروجی Detector باید شامل دو مقدار scores و labels باشد.",
                code="INVALID_DETECTION_OUTPUT",
            )

        scores, labels = output
        metrics = evaluate_predictions(
        y_true=request.prepared.y_true,
        scores=scores,
        labels=labels,
        row_ids=request.prepared.row_ids,
    )
        records = build_records(
            prepared=request.prepared,
            scores=scores,
            labels=labels,
        )

        return DetectionResult.from_records(
            metrics=metrics,
            records=records,
            algorithm=request.algorithm,
            params=request.params,
            metadata={
                "data_kind": request.prepared.kind,
                "prepared_summary": request.prepared.summary(),
                "algorithm_info": detector_class.get_info(),
            },
            warnings=request.prepared.warnings.copy(),
        )
