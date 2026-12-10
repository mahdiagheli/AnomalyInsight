
import numpy as np
import pandas as pd

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.engine import DetectionEngine


def make_prepared_data(y_true=None, row_ids=None):
    X = np.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [0.2, 0.2],
        [0.3, 0.3],
        [10.0, 10.0],
        [10.1, 10.1],
    ])

    n = len(X)

    if row_ids is None:
        row_ids = np.arange(n)

    return PreparedData(
        kind="numeric",
        X=X,
        X_raw=pd.DataFrame(X, columns=["feature_1", "feature_2"]),
        row_ids=np.asarray(row_ids),
        feature_names=["feature_1", "feature_2"],
        raw_feature_names=["feature_1", "feature_2"],
        y_true=None if y_true is None else np.asarray(y_true),
    )


def test_engine_returns_evaluation_metrics():
    prepared = make_prepared_data(
        y_true=[0, 0, 0, 0, 1, 1]
    )

    result = DetectionEngine().detect(
        prepared=prepared,
        algorithm="knn",
        params={
            "n_neighbors": 2,
            "contamination": 0.34,
        },
    )

    assert len(result.records) == 6
    assert result.algorithm == "knn"

    assert "precision" in result.metrics
    assert "recall" in result.metrics
    assert "f1" in result.metrics
    assert "roc_auc" in result.metrics
    assert "pr_auc" in result.metrics

    assert all(
        0.0 <= value <= 1.0
        for value in result.metrics.values()
    )


def test_engine_returns_empty_metrics_without_ground_truth():
    prepared = make_prepared_data()

    result = DetectionEngine().detect(
        prepared=prepared,
        algorithm="knn",
        params={"n_neighbors": 2},
    )

    assert result.metrics == {}


def test_engine_excludes_synthetic_rows_from_records_and_metrics():
    prepared = make_prepared_data(
        y_true=[0, 0, 0, 0, 1, 1],
        row_ids=[0, 1, 2, 3, 4, -1],
    )

    result = DetectionEngine().detect(
        prepared=prepared,
        algorithm="knn",
        params={
            "n_neighbors": 2,
            "contamination": 0.34,
        },
    )

    assert len(result.records) == 5
    assert (result.records["row_id"] >= 0).all()

    assert result.summary.total_samples == 5
    assert "precision" in result.metrics
    assert "recall" in result.metrics
import pytest

from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.detectors.base import BaseDetector
from anomalyinsight.detectors.registry import AlgorithmRegistry
import anomalyinsight.detectors.engine as engine_module
import anomalyinsight.detectors.contracts.request as request_module


class FailingDetector(BaseDetector):
    algorithm_id = "failing_detector"
    display_name = "Failing Detector"
    description = "Detector used for error handling tests."
    supported_kinds = ("numeric",)
    parameter_schema = {}

    def fit_predict(self, prepared):
        raise ValueError("Internal detector failure")


def test_engine_wraps_unexpected_detector_errors(monkeypatch):
    test_registry = AlgorithmRegistry()
    test_registry.register(FailingDetector)

    monkeypatch.setattr(engine_module, "registry", test_registry)
    monkeypatch.setattr(request_module, "registry", test_registry)

    prepared = make_prepared_data()

    with pytest.raises(AnomalyInsightError) as exc_info:
        DetectionEngine().detect(
            prepared=prepared,
            algorithm="failing_detector",
        )

    assert exc_info.value.code == "DETECTION_FAILED"
class KnownErrorDetector(BaseDetector):
    algorithm_id = "known_error_detector"
    display_name = "Known Error Detector"
    description = "Detector used for known error tests."
    supported_kinds = ("numeric",)
    parameter_schema = {}

    def fit_predict(self, prepared):
        raise AnomalyInsightError(
            "خطای معتبر آزمایشی",
            code="CUSTOM_DETECTOR_ERROR",
            details={"reason": "test"},
        )


def test_engine_preserves_known_detector_errors(monkeypatch):
    test_registry = AlgorithmRegistry()
    test_registry.register(KnownErrorDetector)

    monkeypatch.setattr(engine_module, "registry", test_registry)
    monkeypatch.setattr(request_module, "registry", test_registry)

    with pytest.raises(AnomalyInsightError) as exc_info:
        DetectionEngine().detect(
            prepared=make_prepared_data(),
            algorithm="known_error_detector",
        )

    assert exc_info.value.code == "CUSTOM_DETECTOR_ERROR"
    assert exc_info.value.details == {"reason": "test"}