
import numpy as np
import pandas as pd

from anomalyinsight.contracts import PreparedData, Segment
from anomalyinsight.detectors.algorithms.timeseries.rolling_zscore import (
    RollingZScoreDetector,
)


def make_prepared(X, segments):
    X = np.asarray(X, dtype=np.float64)

    return PreparedData(
        kind="timeseries",
        X=X,
        X_raw=pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])]),
        row_ids=np.arange(len(X)),
        feature_names=[f"feature_{i}" for i in range(X.shape[1])],
        raw_feature_names=[f"feature_{i}" for i in range(X.shape[1])],
        segments=segments,
    )


def test_detects_spike_after_sufficient_history():
    X = np.array([
        [1.0],
        [1.1],
        [0.9],
        [1.05],
        [0.95],
        [10.0],
    ])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=6)],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert scores.shape == (6,)
    assert labels.shape == (6,)
    assert np.all(labels[:5] == 0)
    assert labels[5] == 1
    assert scores[5] >= 3.0


def test_does_not_flag_normal_observations():
    X = np.array([[1.0], [1.1], [0.9], [1.05], [0.95], [1.02], [0.98]])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=7)],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert np.all(np.isfinite(scores))
    assert np.all(labels == 0)


def test_resets_history_between_segments():
    X = np.array([
        [1.0], [1.1], [0.9], [1.05], [0.95], [1.0],
        [100.0], [100.1], [99.9], [100.05], [99.95], [110.0],
    ])

    prepared = make_prepared(
        X,
        [
            Segment(entity_id="A", start=0, stop=6),
            Segment(entity_id="B", start=6, stop=12),
        ],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert labels[6] == 0
    assert np.all(labels[6:11] == 0)
    assert labels[11] == 1

def test_insufficient_history_produces_zero_scores():
    X = np.array([
        [1.0],
        [1.1],
        [0.9],
        [10.0],
    ])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=4)],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert np.all(scores == 0.0)
    assert np.all(labels == 0)

def test_detects_change_after_constant_history():
    X = np.array([
        [5.0],
        [5.0],
        [5.0],
        [5.0],
        [5.0],
        [8.0],
    ])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=6)],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert labels[5] == 1
    assert scores[5] >= 3.0

def test_detects_anomaly_in_any_feature():
    X = np.array([
        [1.0, 10.0],
        [1.1, 10.1],
        [0.9, 9.9],
        [1.05, 10.05],
        [0.95, 9.95],
        [1.0, 30.0],
    ])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=6)],
    )

    detector = RollingZScoreDetector(
        {"window_size": 20, "min_periods": 5, "threshold": 3.0}
    )

    scores, labels = detector.fit_predict(prepared)

    assert labels[5] == 1
    assert scores[5] >= 3.0
from anomalyinsight.detectors.algorithms.timeseries.stl_residual import (
    STLResidualDetector,
)


def test_stl_detects_spike_in_seasonal_data():
    rng = np.random.default_rng(42)
    t = np.arange(120)

    X = (
        10
        + 2 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=120)
    ).reshape(-1, 1)

    X[100, 0] += 8.0

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=120)],
    )

    detector = STLResidualDetector(
        {"period": 12, "threshold": 3.0, "robust": True}
    )

    scores, labels = detector.fit_predict(prepared)

    assert scores.shape == (120,)
    assert labels[100] == 1
    assert scores[100] >= 3.0


def test_stl_does_not_flag_normal_seasonality():
    rng = np.random.default_rng(42)
    t = np.arange(120)

    X = (
        10
        + 2 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=120)
    ).reshape(-1, 1)

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=120)],
    )

    detector = STLResidualDetector(
        {"period": 12, "threshold": 3.0, "robust": True}
    )

    scores, labels = detector.fit_predict(prepared)

    assert scores.shape == (120,)
    assert np.mean(labels) < 0.1


def test_stl_resets_between_segments():
    rng = np.random.default_rng(42)
    t = np.arange(60)

    segment_a = (
        10 + 2 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=60)
    )

    segment_b = (
        100 + 2 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=60)
    )

    detector = STLResidualDetector(
        {"period": 12, "threshold": 3.0, "robust": True}
    )

    prepared_a = make_prepared(
        segment_a.reshape(-1, 1),
        [Segment(entity_id="A", start=0, stop=60)],
    )

    prepared_b = make_prepared(
        segment_b.reshape(-1, 1),
        [Segment(entity_id="B", start=0, stop=60)],
    )

    prepared_combined = make_prepared(
        np.concatenate([segment_a, segment_b]).reshape(-1, 1),
        [
            Segment(entity_id="A", start=0, stop=60),
            Segment(entity_id="B", start=60, stop=120),
        ],
    )

    scores_a, labels_a = detector.fit_predict(prepared_a)
    scores_b, labels_b = detector.fit_predict(prepared_b)
    scores_combined, labels_combined = detector.fit_predict(
        prepared_combined
    )

    np.testing.assert_allclose(
        scores_combined[:60], scores_a, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_array_equal(labels_combined[:60], labels_a)

    np.testing.assert_allclose(
        scores_combined[60:], scores_b, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_array_equal(labels_combined[60:], labels_b)

def test_stl_short_segment_produces_zero_scores():
    X = np.array([
        [1.0],
        [2.0],
        [1.0],
        [10.0],
        [2.0],
    ])

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=5)],
    )

    detector = STLResidualDetector(
        {"period": 4, "threshold": 3.0, "robust": True}
    )

    scores, labels = detector.fit_predict(prepared)

    assert np.all(scores == 0.0)
    assert np.all(labels == 0)


def test_stl_detects_anomaly_in_any_feature():
    rng = np.random.default_rng(42)
    t = np.arange(120)

    feature_1 = (
        10 + np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=120)
    )

    feature_2 = (
        20 + 2 * np.sin(2 * np.pi * t / 12)
        + rng.normal(0, 0.1, size=120)
    )

    X = np.column_stack([feature_1, feature_2])
    X[100, 1] += 8.0

    prepared = make_prepared(
        X,
        [Segment(entity_id="A", start=0, stop=120)],
    )

    detector = STLResidualDetector(
        {"period": 12, "threshold": 3.0, "robust": True}
    )

    scores, labels = detector.fit_predict(prepared)

    assert labels[100] == 1
    assert scores[100] >= 3.0