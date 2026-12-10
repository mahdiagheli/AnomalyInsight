import numpy as np
import pandas as pd
import pytest

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.contracts.records import build_records
from anomalyinsight.errors import AnomalyInsightError


def make_prepared_data(row_ids=None):
    X = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    return PreparedData(
        kind="numeric",
        X=X,
        X_raw=pd.DataFrame(X, columns=["feature_1", "feature_2"]),
        row_ids=np.asarray(
            [0, 1, 2] if row_ids is None else row_ids
        ),
        feature_names=["feature_1", "feature_2"],
        raw_feature_names=["feature_1", "feature_2"],
    )


def test_build_records_returns_valid_records():
    prepared = make_prepared_data()

    records = build_records(
        prepared=prepared,
        scores=np.array([0.1, 0.2, 0.9]),
        labels=np.array([0, 0, 1]),
    )

    assert len(records) == 3
    assert list(records["row_id"]) == [0, 1, 2]
    assert list(records["label"]) == [0, 0, 1]
    assert "score" in records.columns
    assert "feature_1" in records.columns


def test_build_records_excludes_synthetic_rows():
    prepared = make_prepared_data(
        row_ids=[0, 1, -1]
    )

    records = build_records(
        prepared=prepared,
        scores=np.array([0.1, 0.2, 0.9]),
        labels=np.array([0, 0, 1]),
    )

    assert len(records) == 2
    assert list(records["row_id"]) == [0, 1]
def test_build_records_rejects_mismatched_scores_length():
    prepared = make_prepared_data()

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=np.array([0.1, 0.2]),
            labels=np.array([0, 0, 1]),
        )

    assert exc_info.value.code == "INVALID_DETECTION_OUTPUT"


def test_build_records_rejects_mismatched_labels_length():
    prepared = make_prepared_data()

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=np.array([0.1, 0.2, 0.9]),
            labels=np.array([0, 1]),
        )

    assert exc_info.value.code == "INVALID_DETECTION_OUTPUT"
@pytest.mark.parametrize(
    "scores",
    [
        np.array([0.1, np.nan, 0.9]),
        np.array([0.1, np.inf, 0.9]),
        np.array([0.1, -np.inf, 0.9]),
    ],
)
def test_build_records_rejects_non_finite_scores(scores):
    prepared = make_prepared_data()

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=scores,
            labels=np.array([0, 0, 1]),
        )

    assert exc_info.value.code == "INVALID_SCORES"


@pytest.mark.parametrize(
    "labels",
    [
        np.array([0, 1, 2]),
        np.array([0, -1, 1]),
    ],
)
def test_build_records_rejects_invalid_labels(labels):
    prepared = make_prepared_data()

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=np.array([0.1, 0.2, 0.9]),
            labels=labels,
        )

    assert exc_info.value.code == "INVALID_LABELS"
def test_build_records_resolves_reserved_feature_names():
    X = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ])

    prepared = PreparedData(
        kind="numeric",
        X=X,
        X_raw=pd.DataFrame(
            X,
            columns=["row_id", "score", "label"],
        ),
        row_ids=np.array([0, 1, 2]),
        feature_names=["row_id", "score", "label"],
        raw_feature_names=["row_id", "score", "label"],
    )

    records = build_records(
        prepared=prepared,
        scores=np.array([0.1, 0.2, 0.9]),
        labels=np.array([0, 0, 1]),
    )

    assert "row_id" in records.columns
    assert "score" in records.columns
    assert "label" in records.columns

    assert "feature__row_id" in records.columns
    assert "feature__score" in records.columns
    assert "feature__label" in records.columns

    assert records["feature__row_id"].tolist() == [1.0, 4.0, 7.0]
@pytest.mark.parametrize(
    "row_ids",
    [
        [0, 1, -2],
        [0, 1, 1],
        [0, 1, 1.5],
    ],
)
def test_build_records_rejects_invalid_row_ids(row_ids):
    prepared = make_prepared_data(row_ids=row_ids)

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=np.array([0.1, 0.2, 0.9]),
            labels=np.array([0, 0, 1]),
        )

    assert exc_info.value.code == "INVALID_ROW_IDS"
def test_build_records_includes_optional_fields():
    prepared = make_prepared_data()
    prepared.timestamps = np.array([
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
    ])
    prepared.entity_ids = np.array(["A", "A", "B"])

    records = build_records(
        prepared=prepared,
        scores=np.array([0.1, 0.2, 0.9]),
        labels=np.array([0, 0, 1]),
        anomaly_type=np.array(["normal", "normal", "point"]),
    )

    assert records["timestamp"].tolist() == [
        "2026-01-01", "2026-01-02", "2026-01-03"
    ]
    assert records["entity_id"].tolist() == ["A", "A", "B"]
    assert records["anomaly_type"].tolist() == [
        "normal", "normal", "point"
    ]


def test_build_records_rejects_invalid_optional_field_length():
    prepared = make_prepared_data()
    prepared.timestamps = np.array(["2026-01-01", "2026-01-02"])

    with pytest.raises(AnomalyInsightError) as exc_info:
        build_records(
            prepared=prepared,
            scores=np.array([0.1, 0.2, 0.9]),
            labels=np.array([0, 0, 1]),
        )

    assert exc_info.value.code == "INVALID_DETECTION_OUTPUT"