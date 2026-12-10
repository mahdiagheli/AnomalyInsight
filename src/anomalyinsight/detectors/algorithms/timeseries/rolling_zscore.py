
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class RollingZScoreDetector(BaseDetector):
    algorithm_id: ClassVar[str] = "rolling_zscore"
    display_name: ClassVar[str] = "Rolling Z-Score"
    description: ClassVar[str] = (
        "Detects time-series anomalies by comparing each observation "
        "against a trailing window of previous observations."
    )
    supported_kinds: ClassVar[tuple[str, ...]] = ("timeseries",)

    parameter_schema: ClassVar[dict[str, Any]] = {
        "window_size": {
            "type": "int",
            "default": 20,
            "minimum": 2,
            "description": "Maximum number of previous observations.",
        },
        "min_periods": {
            "type": "int",
            "default": 5,
            "minimum": 2,
            "description": "Minimum historical observations required.",
        },
        "threshold": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.1,
            "description": "Absolute Z-score threshold for anomaly detection.",
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:

        X = np.asarray(prepared.X, dtype=np.float64)

        if prepared.kind != "timeseries":
            raise ValueError("Rolling Z-Score requires time-series data.")

        if X.ndim != 2:
            raise ValueError("Input features must be a two-dimensional matrix.")

        n_samples, n_features = X.shape

        if n_samples < 1:
            raise ValueError("At least one sample is required.")

        if n_features < 1:
            raise ValueError("At least one feature is required.")

        if not np.isfinite(X).all():
            raise ValueError("Input features must not contain NaN or infinity.")

        if not prepared.segments:
            raise ValueError("Time-series segments are required.")

        window_size = self.params["window_size"]
        min_periods = self.params["min_periods"]
        threshold = self.params["threshold"]

        if min_periods > window_size:
            raise ValueError("min_periods cannot exceed window_size.")

        if window_size < 2:
            raise ValueError("window_size must be at least 2.")

        if min_periods < 2:
            raise ValueError("min_periods must be at least 2.")

        if threshold <= 0:
            raise ValueError("threshold must be positive.")

        scores = np.zeros(n_samples, dtype=np.float64)
        labels = np.zeros(n_samples, dtype=np.int8)

        epsilon = 1e-12

        covered = np.zeros(n_samples, dtype=bool)

        for segment in prepared.segments:
            start = segment.start
            stop = segment.stop

            if start < 0 or stop > n_samples or start >= stop:
                raise ValueError("Invalid time-series segment boundaries.")

            if covered[start:stop].any():
                raise ValueError("Time-series segments must not overlap.")

            covered[start:stop] = True

            segment_X = X[start:stop]
            segment_length = len(segment_X)

            for i in range(segment_length):
                history_start = max(0, i - window_size)
                history = segment_X[history_start:i]

                if len(history) < min_periods:
                    continue

                current = segment_X[i]

                mean = np.mean(history, axis=0)
                std = np.std(history, axis=0, ddof=0)

                differences = np.abs(current - mean)

                z_scores = np.zeros(n_features, dtype=np.float64)

                non_constant = std > epsilon
                z_scores[non_constant] = (
                    differences[non_constant] / std[non_constant]
                )

                constant_but_changed = (
                    ~non_constant & (differences > epsilon)
                )
                z_scores[constant_but_changed] = threshold + 1.0

                row_score = float(np.max(z_scores))

                scores[start + i] = row_score
                labels[start + i] = int(row_score >= threshold)

        if not covered.all():
            raise ValueError(
                "Time-series segments must cover every prepared sample."
            )

        return scores, labels
