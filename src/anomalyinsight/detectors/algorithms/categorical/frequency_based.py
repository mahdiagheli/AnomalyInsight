from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class FrequencyBasedDetector(BaseDetector):
    algorithm_id: ClassVar[str] = "frequency_based"
    display_name: ClassVar[str] = "Frequency-Based"
    description: ClassVar[str] = (
        "Detects anomalies by measuring the rarity of categorical values "
        "across individual features."
    )
    supported_kinds: ClassVar[tuple[str, ...]] = ("categorical",)

    parameter_schema: ClassVar[dict[str, Any]] = {
        "contamination": {
            "type": "float",
            "default": 0.05,
            "minimum": 0.001,
            "maximum": 0.5,
            "description": "Expected proportion of anomalies.",
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:

        if prepared.kind != "categorical":
            raise ValueError(
                "Frequency-Based detector supports categorical data only."
            )

        X = prepared.X_raw

        if not isinstance(X, pd.DataFrame):
            raise ValueError(
                "Frequency-Based detector requires X_raw as a DataFrame."
            )

        if X.ndim != 2:
            raise ValueError("Input data must be two-dimensional.")

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError(
                "Frequency-Based detector requires at least two samples."
            )

        if n_features < 1:
            raise ValueError(
                "Frequency-Based detector requires at least one feature."
            )

        if X.isna().any().any():
            raise ValueError(
                "Categorical input must not contain missing values."
            )

        feature_scores = np.zeros(
            (n_samples, n_features),
            dtype=np.float64,
        )

        for column_index, column in enumerate(X.columns):
            values = X[column]

            counts = values.value_counts(dropna=False)
            probabilities = values.map(
                lambda value: counts[value] / n_samples
            )

            feature_scores[:, column_index] = -np.log(
                probabilities.to_numpy(dtype=np.float64)
            )

        scores = feature_scores.mean(axis=1)

        contamination = self.params["contamination"]
        n_anomalies = max(
            1,
            int(np.ceil(contamination * n_samples)),
        )

        anomaly_indices = np.argsort(scores, kind="stable")[-n_anomalies:]

        labels = np.zeros(n_samples, dtype=np.int8)
        labels[anomaly_indices] = 1
        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )