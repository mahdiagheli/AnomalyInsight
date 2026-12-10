from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class CategoricalKNNDetector(BaseDetector):

    algorithm_id: ClassVar[str] = "categorical_knn"
    display_name: ClassVar[str] = "Categorical K-Nearest Neighbors"

    description: ClassVar[str] = (
        "Detects categorical anomalies using the mean Hamming "
        "distance to the nearest neighboring samples."
    )

    supported_kinds: ClassVar[tuple[str, ...]] = ("categorical",)

    parameter_schema: ClassVar[dict[str, Any]] = {
        "n_neighbors": {
            "type": "int",
            "default": 5,
            "minimum": 1,
            "description": "Number of nearest neighbors.",
        },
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
                "Categorical KNN supports categorical data only."
            )

        X = prepared.X_raw

        if not isinstance(X, pd.DataFrame):
            raise ValueError(
                "Categorical KNN requires X_raw as a DataFrame."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError(
                "Categorical KNN requires at least two samples."
            )

        if n_features < 1:
            raise ValueError(
                "Categorical KNN requires at least one feature."
            )

        if X.isna().any().any():
            raise ValueError(
                "Categorical input must not contain missing values."
            )

        n_neighbors = self.params["n_neighbors"]

        if n_neighbors >= n_samples:
            raise ValueError(
                "n_neighbors must be smaller than the number of samples."
            )

        encoded = np.column_stack([
            pd.factorize(X[column], sort=False)[0]
            for column in X.columns
        ])

        model = NearestNeighbors(
            n_neighbors=n_neighbors,
            metric="hamming",
            algorithm="brute",
            n_jobs=-1,
        )

        model.fit(encoded)

        distances, _ = model.kneighbors(X=None)

        scores = distances.mean(axis=1)

        labels = np.zeros(n_samples, dtype=np.int8)

        candidate_indices = np.flatnonzero(scores > 0)

        if len(candidate_indices) == 0:
            return scores, labels

        contamination = self.params["contamination"]

        n_anomalies = max(
            1,
            int(np.ceil(contamination * n_samples)),
        )

        selected_count = min(
            n_anomalies,
            len(candidate_indices),
        )

        selected_order = np.argsort(
            scores[candidate_indices],
            kind="stable",
        )

        anomaly_indices = candidate_indices[
            selected_order[-selected_count:]
        ]

        labels[anomaly_indices] = 1

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )