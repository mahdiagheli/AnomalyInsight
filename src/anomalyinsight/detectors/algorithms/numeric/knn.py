
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.neighbors import NearestNeighbors

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class KNNDetector(BaseDetector):

    algorithm_id: ClassVar[str] = "knn"
    display_name: ClassVar[str] = "K-Nearest Neighbors"

    description: ClassVar[str] = (
        "Detects anomalies using the mean distance "
        "to the nearest neighboring samples."
    )

    supported_kinds: ClassVar[tuple[str, ...]] = ("numeric",)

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
        "metric": {
            "type": "str",
            "default": "euclidean",
            "choices": [
                "euclidean",
                "manhattan",
                "chebyshev",
                "minkowski",
            ],
            "description": "Distance metric used for neighbors.",
        },
        "algorithm": {
            "type": "str",
            "default": "auto",
            "choices": ["auto", "ball_tree", "kd_tree", "brute"],
            "description": "Algorithm used to find nearest neighbors.",
        },
        "leaf_size": {
            "type": "int",
            "default": 30,
            "minimum": 1,
            "description": "Leaf size passed to the neighbor search tree.",
        },
        "p": {
            "type": "int",
            "default": 2,
            "minimum": 1,
            "description": "Power parameter for the Minkowski metric.",
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:

        X = np.asarray(prepared.X)

        if X.ndim != 2:
            raise ValueError(
                "KNN expects a two-dimensional feature matrix."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError(
                "KNN requires at least two samples."
            )

        if n_features < 1:
            raise ValueError(
                "KNN requires at least one feature."
            )

        if self.params["n_neighbors"] >= n_samples:
            raise ValueError(
                "n_neighbors must be smaller than the number of samples."
            )

        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(
                "KNN requires numeric features."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input features must not contain NaN or infinity."
            )

        model = NearestNeighbors(
            n_neighbors=self.params["n_neighbors"],
            metric=self.params["metric"],
            algorithm=self.params["algorithm"],
            leaf_size=self.params["leaf_size"],
            p=self.params["p"],
            n_jobs=-1,
        )

        model.fit(X)
        distances, _ = model.kneighbors(X=None)
        scores = distances.mean(axis=1)

    
        n_anomalies = max(
            1,
            int(np.ceil(
                self.params["contamination"] * n_samples
            )),
        )

        anomaly_indices = np.argsort(
            scores,
            kind="stable",
        )[-n_anomalies:]

        labels = np.zeros(n_samples, dtype=np.int8)
        labels[anomaly_indices] = 1

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )
