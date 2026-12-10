from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.cluster import DBSCAN

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class MixedDBSCANDetector(BaseDetector):

    algorithm_id: ClassVar[str] = "mixed_dbscan"
    display_name: ClassVar[str] = "Mixed DBSCAN"

    description: ClassVar[str] = (
        "Detects anomalies in mixed data using DBSCAN "
        "with a precomputed Gower distance matrix."
    )

    supported_kinds: ClassVar[tuple[str, ...]] = ("mixed",)

    parameter_schema: ClassVar[dict[str, Any]] = {
        "eps": {
            "type": "float",
            "default": 0.2,
            "minimum": 0.001,
            "description": "Maximum Gower distance between neighboring samples.",
        },
        "min_samples": {
            "type": "int",
            "default": 5,
            "minimum": 2,
            "description": "Minimum number of samples required to form a dense region.",
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:

        if prepared.kind != "mixed":
            raise ValueError(
                "Mixed DBSCAN supports mixed data only."
            )

        distances = prepared.distance_matrix

        if distances is None:
            raise ValueError(
                "Mixed DBSCAN requires a precomputed Gower distance matrix."
            )

        distances = np.asarray(distances, dtype=np.float64)

        n_samples = prepared.n_rows

        if distances.shape != (n_samples, n_samples):
            raise ValueError(
                "Gower distance matrix must have shape (n_samples, n_samples)."
            )

        if n_samples < 2:
            raise ValueError(
                "Mixed DBSCAN requires at least two samples."
            )

        if not np.isfinite(distances).all():
            raise ValueError(
                "Gower distance matrix must not contain NaN or infinity."
            )

        if np.any(distances < 0):
            raise ValueError(
                "Gower distances must be non-negative."
            )

        if not np.allclose(distances, distances.T, atol=1e-6):
            raise ValueError(
                "Gower distance matrix must be symmetric."
            )

        if not np.allclose(np.diag(distances), 0.0, atol=1e-6):
            raise ValueError(
                "Gower distance matrix must have a zero diagonal."
            )

        model = DBSCAN(
            eps=self.params["eps"],
            min_samples=self.params["min_samples"],
            metric="precomputed",
            n_jobs=-1,
        )

        cluster_labels = model.fit_predict(distances)

        labels = (cluster_labels == -1).astype(np.int8)

        core_indices = model.core_sample_indices_

        if len(core_indices) == 0:
            scores = np.ones(n_samples, dtype=np.float64)
        else:
            core_distances = distances[:, core_indices]
            nearest_core_distances = np.min(core_distances, axis=1)

            eps = self.params["eps"]

            scores = np.clip(
                nearest_core_distances / eps,
                0.0,
                1.0,
            )

            scores[labels == 1] = np.maximum(
                scores[labels == 1],
                1.0,
            )

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )
