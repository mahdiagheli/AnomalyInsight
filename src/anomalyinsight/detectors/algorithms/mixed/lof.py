from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class MixedLOFDetector(BaseDetector):

    algorithm_id: ClassVar[str] = "mixed_lof"
    display_name: ClassVar[str] = "Mixed Local Outlier Factor"

    description: ClassVar[str] = (
        "Detects anomalies in mixed data using Local Outlier Factor "
        "with a precomputed Gower distance matrix."
    )

    supported_kinds: ClassVar[tuple[str, ...]] = ("mixed",)

    parameter_schema: ClassVar[dict[str, Any]] = {
        "n_neighbors": {
            "type": "int",
            "default": 20,
            "minimum": 2,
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

        if prepared.kind != "mixed":
            raise ValueError(
                "Mixed LOF supports mixed data only."
            )

        distances = prepared.distance_matrix

        if distances is None:
            raise ValueError(
                "Mixed LOF requires a precomputed Gower distance matrix."
            )

        distances = np.asarray(distances, dtype=np.float64)

        n_samples = prepared.n_rows

        if distances.shape != (n_samples, n_samples):
            raise ValueError(
                "Gower distance matrix must have shape (n_samples, n_samples)."
            )

        if n_samples < 3:
            raise ValueError(
                "Mixed LOF requires at least three samples."
            )

        if self.params["n_neighbors"] >= n_samples:
            raise ValueError(
                "n_neighbors must be smaller than the number of samples."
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

        model = LocalOutlierFactor(
            n_neighbors=self.params["n_neighbors"],
            contamination=self.params["contamination"],
            metric="precomputed",
            novelty=False,
            n_jobs=-1,
        )

        labels_raw = model.fit_predict(distances)

        labels = (labels_raw == -1).astype(np.int8)
        scores = -model.negative_outlier_factor_

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )