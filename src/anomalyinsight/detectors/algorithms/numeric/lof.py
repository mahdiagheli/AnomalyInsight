from __future__ import annotations 
from typing import Any,ClassVar
from sklearn.neighbors import LocalOutlierFactor
from anomalyinsight.contracts import PreparedData
import numpy as np
from anomalyinsight.detectors.base import BaseDetector
class LOFDetector(BaseDetector):
    algorithm_id:ClassVar[str]="lof"
    display_name:ClassVar[str]="Local Outlier Factor"
    description: ClassVar[str] = (
        "Detects anomalies by comparing the local density "
        "of each sample with the density of its neighbors."
    )
    supported_kinds:ClassVar[tuple[str,...]]=("numeric",)
    parameter_schema:ClassVar[dict[str, Any]] = {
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
        "metric": {
            "type": "str",
            "default": "minkowski",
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
    def fit_predict(self, prepared:PreparedData,)->tuple[np.ndarray,np.ndarray]:
        X=np.asarray(prepared.X)
        if X.ndim != 2:
            raise ValueError(
                "LOF expects a two-dimensional feature matrix."
            )

        n_samples, n_features = X.shape

        if n_samples < 3:
            raise ValueError(
                "LOF requires at least three samples."
            )

        if n_features < 1:
            raise ValueError(
                "LOF requires at least one feature."
            )

        if self.params["n_neighbors"] >= n_samples:
            raise ValueError(
                "n_neighbors must be smaller than the number of samples."
            )

        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(
                "LOF requires numeric features."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input features must not contain NaN or infinity."
            )
        model = LocalOutlierFactor(
            n_neighbors=self.params["n_neighbors"],
            contamination=self.params["contamination"],
            metric=self.params["metric"],
            algorithm=self.params["algorithm"],
            leaf_size=self.params["leaf_size"],
            p=self.params["p"],
            novelty=False,
            n_jobs=-1,
        )

        
        labels_raw = model.fit_predict(X)

        
        labels = (labels_raw == -1).astype(np.int8)
        scores = -model.negative_outlier_factor_

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )