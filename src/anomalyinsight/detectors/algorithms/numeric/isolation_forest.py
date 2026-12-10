from __future__ import annotations
from typing import Any,ClassVar
import numpy as np
from sklearn.ensemble import IsolationForest
from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector
class IsolationForestDetector(BaseDetector):
    algorithm_id:ClassVar[str]="isolation_forest"
    display_name:ClassVar[str]="Isolation Forest"
    description:ClassVar[str]=("Detects anomalies by isolating observations using "
        "randomized decision trees.")
    supported_kinds:ClassVar[tuple[str,...]]=("numeric",)
    parameter_schema:ClassVar[dict[str, Any]] = {
        "n_estimators": {
            "type": "int",
            "default": 100,
            "minimum": 10,
            "maximum": 1000,
            "description": "Number of isolation trees.",
        },
        "contamination": {
            "type": "float",
            "default": 0.05,
            "minimum": 0.001,
            "maximum": 0.5,
            "description": "Expected proportion of anomalies.",
        },
        "max_features": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 1.0,
            "description": "Fraction of features used per tree.",
        },
        "bootstrap": {
            "type": "bool",
            "default": False,
            "description": "Whether bootstrap samples are used.",
        },
        "random_state": {
            "type": "int",
            "default": 42,
            "minimum": 0,
            "description": "Random seed for reproducibility.",
        },
    }
    def fit_predict(self, prepared:PreparedData)->tuple[np.ndarray,np.ndarray]:
        X=np.asarray(prepared.X)
        if X.ndim != 2:
            raise ValueError("isolation forest expect a two-dimensional feature matrix.")
        if X.shape[0]<2:
            raise ValueError("isolation forest requires at least two samples")
        if X.shape[1] < 1:
            raise ValueError(
                "Isolation Forest requires at least one feature."
            )

        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(
                "Isolation Forest requires numeric features."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Input features must not contain NaN or infinity."
            )
        model = IsolationForest(
            n_estimators=self.params["n_estimators"],
            contamination=self.params["contamination"],
            max_features=self.params["max_features"],
            bootstrap=self.params["bootstrap"],
            random_state=self.params["random_state"],
            n_jobs=-1,
        )

        model.fit(X)
        scores = -model.decision_function(X)

        
        labels = (model.predict(X) == -1).astype(np.int8)

        return (
            np.asarray(scores, dtype=np.float64),
            labels,
        )
