
from __future__ import annotations

import numpy as np
from statsmodels.tsa.seasonal import STL

from anomalyinsight.detectors.base import BaseDetector
from anomalyinsight.contracts import PreparedData


class STLResidualDetector(BaseDetector):
    algorithm_id = "stl_residual"
    display_name = "STL Residual Detection"
    description = (
        "Detects time-series anomalies using robust STL decomposition "
        "and residual-based anomaly scores."
    )
    supported_kinds = ("timeseries",)

    parameter_schema = {
        "period": {
            "type": "int",
            "default": 12,
            "minimum": 2,
        },
        "threshold": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.1,
        },
        "robust": {
            "type": "bool",
            "default": True,
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(prepared.X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if not np.isfinite(X).all():
            raise ValueError("X contains non-finite values.")

        n_rows, n_features = X.shape

        if n_rows == 0 or n_features == 0:
            raise ValueError("X must contain at least one row and one feature.")

        period = int(self.params["period"])
        threshold = float(self.params["threshold"])
        robust = bool(self.params["robust"])

        if period < 2:
            raise ValueError("period must be at least 2.")

        scores = np.zeros(n_rows, dtype=np.float64)

        segments = prepared.segments

        if not segments:
            raise ValueError("Time-series data must contain segments.")

        covered = np.zeros(n_rows, dtype=bool)

        for segment in segments:
            start = segment.start
            stop = segment.stop

            if start < 0 or stop > n_rows or start >= stop:
                raise ValueError("Invalid segment boundaries.")

            if covered[start:stop].any():
                raise ValueError("Segments must not overlap.")

            covered[start:stop] = True

            segment_X = X[start:stop]
            segment_length = len(segment_X)

            # STL needs at least two complete seasonal cycles.
            if segment_length < 2 * period:
                continue

            for feature_idx in range(n_features):
                values = segment_X[:, feature_idx]

                try:
                    decomposition = STL(
                        values,
                        period=period,
                        robust=robust,
                    ).fit()
                except (ValueError, np.linalg.LinAlgError) as exc:
                    raise ValueError(
                        f"STL decomposition failed for segment "
                        f"{segment.entity_id!r}, feature {feature_idx}."
                    ) from exc

                residual = np.asarray(
                    decomposition.resid,
                    dtype=np.float64,
                )

                residual_center = np.median(residual)
                absolute_deviations = np.abs(
                    residual - residual_center
                )
                mad = np.median(absolute_deviations)

                if mad > 1e-12:
                    scale = 1.4826 * mad
                    feature_scores = absolute_deviations / scale
                else:
                    # Handle nearly constant residual distributions.
                    residual_std = np.std(residual)

                    if residual_std > 1e-12:
                        feature_scores = (
                            absolute_deviations / residual_std
                        )
                    else:
                        feature_scores = np.where(
                            absolute_deviations > 1e-12,
                            threshold + 1.0,
                            0.0,
                        )

                scores[start:stop] = np.maximum(
                    scores[start:stop],
                    feature_scores,
                )

        if not covered.all():
            raise ValueError(
                "Segments must cover all rows without gaps."
            )

        labels = (scores >= threshold).astype(np.int8)

        return scores, labels
