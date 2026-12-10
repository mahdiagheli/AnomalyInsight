from __future__ import annotations

from itertools import combinations
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.base import BaseDetector


class RareCombinationDetector(BaseDetector):
    algorithm_id: ClassVar[str] = "rare_combination"
    display_name: ClassVar[str] = "Rare Combination"
    description: ClassVar[str] = (
        "Detects anomalies by identifying unexpectedly rare combinations "
        "of individually common categorical values."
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
        "max_fraction": {
            "type": "float",
            "default": 0.02,
            "minimum": 0.001,
            "maximum": 1.0,
            "description": "Maximum observed fraction of a rare combination.",
        },
        "max_ratio": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.001,
            "maximum": 1.0,
            "description": "Maximum observed-to-expected frequency ratio.",
        },
        "min_single_fraction": {
            "type": "float",
            "default": 0.05,
            "minimum": 0.001,
            "maximum": 1.0,
            "description": "Minimum individual category frequency.",
        },
        "max_columns": {
            "type": "int",
            "default": 8,
            "minimum": 2,
            "maximum": 100,
            "description": "Maximum number of categorical columns to inspect.",
        },
        "max_cardinality": {
            "type": "int",
            "default": 50,
            "minimum": 2,
            "maximum": 10000,
            "description": "Maximum number of unique values per column.",
        },
    }

    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:

        if prepared.kind != "categorical":
            raise ValueError(
                "Rare Combination detector supports categorical data only."
            )

        X = prepared.X_raw

        if not isinstance(X, pd.DataFrame):
            raise ValueError(
                "Rare Combination detector requires X_raw as a DataFrame."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError(
                "Rare Combination detector requires at least two samples."
            )

        if n_features < 2:
            raise ValueError(
                "Rare Combination detector requires at least two features."
            )

        if X.isna().any().any():
            raise ValueError(
                "Categorical input must not contain missing values."
            )

        max_fraction = self.params["max_fraction"]
        max_ratio = self.params["max_ratio"]
        min_single_fraction = self.params["min_single_fraction"]
        max_columns = self.params["max_columns"]
        max_cardinality = self.params["max_cardinality"]

        eligible_columns = [
            column
            for column in X.columns
            if 2 <= X[column].nunique() <= max_cardinality
        ][:max_columns]

        scores = np.zeros(n_samples, dtype=np.float64)

        if len(eligible_columns) < 2:
            return scores, np.zeros(n_samples, dtype=np.int8)

        for column_a, column_b in combinations(eligible_columns, 2):
            pair = X[[column_a, column_b]]

            counts_a = pair[column_a].value_counts()
            counts_b = pair[column_b].value_counts()

            joint_counts = pair.groupby(
                [column_a, column_b],
                observed=True,
            ).size()

            for (value_a, value_b), count in joint_counts.items():
                fraction = count / n_samples

                if fraction > max_fraction:
                    continue

                fraction_a = counts_a[value_a] / n_samples
                fraction_b = counts_b[value_b] / n_samples

                if (
                    fraction_a < min_single_fraction
                    or fraction_b < min_single_fraction
                ):
                    continue

                expected = n_samples * fraction_a * fraction_b

                if expected <= 0:
                    continue

                ratio = count / expected

                if ratio >= max_ratio:
                    continue

                combination_score = -np.log(
                    max(ratio, np.finfo(np.float64).tiny)
                )

                mask = (
                    (X[column_a] == value_a)
                    & (X[column_b] == value_b)
                ).to_numpy()

                scores[mask] = np.maximum(
                    scores[mask],
                    combination_score,
                )

        contamination = self.params["contamination"]

        n_anomalies = max(
            1,
            int(np.ceil(contamination * n_samples)),
        )

        candidate_indices = np.flatnonzero(scores > 0)

        if len(candidate_indices) == 0:
            return scores, np.zeros(n_samples, dtype=np.int8)

        selected_count = min(n_anomalies, len(candidate_indices))

        selected_order = np.argsort(
            scores[candidate_indices],
            kind="stable",
        )

        anomaly_indices = candidate_indices[selected_order[-selected_count:]]

        labels = np.zeros(n_samples, dtype=np.int8)
        labels[anomaly_indices] = 1

        return scores, labels