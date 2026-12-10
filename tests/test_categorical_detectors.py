import unittest

import numpy as np
import pandas as pd

from anomalyinsight.contracts import PreparedData
from anomalyinsight.detectors.algorithms.categorical.frequency_based import (
    FrequencyBasedDetector,
)
from anomalyinsight.detectors.algorithms.categorical.rare_combination import (
    RareCombinationDetector
)
from anomalyinsight.detectors.algorithms.categorical.knn import (
    CategoricalKNNDetector,
)
from anomalyinsight.detectors import DetectionEngine
def make_prepared_data(data):
    X_raw = pd.DataFrame(data)
    n_samples = len(X_raw)

    return PreparedData(
        kind="categorical",
        X=np.zeros((n_samples, 1), dtype=np.float64),
        X_raw=X_raw,
        row_ids=np.arange(n_samples),
        feature_names=["dummy"],
        raw_feature_names=list(X_raw.columns),
    )


class TestFrequencyBasedDetector(unittest.TestCase):

    def test_detects_rare_values(self):
        prepared = make_prepared_data({
            "city": ["Tehran"] * 8 + ["Tabriz", "RareCity"],
        })

        detector = FrequencyBasedDetector(
            params={"contamination": 0.2}
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertEqual(int(labels.sum()), 2)
        self.assertEqual(labels[8], 1)
        self.assertEqual(labels[9], 1)
        self.assertGreater(scores[8], scores[0])
        self.assertGreater(scores[9], scores[0])

    def test_returns_valid_scores_and_labels(self):
        prepared = make_prepared_data({
            "city": ["Tehran"] * 8 + ["Tabriz", "RareCity"],
            "job": ["Engineer"] * 8 + ["Teacher", "RareJob"],
        })

        detector = FrequencyBasedDetector(
            params={"contamination": 0.2}
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertEqual(scores.shape, (10,))
        self.assertEqual(labels.shape, (10,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(set(np.unique(labels)).issubset({0, 1}))
        self.assertEqual(int(labels.sum()), 2)

    def test_contamination_controls_anomaly_count(self):
        prepared = make_prepared_data({
            "city": ["Tehran"] * 18 + ["Tabriz", "RareCity"],
        })

        detector = FrequencyBasedDetector(
            params={"contamination": 0.1}
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertEqual(int(labels.sum()), 2)

    def test_rejects_missing_values(self):
        prepared = make_prepared_data({
            "city": ["Tehran", "Tehran", None, "Tabriz"],
        })

        detector = FrequencyBasedDetector(
            params={"contamination": 0.25}
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)

    def test_rejects_wrong_data_kind(self):
        prepared = make_prepared_data({
            "city": ["Tehran", "Tabriz"],
        })
        prepared.kind = "numeric"

        detector = FrequencyBasedDetector(
            params={"contamination": 0.5}
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)

    def test_rejects_single_sample(self):
        prepared = make_prepared_data({
            "city": ["Tehran"],
        })

        detector = FrequencyBasedDetector(
            params={"contamination": 0.5}
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)


class TestRareCombinationDetector(unittest.TestCase):

    def test_detects_rare_combinations(self):
        A = (
            ["A0"] * 802
            + ["A1"] * 98
            + ["A0"] * 98
            + ["A1"] * 2
        )

        B = (
            ["B0"] * 802
            + ["B0"] * 98
            + ["B1"] * 98
            + ["B1"] * 2
        )

        prepared = make_prepared_data({
            "A": A,
            "B": B,
        })

        detector = RareCombinationDetector(
            params={
                "contamination": 0.05,
                "max_fraction": 0.02,
                "max_ratio": 0.5,
                "min_single_fraction": 0.05,
                "max_columns": 8,
                "max_cardinality": 50,
            }
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertEqual(len(scores), 1000)
        self.assertEqual(len(labels), 1000)

        self.assertTrue(np.all(np.isfinite(scores)))

        # Only the two rare-combination rows should receive positive scores.
        self.assertTrue(np.all(scores[-2:] > 0))
        self.assertTrue(np.all(scores[:-2] == 0))

        # No zero-score row should be labeled as an anomaly.
        self.assertEqual(int(labels.sum()), 2)
        self.assertTrue(np.all(labels[-2:] == 1))
        self.assertTrue(np.all(labels[:-2] == 0))
    def test_returns_no_anomalies_when_no_rare_combinations_exist(self):
        data = {
            "A": ["A0"] * 250 + ["A0"] * 250
                + ["A1"] * 250 + ["A1"] * 250,
            "B": ["B0"] * 250 + ["B1"] * 250
                + ["B0"] * 250 + ["B1"] * 250,
        }

        prepared = make_prepared_data(data)
        detector = RareCombinationDetector(
        params={
            "contamination": 0.05,
            "max_fraction": 0.02,
            "max_ratio": 0.5,
            "min_single_fraction": 0.05,
            "max_columns": 8,
            "max_cardinality": 50,
        } )
   

        scores, labels = detector.fit_predict(prepared)

        self.assertTrue(np.all(scores == 0))
        self.assertTrue(np.all(labels == 0))

    def test_rejects_single_feature(self):
        prepared = make_prepared_data({
            "A": ["A0", "A1", "A0", "A1"]
        })

        detector = RareCombinationDetector(
            params={
                "contamination": 0.05,
                "max_fraction": 0.02,
                "max_ratio": 0.5,
                "min_single_fraction": 0.05,
                "max_columns": 8,
                "max_cardinality": 50,
            }
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)
    def test_rejects_missing_values(self):
        prepared = make_prepared_data({
            "A": ["A0", "A1", None, "A0"],
            "B": ["B0", "B1", "B0", "B1"],
        })

        detector = RareCombinationDetector(
            params={
                "contamination": 0.05,
                "max_fraction": 0.02,
                "max_ratio": 0.5,
                "min_single_fraction": 0.05,
                "max_columns": 8,
                "max_cardinality": 50,
            }
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)
    def test_ignores_high_cardinality_columns(self):
        data = {
            "ID": [f"user_{i}" for i in range(100)],
            "A": ["A0"] * 50 + ["A1"] * 50,
            "B": ["B0"] * 50 + ["B1"] * 50,
        }

        prepared = make_prepared_data(data)

        detector = RareCombinationDetector(
            params={
                "contamination": 0.05,
                "max_fraction": 0.02,
                "max_ratio": 0.5,
                "min_single_fraction": 0.05,
                "max_columns": 8,
                "max_cardinality": 10,
            }
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertTrue(np.all(scores == 0))
        self.assertTrue(np.all(labels == 0))

class TestCategoricalDetectionEngine(unittest.TestCase):

    def test_rare_combination_through_engine(self):
        A = (
            ["A0"] * 802
            + ["A1"] * 98
            + ["A0"] * 98
            + ["A1"] * 2
        )

        B = (
            ["B0"] * 802
            + ["B0"] * 98
            + ["B1"] * 98
            + ["B1"] * 2
        )

        prepared = make_prepared_data({
            "A": A,
            "B": B,
        })

        engine = DetectionEngine()

        result = engine.detect(
            prepared,
            algorithm="rare_combination",
        )

        self.assertEqual(result.summary.total_samples, 1000)
        self.assertEqual(result.summary.anomaly_count, 2)
        self.assertEqual(result.summary.normal_count, 998)

        anomalies = result.records[
            result.records["label"] == 1
        ]

        self.assertEqual(len(anomalies), 2)
        self.assertTrue((anomalies["A"] == "A1").all())
        self.assertTrue((anomalies["B"] == "B1").all())
class TestCategoricalKNNDetector(unittest.TestCase):

    def test_detects_distant_categorical_record(self):
        data = {
            "A": ["A0"] * 19 + ["A1"],
            "B": ["B0"] * 19 + ["B1"],
        }

        prepared = make_prepared_data(data)

        detector = CategoricalKNNDetector(
            params={
                "n_neighbors": 3,
                "contamination": 0.05,
            }
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertEqual(len(scores), 20)
        self.assertEqual(len(labels), 20)

        self.assertTrue(np.all(np.isfinite(scores)))

        self.assertTrue(np.all(scores[:19] == 0))
        self.assertGreater(scores[19], 0)

        self.assertEqual(int(labels.sum()), 1)
        self.assertEqual(labels[19], 1)
    def test_returns_no_anomalies_for_identical_records(self):
        data = {
            "A": ["A0"] * 20,
            "B": ["B0"] * 20,
        }

        prepared = make_prepared_data(data)

        detector = CategoricalKNNDetector(
            params={
                "n_neighbors": 3,
                "contamination": 0.05,
            }
        )

        scores, labels = detector.fit_predict(prepared)

        self.assertTrue(np.all(scores == 0))
        self.assertTrue(np.all(labels == 0))
    def test_works_through_detection_engine(self):
        data = {
            "A": ["A0"] * 19 + ["A1"],
            "B": ["B0"] * 19 + ["B1"],
        }

        prepared = make_prepared_data(data)

        engine = DetectionEngine()

        result = engine.detect(
            prepared,
            algorithm="categorical_knn",
            params={
                "n_neighbors": 3,
                "contamination": 0.05,
            },
        )

        self.assertEqual(result.summary.total_samples, 20)
        self.assertEqual(result.summary.anomaly_count, 1)
        self.assertEqual(result.summary.normal_count, 19)

        anomalies = result.records[
            result.records["label"] == 1
        ]

        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies.iloc[0]["A"], "A1")
        self.assertEqual(anomalies.iloc[0]["B"], "B1")
    def test_rejects_invalid_n_neighbors(self):
        prepared = make_prepared_data({
            "A": ["A0", "A1", "A0"],
            "B": ["B0", "B1", "B0"],
        })

        detector = CategoricalKNNDetector(
            params={
                "n_neighbors": 3,
                "contamination": 0.05,
            }
        )

        with self.assertRaises(ValueError):
            detector.fit_predict(prepared)
if __name__ == "__main__":
    unittest.main()