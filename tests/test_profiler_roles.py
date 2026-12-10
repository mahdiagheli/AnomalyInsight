import unittest

import numpy as np
import pandas as pd

from helpers import CLEAN, roles_from_manifest, sample
from anomalyinsight import config as C
from anomalyinsight.contracts import ColumnRoles
from anomalyinsight.loader import load_file
from anomalyinsight.profiler import infer_column_type, profile_column, profile_dataframe
from anomalyinsight.roles import guess_anomaly_value, labels_to_binary, resolve_roles, suggest_roles


def T(values, **kw):
    return infer_column_type(pd.Series(values, **kw))[0]


class TestTypeInference(unittest.TestCase):
    def test_types(self):
        n = 100
        cases = {
            C.T_NUMERIC: [list(np.random.default_rng(0).normal(size=n)), [float(i) for i in range(n)],
                          ["۱۲٫۵" if i % 2 else "3.5" for i in range(n)],              # ارقام فارسی
                          [f"{1000 + i:,}" for i in range(n)],                           # هزارگان
                          [f"{i},5" for i in range(n)]],                                 # اعشار با کاما
            C.T_BOOLEAN: [[True, False] * 50, [0, 1] * 50, ["yes", "no"] * 50, ["بله", "خیر"] * 50, [0.0, 1.0] * 50],
            C.T_CATEGORICAL: [["a", "b", "c"] * 33 + ["a"], pd.Categorical(["x", "y"] * 50 + ["z"] * 0)],
            C.T_DATETIME: [pd.date_range("2024-01-01", periods=n).astype(str).tolist(),
                           pd.date_range("2024-01-01", periods=n, freq="h"),
                           [f"2024/01/{1 + i % 28:02d} 10:00" for i in range(n)]],
            C.T_TEXT: [[f"user_{i}@example.com" for i in range(n)], ["x" * 70 + str(i) for i in range(n)]],
            C.T_EMPTY: [[np.nan] * n, [None] * n, ["-", "N/A"] * 50],
        }
        for expected, lists in cases.items():
            for vals in lists:
                with self.subTest(expected=expected, sample=str(vals[:2])):
                    self.assertEqual(T(vals), expected)

    def test_mixed_garbage_numeric_column_is_not_numeric(self):
        self.assertEqual(T(["10", "20", "abc", "xyz", "30", "oops"] * 10), C.T_CATEGORICAL)

    def test_two_value_numeric_not_01_stays_numeric(self):
        self.assertEqual(T([10, 20] * 50), C.T_NUMERIC)

    def test_jalali_dates_get_a_note(self):
        t, notes = infer_column_type(pd.Series([f"1403/05/{1 + i % 28:02d}" for i in range(60)]))
        self.assertEqual(t, C.T_DATETIME)
        self.assertTrue(any("شمسی" in n for n in notes))


class TestColumnProfile(unittest.TestCase):
    def test_numeric_stats_are_exact(self):
        s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 100.0], name="v")
        p = profile_column(s)
        self.assertEqual(p.dtype, C.T_NUMERIC)
        self.assertAlmostEqual(p.stats["mean"], 14.5)
        self.assertAlmostEqual(p.stats["median"], 5.5)
        self.assertEqual(p.stats["min"], 1.0)
        self.assertEqual(p.stats["max"], 100.0)
        self.assertEqual(p.stats["n_iqr_outliers"], 1)                                # فقط 100
        self.assertEqual(p.n_missing, 0)
        self.assertEqual(p.n_unique, 10)

    def test_missing_tokens_count_as_missing(self):
        p = profile_column(pd.Series(["a", "b", "-", "N/A", None, "a", "none", "b"] * 5, name="c"))
        self.assertEqual(p.n_missing, 4 * 5)
        self.assertEqual(p.n_unique, 2)

    def test_arabic_persian_variants_are_merged_and_noted(self):
        p = profile_column(pd.Series(["شيراز", "شیراز", "تهران"] * 10, name="city"))
        self.assertEqual(p.n_unique, 2)
        self.assertTrue(any("ي" in n for n in p.notes))

    def test_constant_and_near_constant(self):
        const = profile_column(pd.Series([5] * 50, name="k"))
        near = profile_column(pd.Series([1.0] * 199 + [50.0], name="n"))
        self.assertTrue(const.is_constant and not const.is_near_constant)
        self.assertTrue(near.is_near_constant and not near.is_constant)

    def test_id_detection(self):
        n = 200
        rng = np.random.default_rng(0)
        ids = {"order_id": profile_column(pd.Series(np.arange(1000, 1000 + n), name="order_id")),
               "uuid": profile_column(pd.Series([f"u-{i:06d}" for i in range(n)], name="x")),
               "shuffled_int": profile_column(pd.Series(rng.permutation(n), name="customer_id"))}
        for k, p in ids.items():
            with self.subTest(k):
                self.assertTrue(p.is_id_candidate)
        not_ids = {"continuous": profile_column(pd.Series(rng.normal(size=n), name="reading")),
                   "plain_int": profile_column(pd.Series(rng.integers(0, 50, n), name="age")),
                   "category": profile_column(pd.Series(rng.choice(list("abc"), n), name="grp"))}
        for k, p in not_ids.items():
            with self.subTest(k):
                self.assertFalse(p.is_id_candidate)

    def test_low_cardinality_numeric_flag(self):
        p = profile_column(pd.Series(np.random.default_rng(0).integers(0, 4, 500), name="rating"))
        self.assertEqual(p.dtype, C.T_NUMERIC)
        self.assertTrue(p.low_cardinality_numeric)

    def test_inf_is_reported(self):
        p = profile_column(pd.Series([1.0, 2.0, np.inf, 3.0, 4.0] * 5, name="x"))
        self.assertEqual(p.stats["n_inf"], 5)


class TestDatasetProfile(unittest.TestCase):
    def test_duplicates_missing_and_warnings(self):
        df = pd.DataFrame({"a": [1, 2, 2, 4] * 10, "b": ["x", "y", "y", None] * 10, "c": [7] * 40})
        p = profile_dataframe(df)
        self.assertEqual(p.n_rows, 40)
        self.assertGreater(p.n_duplicate_rows, 0)
        self.assertEqual(p.total_missing_cells, 10)
        self.assertIn("c", p.constant_columns)
        self.assertTrue(any("ثابت" in w for w in p.warnings))
        f = p.to_frame()
        self.assertEqual(list(f["column"]), ["a", "b", "c"])

    def test_profiles_every_sample_dataset(self):
        for name in CLEAN:
            with self.subTest(name):
                r = load_file(sample(name))
                p = profile_dataframe(r.df)
                self.assertEqual(p.n_cols, r.df.shape[1])
                self.assertEqual(sum(p.type_counts.values()), p.n_cols)


class TestRoles(unittest.TestCase):
    def test_suggestions_match_manifest(self):
        for name, entry in CLEAN.items():
            with self.subTest(name):
                df = load_file(sample(name)).df
                got = suggest_roles(df)
                exp = roles_from_manifest(entry)
                self.assertEqual(sorted(got.features), sorted(exp.features))
                self.assertEqual((got.id_col, got.target, got.timestamp, got.entity_id),
                                 (exp.id_col, exp.target, exp.timestamp, exp.entity_id))
                self.assertEqual(got.target_kind, "anomaly_label")
                self.assertEqual(got.anomaly_value, 1)
                self.assertEqual(sorted(got.excluded), sorted(exp.excluded))
                self.assertTrue(all(c in got.reasons for c in got.excluded))

    def test_label_like_columns_never_become_features(self):
        df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=100), "is_fraud": [0, 1] * 50,
                           "fraud_score": np.linspace(0, 1, 100), "churn": [0, 0, 1, 0] * 25})
        r = suggest_roles(df)
        self.assertEqual(r.features, ["x"])
        self.assertEqual(r.target, "is_fraud")

    def test_assume_timeseries_switch(self):
        df = load_file(sample("ts_univariate.csv")).df
        self.assertIsNone(suggest_roles(df, assume_timeseries=False).timestamp)
        self.assertEqual(suggest_roles(df, assume_timeseries=True).timestamp, "timestamp")

    def test_categorical_excluded_in_timeseries(self):
        df = load_file(sample("ts_multivariate_devices.csv")).df
        df["region"] = np.where(np.arange(len(df)) % 2, "n", "s")
        r = suggest_roles(df)
        self.assertIn("region", r.excluded)
        self.assertNotIn("region", r.features)

    def test_guess_anomaly_value(self):
        self.assertEqual(guess_anomaly_value(pd.Series([0, 1, 0, 0])), 1)
        self.assertEqual(guess_anomaly_value(pd.Series([False, True, False])), 1)
        self.assertEqual(guess_anomaly_value(pd.Series(["normal", "Anomaly", "normal"])), "Anomaly")
        self.assertEqual(guess_anomaly_value(pd.Series(["a", "a", "a", "b"])), "b")        # اقلیت

    def test_labels_to_binary(self):
        self.assertEqual(labels_to_binary(pd.Series([0, 1, 1, 0]), 1).tolist(), [0, 1, 1, 0])
        self.assertEqual(labels_to_binary(pd.Series([0.0, 1.0, np.nan]), 1).tolist(), [0, 1, 0])
        self.assertEqual(labels_to_binary(pd.Series([True, False]), True).tolist(), [1, 0])
        self.assertEqual(labels_to_binary(pd.Series(["Anomaly ", "normal", None, "ANOMALY"]), "anomaly").tolist(), [1, 0, 0, 1])
        self.assertEqual(labels_to_binary(pd.Series(["no", "yes"]), "yes").tolist(), [0, 1])


class TestResolveRoles(unittest.TestCase):
    def setUp(self):
        self.df = load_file(sample("numeric_sensors.csv")).df

    def codes(self, roles, df=None):
        return [(i.level, i.code) for i in resolve_roles(self.df if df is None else df, roles)[1]]

    def test_feature_with_other_role_is_removed_with_warning(self):
        r = ColumnRoles(features=["id", "f1", "is_anomaly", "f2", "f1"], id_col="id", target="is_anomaly")
        fixed, issues = resolve_roles(self.df, r)
        self.assertEqual(fixed.features, ["f1", "f2"])
        self.assertEqual(sum(i.code == "FEATURE_HAS_ROLE" for i in issues), 2)

    def test_errors(self):
        self.assertIn(("error", "NO_FEATURES"), self.codes(ColumnRoles(features=[])))
        self.assertIn(("error", "COLUMN_NOT_FOUND"), self.codes(ColumnRoles(features=["nope"])))
        self.assertIn(("error", "COLUMN_NOT_FOUND"), self.codes(ColumnRoles(features=["f1"], target="zzz")))
        self.assertIn(("error", "BAD_TIMESTAMP"), self.codes(ColumnRoles(features=["f1"], timestamp="f2")))

    def test_entity_without_timestamp_is_ignored(self):
        r = ColumnRoles(features=["f1"], entity_id="id")
        fixed, issues = resolve_roles(self.df, r)
        self.assertIsNone(fixed.entity_id)
        self.assertIn(("warning", "ENTITY_WITHOUT_TIME"), [(i.level, i.code) for i in issues])

    def test_unusable_types_and_missing_anomaly_value(self):
        df = self.df.assign(note=[f"free text number {i} " * 5 for i in range(len(self.df))])
        fixed, issues = resolve_roles(df, ColumnRoles(features=["f1", "note"], target="is_anomaly",
                                                       target_kind="anomaly_label", anomaly_value=7))
        self.assertEqual(fixed.features, ["f1"])
        got = {i.code for i in issues}
        self.assertIn("UNUSABLE_TYPE", got)
        self.assertIn("ANOMALY_VALUE_ABSENT", got)

    def test_input_roles_are_not_mutated(self):
        r = ColumnRoles(features=["id", "f1"], id_col="id")
        resolve_roles(self.df, r)
        self.assertEqual(r.features, ["id", "f1"])


if __name__ == "__main__":
    unittest.main()
