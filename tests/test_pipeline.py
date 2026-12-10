import unittest

import numpy as np
import pandas as pd

from helpers import CLEAN, roles_from_manifest, sample
from anomalyinsight.config import PreprocessConfig
from anomalyinsight.contracts import ColumnRoles
from anomalyinsight.errors import PreparationError, RoleError
from anomalyinsight.loader import load_file
from anomalyinsight.pipeline import decide_kind, prepare, quick_prepare
from anomalyinsight.profiler import profile_dataframe
from anomalyinsight.roles import suggest_roles

TABULAR = ["numeric_sensors.csv", "categorical_transactions.csv", "mixed_customers.xlsx"]


def load(name):
    return load_file(sample(name)).df


def run(name, cfg=None, algorithm=None):
    return prepare(load(name), roles_from_manifest(CLEAN[name]), cfg, algorithm)


class TestSampleDatasets(unittest.TestCase):
    def test_kind_and_internal_consistency(self):
        for name, entry in CLEAN.items():
            with self.subTest(name):
                p = run(name)
                self.assertEqual(p.kind, entry["expected_kind"])
                p.validate()
                self.assertTrue(np.isfinite(p.X).all())
                self.assertEqual(p.X.shape[0], len(p.row_ids))
                self.assertEqual(len(p.X_raw), len(p.row_ids))
                self.assertGreater(len(p.steps), 1)
                self.assertTrue(p.summary()["n_steps"] > 0)

    def test_labels_are_aligned_with_original_rows(self):
        for name in TABULAR:
            with self.subTest(name):
                df = load(name)
                p = run(name)
                np.testing.assert_array_equal(p.y_true, df.loc[p.row_ids, "is_anomaly"].to_numpy())
                self.assertEqual(int(p.y_true.sum()), int(df["is_anomaly"].sum()))

    def test_univariate_ts_labels(self):
        df = load("ts_univariate.csv")
        p = run("ts_univariate.csv")
        self.assertEqual(int(p.y_true.sum()), int(df["is_anomaly"].sum()))
        np.testing.assert_array_equal(p.y_true, df.loc[p.row_ids, "is_anomaly"].to_numpy())

    def test_ids_targets_and_excluded_never_reach_the_model(self):
        for name, entry in CLEAN.items():
            with self.subTest(name):
                p = run(name)
                banned = {entry["roles"].get("id_col"), entry["roles"]["target"], *entry["roles"].get("excluded", []),
                          entry["roles"].get("timestamp"), entry["roles"].get("entity_id")} - {None}
                for col in banned:
                    self.assertNotIn(col, p.raw_feature_names)
                    self.assertFalse(any(n.split("=")[0].split("__")[0] == col for n in p.feature_names), col)

    def test_numeric_dataset_anomalies_are_visible_in_scaled_data(self):
        p = run("numeric_sensors.csv")
        score = np.abs(p.X).max(axis=1)
        self.assertGreater(score[p.y_true == 1].mean(), 3 * score[p.y_true == 0].mean())

    def test_categorical_dataset_exposes_rare_structures(self):
        p = run("categorical_transactions.csv", PreprocessConfig(rare_threshold=0.02))    # «Zanjan» ≈ 1.5٪ ردیف‌هاست
        rv = p.meta["rare_values"]
        self.assertIn("zanjan", set(rv["value"]))                                 # شهر نادر (حروف کوچک شد)
        self.assertEqual(run("categorical_transactions.csv").meta["rare_values"].shape[0], 0)   # آستانه‌ی پیش‌فرض 1٪
        self.assertGreater(len(p.meta["rare_combinations"]), 0)
        self.assertEqual(p.X.shape[1], sum(i["n_columns"] for i in p.meta["encoding"].values()))

    def test_mixed_has_distance_matrix_and_both_representations(self):
        p = run("mixed_customers.xlsx")
        n = p.n_rows
        self.assertEqual(p.distance_matrix.shape, (n, n))
        np.testing.assert_allclose(np.diag(p.distance_matrix), 0)
        self.assertEqual(p.raw_feature_names[:3], ["age", "income", "calls_per_month"])
        self.assertTrue({"city", "plan", "gender"} <= set(p.raw_feature_names))
        # ناهنجاری‌ها باید به‌طور میانگین از بقیه دورتر باشند
        far = p.distance_matrix.mean(axis=1)
        self.assertGreater(far[p.y_true == 1].mean(), far[p.y_true == 0].mean())


class TestNoLeakageAndInvariance(unittest.TestCase):
    def test_changing_target_or_id_does_not_change_X(self):
        rng = np.random.default_rng(0)
        for name in TABULAR:
            with self.subTest(name):
                df, entry = load(name), CLEAN[name]
                base = prepare(df, roles_from_manifest(entry))
                df2 = df.copy()
                df2[entry["roles"]["target"]] = rng.integers(0, 2, len(df2))
                df2[entry["roles"]["id_col"]] = rng.permutation(len(df2))
                other = prepare(df2, roles_from_manifest(entry))
                np.testing.assert_array_equal(base.X, other.X)
                self.assertFalse(np.array_equal(base.y_true, other.y_true))

    def test_row_order_does_not_matter(self):
        for name in TABULAR:
            with self.subTest(name):
                df, entry = load(name), CLEAN[name]
                a = prepare(df, roles_from_manifest(entry))
                b = prepare(df.sample(frac=1, random_state=1), roles_from_manifest(entry))
                order = np.argsort(b.row_ids)
                np.testing.assert_allclose(a.X, b.X[order])
                np.testing.assert_array_equal(a.y_true, b.y_true[order])
                if a.distance_matrix is not None:
                    np.testing.assert_allclose(a.distance_matrix, b.distance_matrix[np.ix_(order, order)], atol=1e-6)

    def test_timeseries_row_order_does_not_matter(self):
        df, entry = load("ts_multivariate_devices.csv"), CLEAN["ts_multivariate_devices.csv"]
        a = prepare(df, roles_from_manifest(entry))
        b = prepare(df.sample(frac=1, random_state=5), roles_from_manifest(entry))
        np.testing.assert_allclose(a.X, b.X)
        np.testing.assert_array_equal(a.row_ids, b.row_ids)

    def test_deterministic(self):
        a, b = run("mixed_customers.xlsx"), run("mixed_customers.xlsx")
        np.testing.assert_array_equal(a.X, b.X)
        np.testing.assert_array_equal(a.distance_matrix, b.distance_matrix)

    def test_input_dataframe_is_not_modified(self):
        df = load("mixed_customers.xlsx")
        before = df.copy(deep=True)
        prepare(df, roles_from_manifest(CLEAN["mixed_customers.xlsx"]))
        pd.testing.assert_frame_equal(df, before)


class TestRowIdsAndHelpers(unittest.TestCase):
    def test_raw_values_match_original_rows(self):
        df = load("numeric_sensors.csv")
        p = run("numeric_sensors.csv")
        for col in ["f1", "f3"]:
            orig = df.loc[p.row_ids, col].to_numpy()
            seen = ~p.imputed_mask | ~np.isnan(orig)
            np.testing.assert_allclose(p.X_raw[col].to_numpy()[~np.isnan(orig)], orig[~np.isnan(orig)])
        self.assertTrue((p.X_raw.isna().sum() == 0).all())

    def test_original_rows_helper(self):
        df = load("ts_multivariate_devices.csv")
        p = run("ts_multivariate_devices.csv")
        rows = p.original_rows(df, positions=[0, 1, 2])
        self.assertEqual(rows.index.tolist(), p.row_ids[:3].tolist())
        self.assertEqual(len(p.original_rows(df)), p.n_rows)


class TestPolicies(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60), "c": rng.choice(["x", "y"], 60)})
        self.df.loc[5] = self.df.loc[4]                                         # ردیف تکراری
        self.df.loc[[10, 11], "a"] = np.nan
        self.df.loc[12, "c"] = None
        self.df.loc[20, ["a", "b", "c"]] = np.nan                               # ردیف کاملاً خالی
        self.df.index.name = "row_id"
        self.roles = ColumnRoles(features=["a", "b", "c"])

    def test_all_missing_rows_dropped_and_recorded(self):
        p = prepare(self.df, self.roles)
        self.assertNotIn(20, p.row_ids)
        self.assertEqual(p.meta["dropped_rows"]["all_features_missing"].tolist(), [20])

    def test_duplicates_keep_vs_drop(self):
        keep = prepare(self.df, self.roles)
        drop = prepare(self.df, self.roles, PreprocessConfig(duplicates="drop"))
        self.assertIn(5, keep.row_ids)
        self.assertNotIn(5, drop.row_ids)
        self.assertEqual(drop.meta["dropped_rows"]["duplicate"].tolist(), [5])

    def test_missing_drop_rows(self):
        p = prepare(self.df, self.roles, PreprocessConfig(missing_numeric="drop_rows", missing_categorical="drop_rows"))
        for i in (10, 11, 12, 20):
            self.assertNotIn(i, p.row_ids)
        self.assertEqual(sorted(p.meta["dropped_rows"]["missing_numeric"].tolist()), [10, 11])
        self.assertFalse(p.imputed_mask.any())

    def test_imputed_mask(self):
        p = prepare(self.df, self.roles)
        flagged = set(p.row_ids[p.imputed_mask].tolist())
        self.assertEqual(flagged, {10, 11, 12})

    def test_max_rows_sampling_is_deterministic_and_recorded(self):
        cfg = PreprocessConfig(max_rows=30, random_state=7)
        a, b = prepare(self.df, self.roles, cfg), prepare(self.df, self.roles, cfg)
        self.assertEqual(a.n_rows, 30)
        np.testing.assert_array_equal(a.row_ids, b.row_ids)
        self.assertEqual(len(a.meta["dropped_rows"]["sampled_out"]), len(self.df) - 1 - 30)
        self.assertTrue(np.all(np.diff(a.row_ids) > 0))                          # ترتیب اصلی حفظ می‌شود
        c = prepare(self.df, self.roles, PreprocessConfig(max_rows=30, random_state=8))
        self.assertFalse(np.array_equal(a.row_ids, c.row_ids))

    def test_max_rows_ignored_for_timeseries(self):
        from helpers import make_ts_df
        p = prepare(make_ts_df(80), ColumnRoles(features=["v"], timestamp="t", entity_id="dev"),
                    PreprocessConfig(max_rows=20))
        self.assertEqual(p.n_rows, 80)

    def test_gower_skipped_above_limit(self):
        p = prepare(self.df, self.roles, PreprocessConfig(gower_max_rows=20))
        self.assertEqual(p.kind, "mixed")
        self.assertIsNone(p.distance_matrix)
        self.assertIn("distance_skipped_reason", p.meta)
        self.assertTrue(any("Gower" in w for w in p.warnings))
        self.assertIsNone(prepare(self.df, self.roles, PreprocessConfig(compute_distance=False)).distance_matrix)

    def test_algorithm_selects_scaler(self):
        df, r = load("numeric_sensors.csv"), roles_from_manifest(CLEAN["numeric_sensors.csv"])
        raw = prepare(df, r, algorithm="isolation_forest")
        np.testing.assert_array_equal(raw.X, raw.X_raw.to_numpy())
        self.assertEqual(raw.meta["scaler"], "none")
        lof = prepare(df, r, algorithm="lof")
        self.assertEqual(lof.meta["scaler"], "robust")
        self.assertFalse(np.array_equal(lof.X, lof.X_raw.to_numpy()))
        self.assertEqual(lof.meta["algorithm"], "lof")


class TestRegressions(unittest.TestCase):
    """باگ‌هایی که fuzz پیدا کرد؛ نباید برگردند."""

    def test_mixed_with_dropped_rows_and_shuffled_index_keeps_distance_aligned(self):
        rng = np.random.default_rng(0)
        n = 60
        df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(list("xyz"), n)})
        df.loc[[3, 17], ["a", "b", "c"]] = np.nan                               # ردیف‌های کاملاً خالی حذف می‌شوند
        df.index = pd.Index(rng.permutation(1000)[:n], name="row_id")             # ایندکس نامرتب
        p = prepare(df, ColumnRoles(features=["a", "b", "c"]))
        self.assertEqual(p.n_rows, n - 2)
        self.assertEqual(p.distance_matrix.shape, (n - 2, n - 2))
        from anomalyinsight.mixed import gower_distance
        expected = gower_distance(p.X_raw[["a", "b"]], p.X_raw[["c"]])
        np.testing.assert_allclose(p.distance_matrix, expected, atol=1e-6)       # ردیف i دقیقاً نمونه‌ی i

    def test_mixed_with_boolean_column_and_dropped_rows(self):
        rng = np.random.default_rng(1)
        n = 50
        df = pd.DataFrame({"a": rng.normal(size=n), "f": rng.choice(["yes", "no"], n), "c": rng.choice(list("xyz"), n)})
        df.loc[7, ["a", "f", "c"]] = np.nan
        p = prepare(df, ColumnRoles(features=["a", "f", "c"]))
        self.assertEqual(p.distance_matrix.shape, (n - 1, n - 1))

    def test_huge_magnitudes_become_missing_not_overflow(self):
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1e300, 5.0] * 10, "y": np.arange(60, dtype=float)})
        p = prepare(df, ColumnRoles(features=["x", "y"]), PreprocessConfig(scaler="standard"))
        self.assertTrue(np.isfinite(p.X).all())
        self.assertTrue(any("1e+100" in w for w in p.warnings))
        self.assertEqual(int(p.imputed_mask.sum()), 10)


class TestKindAndErrors(unittest.TestCase):
    def test_decide_kind(self):
        cases = [(["numeric", "boolean"], "numeric"), (["numeric", "categorical"], "mixed"),
                 (["categorical", "boolean"], "categorical"), (["boolean"], "categorical"),
                 (["numeric", "categorical", "boolean"], "mixed")]
        for types, expected in cases:
            with self.subTest(types):
                r = ColumnRoles(features=[f"c{i}" for i in range(len(types))],
                                dtypes={f"c{i}": t for i, t in enumerate(types)})
                self.assertEqual(decide_kind(r), expected)
        self.assertEqual(decide_kind(ColumnRoles(features=["a"], dtypes={"a": "numeric"}, timestamp="t")), "timeseries")

    def test_booleans_follow_the_dataset(self):
        rng = np.random.default_rng(0)
        flags = rng.choice(["yes", "no"], 80)
        num = prepare(pd.DataFrame({"x": rng.normal(size=80), "f": flags}), ColumnRoles(features=["x", "f"]))
        self.assertEqual(num.kind, "numeric")
        self.assertEqual(sorted(set(num.X_raw["f"])), [0.0, 1.0])
        cat = prepare(pd.DataFrame({"f": flags, "g": rng.choice(list("ab"), 80)}), ColumnRoles(features=["f", "g"]))
        self.assertEqual(cat.kind, "categorical")
        self.assertEqual(sorted(set(cat.X_raw["f"])), ["0", "1"])

    def test_error_types(self):
        df = load("numeric_sensors.csv")
        with self.assertRaises(RoleError) as cm:
            prepare(df, ColumnRoles(features=["nope"]))
        self.assertTrue(cm.exception.user_message)
        self.assertEqual(cm.exception.code, "COLUMN_NOT_FOUND")
        with self.assertRaises(ValueError):
            prepare(df, ColumnRoles(features=["f1"]), PreprocessConfig(scaler="zscore"))
        with self.assertRaises(PreparationError) as cm:
            prepare(df.head(3).assign(f1=1.0), ColumnRoles(features=["f1"]))
        self.assertIn(cm.exception.code, ("NO_VARIATION", "TOO_FEW_ROWS"))
        with self.assertRaises(PreparationError) as cm:
            prepare(pd.DataFrame({"x": [np.nan] * 5 + [1.0], "y": [1.0] * 6}),
                    ColumnRoles(features=["x"]), PreprocessConfig(missing_numeric="drop_rows"))
        self.assertEqual(cm.exception.code, "TOO_FEW_ROWS")

    def test_no_true_anomalies_warns(self):
        df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=50), "y": 0})
        p = prepare(df, ColumnRoles(features=["x"], target="y", target_kind="anomaly_label", anomaly_value=1))
        self.assertEqual(int(p.y_true.sum()), 0)
        self.assertTrue(any("Precision" in w or "ناهنجاری" in w for w in p.warnings))


class TestPersianEndToEnd(unittest.TestCase):
    def test_cp1256_semicolon_file(self):
        df = load("messy_persian_cp1256_semicolon.csv")
        roles = suggest_roles(df)
        self.assertEqual(sorted(roles.features), ["درآمد", "سن", "شهر", "وضعیت"])
        p = prepare(df, roles)
        self.assertEqual(p.kind, "mixed")
        self.assertEqual(set(p.X_raw["شهر"]), {"تهران", "شیراز", "تبریز"})            # ي عربی → ی فارسی
        self.assertEqual(set(p.X_raw["وضعیت"]), {"فعال", "غیرفعال"})
        self.assertFalse(p.X_raw["سن"].isna().any())                                  # '-' با میانه پر شد
        self.assertTrue(p.imputed_mask.sum() >= 4)
        self.assertTrue(p.X_raw["درآمد"].between(20, 91).all())                      # «38,9» → 38.9

    def test_persian_digits_and_thousands(self):
        df = load("messy_persian_digits_utf8bom.csv")
        r = ColumnRoles(features=["سن", "حقوق"])
        p = prepare(df, r)
        self.assertEqual(p.X_raw["سن"].iloc[0], 20.0)
        self.assertEqual(p.X_raw["حقوق"].iloc[1], 1037.0)


class TestQuickPrepare(unittest.TestCase):
    def test_from_path_and_from_dataframe(self):
        load_res, prof, roles, p = quick_prepare(sample("numeric_sensors.csv"), algorithm="lof")
        self.assertEqual(p.kind, "numeric")
        self.assertEqual(prof.n_rows, 1000)
        _, _, _, p2 = quick_prepare(load_res.df)
        self.assertEqual(p2.X.shape, p.X.shape)


if __name__ == "__main__":
    unittest.main()
