"""تست‌های پیش‌پردازش عددی، دسته‌ای و فاصله‌ی Gower."""
import unittest

import numpy as np
import pandas as pd

from helpers import sample
from anomalyinsight.categorical import (encode_categorical, fill_missing_categorical, find_rare_combinations,
                                        find_rare_values, coerce_categorical_columns)
from anomalyinsight.config import PreprocessConfig
from anomalyinsight.errors import PreparationError
from anomalyinsight.loader import load_file
from anomalyinsight.mixed import estimate_distance_memory_mb, gower_distance
from anomalyinsight.numeric import (choose_scaler, coerce_boolean_columns, coerce_numeric_columns,
                                    prepare_numeric_block)


def block(df, cfg=None, bools=()):
    cfg = cfg or PreprocessConfig()
    return prepare_numeric_block(df, list(bools), cfg, [], [])


class TestNumeric(unittest.TestCase):
    def test_coercion_of_messy_strings(self):
        df = pd.DataFrame({"a": ["۱۲٫۵", "1,234.5", "-", "abc", None, "7"], "b": [1, 2, np.inf, 4, 5, -999]})
        warns = []
        out = coerce_numeric_columns(df, ["a", "b"], PreprocessConfig(invalid_values=(-999,)), warns)
        self.assertEqual(out["a"].tolist()[:1] + [out["a"].tolist()[-1]], [12.5, 7.0])
        self.assertTrue(np.isnan(out["a"].iloc[3]))                       # abc
        self.assertTrue(np.isnan(out["b"].iloc[2]) and np.isnan(out["b"].iloc[5]))   # inf و -999
        self.assertEqual(sum("غیرقابل" in w or "قابل‌تبدیل" in w for w in warns), 1)
        self.assertTrue(any("بی‌نهایت" in w for w in warns))
        self.assertTrue(any("نگهبان" in w for w in warns))

    def test_boolean_coercion(self):
        out = coerce_boolean_columns(pd.DataFrame({"f": ["yes", "no", "بله", "خیر", None, "maybe"]}), ["f"], [])
        self.assertEqual(out["f"].fillna(-1).tolist(), [1, 0, 1, 0, -1, -1])

    def test_imputation_strategies(self):
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 100.0, 3.0]})
        for strat, expected in [("median", 2.5), ("mean", 26.5), ("zero", 0.0), ("constant", 9.0)]:
            with self.subTest(strat):
                cfg = PreprocessConfig(missing_numeric=strat, missing_numeric_constant=9.0, scaler="none")
                b = block(df, cfg)
                self.assertAlmostEqual(b.raw["x"].iloc[2], expected)
                self.assertTrue(b.imputed_mask.tolist() == [False, False, True, False, False])

    def test_boolean_is_imputed_with_mode_and_not_scaled(self):
        df = pd.DataFrame({"flag": [1.0, 1.0, np.nan, 0.0, 1.0], "x": [1.0, 2.0, 3.0, 4.0, 50.0]})
        b = block(df, bools=["flag"])
        self.assertEqual(b.raw["flag"].tolist(), [1, 1, 1, 0, 1])
        self.assertEqual(sorted(set(b.X[:, 0].tolist())), [0.0, 1.0])          # Boolean مقیاس‌بندی نمی‌شود

    def test_constant_dropped_but_near_constant_kept(self):
        rng = np.random.default_rng(0)
        near = np.ones(300); near[7] = 80
        df = pd.DataFrame({"const": [3.0] * 300, "near": near, "ok": rng.normal(size=300)})
        warns = []
        b = prepare_numeric_block(df, [], PreprocessConfig(), [], warns)
        self.assertEqual(b.raw_names, ["near", "ok"])
        self.assertEqual(b.dropped_constant, ["const"])
        self.assertTrue(any("تقریباً ثابت" in w for w in warns))

    def test_robust_scaling_centers_on_median(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"x": np.concatenate([rng.normal(10, 2, 499), [1e6]])})
        b = block(df)
        self.assertAlmostEqual(float(np.median(b.X[:, 0])), 0.0, places=9)
        self.assertLess(abs(b.X[:-1, 0]).max(), 10)                            # ناهنجاری بقیه را له نکرده است
        s = block(df, PreprocessConfig(scaler="standard"))
        self.assertLess(abs(s.X[:-1, 0]).max(), 0.1)                            # Standard: ناهنجاری همه را فشرده کرد

    def test_scaler_none_keeps_values(self):
        df = pd.DataFrame({"x": [1.0, 5.0, 9.0, 2.0], "y": [4.0, 3.0, 8.0, 1.0]})
        b = block(df, PreprocessConfig(scaler="none"))
        np.testing.assert_array_equal(b.X, df.to_numpy())

    def test_choose_scaler_by_algorithm(self):
        for algo, expected in [("isolation_forest", "none"), ("Isolation Forest", "none"), ("LOF", "robust"),
                               ("PCA", "standard"), ("unknown-algo", "robust"), (None, "robust")]:
            with self.subTest(algo):
                self.assertEqual(choose_scaler(PreprocessConfig(algorithm=algo)), expected)
        self.assertEqual(choose_scaler(PreprocessConfig(algorithm="lof", scaler="minmax")), "minmax")

    def test_missing_indicator(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 5.0]})
        b = block(df, PreprocessConfig(add_missing_indicator=True, scaler="none"))
        self.assertEqual(b.names, ["x", "y", "x__was_missing"])
        self.assertEqual(b.X[:, 2].tolist(), [0, 1, 0, 0])

    def test_all_constant_gives_empty_block(self):
        b = block(pd.DataFrame({"a": [1.0] * 5, "b": [2.0] * 5}))
        self.assertEqual(b.X.shape, (5, 0))


class TestCategorical(unittest.TestCase):
    def test_normalization_merges_variants_and_missing_tokens(self):
        df = pd.DataFrame({"city": ["شيراز", "شیراز", " شیراز ", "Tehran", "tehran", "-", "N/A", None]})
        out = coerce_categorical_columns(df, ["city"], PreprocessConfig())
        self.assertEqual(out["city"].dropna().nunique(), 2)
        self.assertEqual(int(out["city"].isna().sum()), 3)
        self.assertNotIn("ي", "".join(out["city"].dropna()))
        raw = coerce_categorical_columns(df, ["city"], PreprocessConfig(normalize_text=False))
        self.assertGreater(raw["city"].nunique(), 2)

    def test_fill_missing(self):
        df = pd.DataFrame({"a": ["x", "x", None, "y"]})
        f, mask, n = fill_missing_categorical(df, PreprocessConfig())
        self.assertEqual((f["a"].iloc[2], n, mask.tolist()), ("__MISSING__", 1, [False, False, True, False]))
        f2, _, _ = fill_missing_categorical(df, PreprocessConfig(missing_categorical="mode"))
        self.assertEqual(f2["a"].iloc[2], "x")

    def test_rare_values(self):
        s = ["common"] * 195 + ["rare1"] * 3 + ["rare2"] * 2
        r = find_rare_values(pd.DataFrame({"c": s}), threshold=0.02)
        self.assertEqual(sorted(r["value"]), ["rare1", "rare2"])
        self.assertEqual(r.set_index("value").loc["rare2", "count"], 2)

    def test_rare_combinations_on_sample_dataset(self):
        df = load_file(sample("categorical_transactions.csv")).df
        res = find_rare_combinations(df[["city", "product", "payment", "channel"]])
        self.assertGreater(len(res), 0)
        hit = res[((res.value_a == "Monitor") & (res.value_b == "cash")) | ((res.value_a == "cash") & (res.value_b == "Monitor"))]
        self.assertEqual(len(hit), 1)
        self.assertEqual(int(hit["count"].iloc[0]), int(((df["product"] == "Monitor") & (df["payment"] == "cash")).sum()))

    def test_onehot_structure(self):
        df = pd.DataFrame({"a": list("xyzxyzxyz"), "b": list("pqrpqrpqr")})
        enc = encode_categorical(df, PreprocessConfig(), [], [])
        self.assertEqual(enc.X.shape, (9, 6))
        np.testing.assert_array_equal(enc.X.sum(axis=1), np.full(9, 2.0))         # هر ستون دقیقاً یک 1
        self.assertEqual(enc.names[:3], ["a=x", "a=y", "a=z"])

    def test_high_cardinality_auto_uses_frequency(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"hi": rng.choice([f"v{i}" for i in range(40)], 400), "lo": rng.choice(list("abc"), 400)})
        enc = encode_categorical(df, PreprocessConfig(), [], [])
        self.assertEqual(enc.info["hi"]["encoding"], "frequency")
        self.assertEqual(enc.info["lo"]["encoding"], "onehot")
        self.assertEqual(enc.X.shape, (400, 1 + 3))
        counts = df["hi"].value_counts() / 400
        np.testing.assert_allclose(enc.X[:, 0], df["hi"].map(counts).to_numpy())

    def test_forced_onehot_groups_rare_into_other(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"hi": rng.choice([f"v{i}" for i in range(30)], 600)})
        warns = []
        enc = encode_categorical(df, PreprocessConfig(categorical_encoding="onehot", max_onehot_cardinality=10), [], warns)
        self.assertEqual(enc.X.shape[1], 10)
        self.assertIn("hi=__OTHER__", enc.names)
        self.assertTrue(any("__OTHER__" in w for w in warns))
        np.testing.assert_array_equal(enc.X.sum(axis=1), np.ones(600))


class TestGower(unittest.TestCase):
    def setUp(self):
        self.num = pd.DataFrame({"a": [1.0, 2.0, 4.0, 10.0, 3.0], "b": [0.0, 5.0, 5.0, 10.0, 2.0]})
        self.cat = pd.DataFrame({"c": ["x", "x", "y", "z", "y"], "d": ["p", "q", "p", "p", "q"]})

    def manual(self, i, j, w=None):
        w = w or [1, 1, 1, 1]
        s = 0
        for k, col in enumerate(self.num):
            s += w[k] * abs(self.num[col][i] - self.num[col][j]) / (self.num[col].max() - self.num[col].min())
        for k, col in enumerate(self.cat):
            s += w[2 + k] * float(self.cat[col][i] != self.cat[col][j])
        return s / sum(w)

    def test_matches_hand_computation(self):
        D = gower_distance(self.num, self.cat)
        for i in range(5):
            for j in range(5):
                self.assertAlmostEqual(D[i, j], self.manual(i, j), places=6)
        self.assertEqual(D.dtype, np.float32)

    def test_properties(self):
        D = gower_distance(self.num, self.cat)
        np.testing.assert_allclose(D, D.T)
        np.testing.assert_allclose(np.diag(D), 0)
        self.assertTrue(0 <= D.min() and D.max() <= 1)

    def test_weights_and_block_size_do_not_change_result(self):
        w = [2.0, 1.0, 0.5, 3.0]
        D = gower_distance(self.num, self.cat, weights=w)
        for i, j in [(0, 3), (1, 4), (2, 3)]:
            self.assertAlmostEqual(D[i, j], self.manual(i, j, w), places=6)
        np.testing.assert_allclose(D, gower_distance(self.num, self.cat, weights=w, block_mb=1e-6))

    def test_only_numeric_or_only_categorical(self):
        self.assertEqual(gower_distance(self.num, None).shape, (5, 5))
        self.assertEqual(gower_distance(None, self.cat).shape, (5, 5))

    def test_robust_norms_are_clipped(self):
        num = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 1000.0]})
        D = gower_distance(num, None, numeric_norm="iqr")
        self.assertLessEqual(D.max(), 1.0)
        self.assertGreater(D[0, 1], 0)                                  # فاصله‌ی نقاط عادی از دامنه‌ی ناهنجاری له نشد

    def test_errors_and_memory(self):
        with self.assertRaises(PreparationError) as cm:
            gower_distance(pd.DataFrame({"a": [1.0, np.nan]}), None)
        self.assertEqual(cm.exception.code, "NAN_IN_GOWER")
        with self.assertRaises(PreparationError):
            gower_distance(None, None)
        with self.assertRaises(PreparationError) as cm:
            gower_distance(self.num, self.cat, weights=[1, 2])
        self.assertEqual(cm.exception.code, "BAD_WEIGHTS")
        self.assertAlmostEqual(estimate_distance_memory_mb(5000), 100.0)


if __name__ == "__main__":
    unittest.main()
