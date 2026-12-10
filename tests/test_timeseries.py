import unittest

import numpy as np
import pandas as pd

from helpers import CLEAN, make_ts_df, roles_from_manifest, sample
from anomalyinsight.config import PreprocessConfig
from anomalyinsight.contracts import ColumnRoles
from anomalyinsight.errors import PreparationError, RoleError
from anomalyinsight.loader import load_file
from anomalyinsight.pipeline import prepare
from anomalyinsight.timeseries import analyze_timestamps, make_windows

NONE = dict(scaler="none")


def roles(feats=("v", "w"), entity="dev", **kw):
    return ColumnRoles(features=list(feats), timestamp="t", entity_id=entity, **kw)


def prep(df, feats=("v", "w"), entity="dev", **cfg):
    return prepare(df, roles(feats, entity), PreprocessConfig(**{**NONE, **cfg}))


class TestOrderingAndRowIds(unittest.TestCase):
    def test_shuffled_multi_entity_rows_map_back_to_original(self):
        df = make_ts_df(40, entities=("B", "A", "C")).sample(frac=1, random_state=3)
        p = prep(df)
        self.assertEqual([s.entity_id for s in p.segments], ["A", "B", "C"])
        self.assertEqual([len(s) for s in p.segments], [40, 40, 40])
        for i in range(0, p.n_rows, 7):
            orig = df.loc[p.row_ids[i]]
            self.assertEqual(p.timestamps[i], np.datetime64(orig["t"]))
            self.assertEqual(p.entity_ids[i], orig["dev"])
            self.assertEqual(p.X_raw["v"].iloc[i], orig["v"])
        for seg in p.segments:
            ts = p.timestamps[seg.slice]
            self.assertTrue((np.diff(ts) > np.timedelta64(0)).all())             # صعودی اکید در هر موجودیت

    def test_single_entity_has_no_entity_ids(self):
        p = prep(make_ts_df(30), entity=None)
        self.assertIsNone(p.entity_ids)
        self.assertEqual(len(p.segments), 1)
        self.assertTrue(p.is_multivariate)
        self.assertFalse(prep(make_ts_df(30), feats=("v",), entity=None).is_multivariate)


class TestDuplicateTimestamps(unittest.TestCase):
    def setUp(self):
        df = make_ts_df(30, entities=("A",))
        df["lab"] = 0
        dup = df.loc[[10]].copy()
        dup["v"], dup["lab"] = 1000.0, 1
        dup.index = pd.Index([100], name="row_id")
        self.df = pd.concat([df, dup])

    def run_policy(self, policy):
        r = ColumnRoles(features=["v"], timestamp="t", entity_id="dev", target="lab", target_kind="anomaly_label")
        return prepare(self.df, r, PreprocessConfig(duplicate_timestamps=policy, **NONE))

    def test_policies(self):
        mean = self.run_policy("mean")
        self.assertEqual(mean.n_rows, 30)
        self.assertEqual(mean.X_raw["v"].iloc[10], 505.0)
        self.assertEqual(mean.row_ids[10], 10)                                       # اولین ردیف گروه
        self.assertEqual(mean.y_true[10], 1)                                         # برچسب: بیشینه
        self.assertEqual(mean.meta["dropped_rows"]["duplicate_timestamp"].tolist(), [100])
        first, last = self.run_policy("first"), self.run_policy("last")
        self.assertEqual((first.X_raw["v"].iloc[10], first.row_ids[10]), (10.0, 10))
        self.assertEqual((last.X_raw["v"].iloc[10], last.row_ids[10]), (1000.0, 100))
        self.assertEqual(last.meta["dropped_rows"]["duplicate_timestamp"].tolist(), [10])
        keep = self.run_policy("keep")
        self.assertEqual(keep.n_rows, 31)
        self.assertTrue(any("تکراری" in w for w in keep.warnings))


class TestGapsAndMissing(unittest.TestCase):
    def setUp(self):
        self.full = make_ts_df(60)
        self.gappy = self.full.drop(index=range(20, 25))                             # ۵ نقطه حذف

    def test_gap_analysis(self):
        p = prep(self.gappy)
        info = p.meta["ts_info"]["A"]
        self.assertEqual(info["n_gaps"], 1)
        self.assertEqual(info["median_interval"], "0 days 00:10:00")
        self.assertEqual(info["max_gap"], "0 days 01:00:00")
        self.assertEqual(p.n_rows, 55)                                               # بدون resample: همان ردیف‌ها
        reg = analyze_timestamps(self.full["t"], 1.5)
        self.assertTrue(reg["is_regular"] and reg["n_gaps"] == 0)

    def test_resample_interpolates_exactly_on_a_ramp(self):
        p = prep(self.gappy, resample_rule="10min")
        self.assertEqual(p.n_rows, 60)
        np.testing.assert_allclose(p.X_raw["v"], np.arange(60))
        np.testing.assert_allclose(p.X_raw["w"], np.arange(60) * 2)
        self.assertEqual(np.flatnonzero(p.row_ids == -1).tolist(), list(range(20, 25)))
        self.assertEqual(np.flatnonzero(p.imputed_mask).tolist(), list(range(20, 25)))
        self.assertEqual(p.meta["ts_info"]["A"]["inserted_points"], 5)
        np.testing.assert_array_equal(np.diff(p.timestamps), np.full(59, np.timedelta64(10, "m")))
        self.assertEqual(p.row_ids[19], 19)
        self.assertEqual(p.row_ids[25], 25)

    def test_other_fill_methods(self):
        ff = prep(self.gappy, resample_rule="10min", missing_timeseries="ffill")
        self.assertEqual(ff.X_raw["v"].iloc[20:25].tolist(), [19.0] * 5)
        med = prep(self.gappy, resample_rule="10min", missing_timeseries="median")
        self.assertEqual(med.X_raw["v"].iloc[20], float(self.gappy["v"].median()))
        dr = prep(self.gappy, resample_rule="10min", missing_timeseries="drop_rows")
        self.assertEqual(dr.n_rows, 55)
        self.assertFalse(dr.imputed_mask.any())

    def test_nan_values_are_interpolated_and_flagged(self):
        df = self.full.copy()
        df.loc[10, "v"] = np.nan
        df.loc[30:31, "v"] = np.nan
        p = prep(df)
        np.testing.assert_allclose(p.X_raw["v"], np.arange(60))
        self.assertEqual(np.flatnonzero(p.imputed_mask).tolist(), [10, 30, 31])
        self.assertTrue(np.isfinite(p.X).all())

    def test_downsampling_merges_and_keeps_first_row_id_and_label_max(self):
        df = self.full.copy()
        df["lab"] = 0
        df.loc[4, "lab"] = 1                                                         # داخل سطل دوم (ردیف‌های 3،4،5)
        r = ColumnRoles(features=["v"], timestamp="t", entity_id="dev", target="lab", target_kind="anomaly_label")
        p = prepare(df, r, PreprocessConfig(resample_rule="30min", **NONE))
        self.assertEqual(p.n_rows, 20)
        self.assertEqual(p.row_ids[:4].tolist(), [0, 3, 6, 9])
        self.assertEqual(p.X_raw["v"].iloc[1], 4.0)                                  # میانگین 3،4،5
        self.assertEqual(p.y_true.tolist(), [0, 1] + [0] * 18)
        self.assertEqual(p.meta["ts_info"]["A"]["rows_merged_into_bins"], 40)

    def test_bad_resample_rule(self):
        with self.assertRaises(PreparationError) as cm:
            prep(self.full, resample_rule="banana")
        self.assertEqual(cm.exception.code, "BAD_RESAMPLE_RULE")


class TestEntities(unittest.TestCase):
    def test_short_entity_dropped_and_recorded(self):
        df = pd.concat([make_ts_df(60), make_ts_df(5, entities=("B",))], ignore_index=True)
        df.index.name = "row_id"
        p = prep(df)
        self.assertEqual([s.entity_id for s in p.segments], ["A"])
        self.assertEqual(sorted(p.meta["dropped_rows"]["short_entity"].tolist()), [60, 61, 62, 63, 64])
        self.assertTrue(any("کنار گذاشته" in w for w in p.warnings))

    def test_all_entities_too_short(self):
        with self.assertRaises(PreparationError) as cm:
            prep(make_ts_df(5))
        self.assertEqual(cm.exception.code, "TS_TOO_SHORT")

    def test_constant_channel_dropped_or_error(self):
        df = make_ts_df(40)
        df["k"] = 5.0
        p = prep(df, feats=("v", "k"))
        self.assertEqual(p.raw_feature_names, ["v"])
        self.assertTrue(any("ثابت" in w for w in p.warnings))
        with self.assertRaises(PreparationError) as cm:
            prep(df, feats=("k",))
        self.assertEqual(cm.exception.code, "NO_VARIATION")

    def test_per_entity_scaling(self):
        a, b = make_ts_df(41, entities=("A",)), make_ts_df(41, entities=("B",))
        b["v"] = b["v"] * 1000 + 5000
        df = pd.concat([a, b], ignore_index=True)
        df.index.name = "row_id"
        per = prepare(df, roles(("v",)), PreprocessConfig(scaler="robust"))
        for seg in per.segments:
            self.assertAlmostEqual(float(np.median(per.X[seg.slice, 0])), 0.0)
        glob = prepare(df, roles(("v",)), PreprocessConfig(scaler="robust", ts_scale_per_entity=False))
        self.assertNotAlmostEqual(float(np.median(glob.X[glob.segments[1].slice, 0])), 0.0)
        np.testing.assert_allclose(per.X_raw["v"], glob.X_raw["v"])                  # X_raw بدون مقیاس‌بندی یکی است


class TestTimestampParsing(unittest.TestCase):
    def test_epoch_seconds(self):
        df = make_ts_df(30)
        df["t"] = (df["t"].astype("int64") // 10 ** 9) if str(df["t"].dtype).endswith("[ns]") else \
            (df["t"].astype("datetime64[s]").astype("int64"))
        r = ColumnRoles(features=["v"], timestamp="t", entity_id="dev")
        r.dtypes["t"] = "datetime"
        p = prepare(df, r, PreprocessConfig(**NONE))
        self.assertEqual(str(p.timestamps[0])[:10], "2024-01-01")

    def test_timezone_strings_are_converted_to_utc(self):
        df = make_ts_df(30)
        df["t"] = df["t"].dt.strftime("%Y-%m-%dT%H:%M:%S") + "+03:30"
        p = prep(df)
        self.assertEqual(str(p.timestamps[0]), "2023-12-31T20:30:00.000000000")

    def test_some_invalid_timestamps_are_dropped_and_recorded(self):
        df = make_ts_df(60)
        df["t"] = df["t"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df.loc[[5, 17], "t"] = ["not a date", ""]
        p = prep(df)
        self.assertEqual(p.n_rows, 58)
        self.assertEqual(sorted(p.meta["dropped_rows"]["invalid_timestamp"].tolist()), [5, 17])

    def test_unparsable_timestamp_column_is_a_role_error(self):
        df = make_ts_df(30)
        df["t"] = ["garbage"] * 30
        with self.assertRaises(RoleError) as cm:
            prep(df)
        self.assertEqual(cm.exception.code, "BAD_TIMESTAMP")


class TestWindows(unittest.TestCase):
    def setUp(self):
        df = pd.concat([make_ts_df(50, entities=("A",)), make_ts_df(8, entities=("B",)),
                        make_ts_df(30, entities=("C",))], ignore_index=True)
        df.index.name = "row_id"
        self.p = prepare(df, roles(("v", "w")), PreprocessConfig(ts_min_points=5, **NONE))

    def test_windows_content_and_boundaries(self):
        ws = make_windows(self.p, 10)
        self.assertEqual(ws.skipped_segments, [1])                                  # B کوتاه‌تر از پنجره
        self.assertEqual(len(ws.windows), (50 - 10 + 1) + (30 - 10 + 1))
        self.assertEqual(ws.windows.shape[1:], (10, 2))
        for i in range(len(ws.windows)):
            pos = ws.positions(i)
            np.testing.assert_array_equal(ws.windows[i], self.p.X[pos])
            seg = self.p.segments[ws.segment_index[i]]
            self.assertTrue(seg.start <= pos[0] and pos[-1] < seg.stop)              # از مرز موجودیت رد نمی‌شود
            self.assertTrue((self.p.row_ids[pos] >= 0).all())

    def test_step(self):
        ws = make_windows(self.p, 10, step=5)
        self.assertEqual(len(ws.windows), len(range(0, 41, 5)) + len(range(0, 21, 5)))
        self.assertEqual(ws.start_pos[:3].tolist(), [0, 5, 10])

    def test_errors(self):
        with self.assertRaises(PreparationError) as cm:
            make_windows(self.p, 500)
        self.assertEqual(cm.exception.code, "WINDOW_LARGER_THAN_SERIES")
        with self.assertRaises(PreparationError) as cm:
            make_windows(self.p, 10, max_bytes=1000)
        self.assertEqual(cm.exception.code, "WINDOWS_TOO_LARGE")
        with self.assertRaises(PreparationError) as cm:
            make_windows(self.p, 1)
        self.assertEqual(cm.exception.code, "BAD_WINDOW")


class TestSampleTimeSeries(unittest.TestCase):
    def test_multivariate_devices_dataset(self):
        df = load_file(sample("ts_multivariate_devices.csv")).df
        p = prepare(df, roles_from_manifest(CLEAN["ts_multivariate_devices.csv"]))
        self.assertEqual([s.entity_id for s in p.segments], ["D1", "D2", "D3"])
        for seg in p.segments:
            self.assertTrue((np.diff(p.timestamps[seg.slice]) > np.timedelta64(0)).all())
        expected = int(df.groupby(["device", "timestamp"])["is_anomaly"].max().sum())
        self.assertEqual(int(p.y_true.sum()), expected)
        gaps = sum(i["n_gaps"] for i in p.meta["ts_info"].values())
        self.assertGreater(gaps, 0)                                                   # شکاف‌های عمدی دیده شد
        self.assertTrue(np.isfinite(p.X).all())


if __name__ == "__main__":
    unittest.main()
