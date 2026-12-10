import io
import unittest

import pandas as pd

from helpers import MESSY, SAMPLE_DIR, sample
from anomalyinsight.errors import DataLoadError
from anomalyinsight.loader import detect_delimiter, list_sheets, load_file


class TestMessyFiles(unittest.TestCase):
    def test_every_messy_file_behaves_as_expected(self):
        for name, e in MESSY.items():
            with self.subTest(file=name):
                if not e["ok"]:
                    with self.assertRaises(DataLoadError) as cm:
                        load_file(sample(name))
                    self.assertEqual(cm.exception.code, e["code"])
                    self.assertTrue(cm.exception.user_message)
                    continue
                r = load_file(sample(name))
                if "n_rows" in e:
                    self.assertEqual(len(r.df), e["n_rows"])
                if "n_cols" in e:
                    self.assertEqual(r.df.shape[1], e["n_cols"])
                if "encoding" in e:
                    self.assertEqual(r.meta["encoding"], e["encoding"])
                if "delimiter" in e:
                    self.assertEqual(r.meta["delimiter"], e["delimiter"])
                if "columns" in e:
                    self.assertEqual(list(r.df.columns)[:len(e["columns"])], e["columns"])
                if "header" in e:
                    self.assertEqual(r.meta["header"], e["header"])
                if "skipped_bad_lines" in e:
                    self.assertEqual(r.meta["skipped_bad_lines"], e["skipped_bad_lines"])
                self.assertEqual(r.df.index.name, "row_id")

    def test_persian_text_is_readable(self):
        r = load_file(sample("messy_persian_cp1256_semicolon.csv"))
        self.assertEqual(list(r.df.columns), ["شهر", "سن", "درآمد", "وضعیت"])
        self.assertTrue(set(r.df["شهر"]) <= {"تهران", "شيراز", "تبريز"})     # «ي» عربی؛ نرمال‌سازی در مرحله‌ی بعد
        self.assertTrue(r.df["سن"].isna().sum() >= 1)                         # '-' گمشده شد


class TestSources(unittest.TestCase):
    def test_bytes_path_and_upload_like_objects(self):
        raw = (SAMPLE_DIR / "numeric_sensors.csv").read_bytes()

        class Upload(io.BytesIO):
            name = "my upload.csv"

        a = load_file(sample("numeric_sensors.csv"))
        b = load_file(raw, filename="x.csv")
        c = load_file(Upload(raw))
        self.assertEqual(a.df.shape, b.df.shape)
        self.assertEqual(a.df.shape, c.df.shape)
        self.assertEqual(c.meta["file_name"], "my upload.csv")
        c2 = Upload(raw); c2.read()                                            # اشاره‌گر وسط/انتها: باید دوباره از اول بخواند
        self.assertEqual(load_file(c2).df.shape, a.df.shape)

    def test_errors(self):
        with self.assertRaises(DataLoadError) as cm:
            load_file("/no/such/file.csv")
        self.assertEqual(cm.exception.code, "FILE_NOT_FOUND")
        with self.assertRaises(DataLoadError) as cm:
            load_file(b"a,b\n1,2\n" * 10, filename="d.json")
        self.assertEqual(cm.exception.code, "UNSUPPORTED_FORMAT")
        with self.assertRaises(DataLoadError) as cm:
            load_file(b"a,b\n1,2\n" * 1000, filename="d.csv", max_bytes=100)
        self.assertEqual(cm.exception.code, "TOO_LARGE")
        with self.assertRaises(DataLoadError) as cm:
            load_file(b"\x00\x01\x02\x03" * 500, filename="d.csv")
        self.assertEqual(cm.exception.code, "NOT_TEXT")
        with self.assertRaises(DataLoadError) as cm:
            load_file(12345)
        self.assertEqual(cm.exception.code, "BAD_SOURCE")

    def test_misnamed_excel_extension_is_read_as_csv(self):
        r = load_file(b"a,b\n1,2\n3,4\n5,6\n", filename="data.xlsx")
        self.assertEqual(r.df.shape, (3, 2))
        self.assertTrue(any("CSV" in w for w in r.warnings))


class TestParsing(unittest.TestCase):
    def test_delimiters(self):
        cases = {",": "a,b,c\n1,2,3\n4,5,6\n", ";": "a;b;c\n1;2;3\n4;5;6\n", "\t": "a\tb\tc\n1\t2\t3\n4\t5\t6\n",
                 "|": "a|b|c\n1|2|3\n4|5|6\n"}
        for d, text in cases.items():
            with self.subTest(delimiter=repr(d)):
                self.assertEqual(detect_delimiter(text), d)
                self.assertEqual(load_file(text.encode(), filename="x.csv").df.shape, (2, 3))

    def test_decimal_comma_does_not_fool_delimiter(self):
        text = "x;y;z\n1,5;2,5;3\n4,5;5,5;6\n7,5;8,5;9\n"
        self.assertEqual(detect_delimiter(text), ";")

    def test_quoted_delimiter_inside_field(self):
        text = 'name,note\n"Smith, John",ok\n"Doe, Jane",fine\n"Lee, Bo",good\n'
        r = load_file(text.encode(), filename="q.csv")
        self.assertEqual(r.df.shape, (3, 2))
        self.assertEqual(r.df["name"].iloc[0], "Smith, John")

    def test_western_cp1252_text(self):
        raw = "name;city\nJosé;Málaga\nZoë;Köln\nÅke;Århus\nRené;Nîmes\n".encode("cp1252")
        r = load_file(raw, filename="w.csv")
        self.assertEqual(r.meta["encoding"], "cp1252")
        self.assertIn("Málaga", set(r.df["city"]))

    def test_header_forced(self):
        raw = b"1,2,3\n4,5,6\n7,8,9\n"
        self.assertFalse(load_file(raw, filename="a.csv").meta["header"])
        r = load_file(raw, filename="a.csv", header=True)
        self.assertTrue(r.meta["header"])
        self.assertEqual(list(r.df.columns), ["1", "2", "3"])

    def test_row_ids_survive_blank_rows(self):
        r = load_file(b"a,b\n1,2\n\n3,4\n,\n5,6\n", filename="b.csv")
        self.assertEqual(list(r.df.index), [0, 2, 4])                         # ردیف‌های خالی حذف، شماره‌ها ثابت
        self.assertEqual(r.df["a"].tolist(), [1, 3, 5])

    def test_single_column_warns(self):
        r = load_file(("v\n" + "\n".join(str(i) for i in range(30)) + "\n").encode(), filename="s.csv")
        self.assertEqual(r.df.shape[1], 1)
        self.assertTrue(any("یک ستون" in w for w in r.warnings))

    def test_large_csv(self):
        n = 150_000
        text = "a,b,c\n" + "\n".join(f"{i},{i * 2.5},x{i % 7}" for i in range(n)) + "\n"
        r = load_file(text.encode(), filename="big.csv")
        self.assertEqual(r.df.shape, (n, 3))
        self.assertEqual(r.df.index[-1], n - 1)


class TestExcel(unittest.TestCase):
    def test_multi_sheet_selection(self):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame().to_excel(w, sheet_name="empty", index=False)
            pd.DataFrame({"a": range(12), "b": range(12)}).to_excel(w, sheet_name="data", index=False)
            pd.DataFrame({"z": range(11)}).to_excel(w, sheet_name="other", index=False)
        raw = buf.getvalue()
        self.assertEqual(list_sheets(raw, "m.xlsx"), ["empty", "data", "other"])
        r = load_file(raw, filename="m.xlsx")
        self.assertEqual(r.meta["sheet"], "data")                              # اولین شیت غیرخالی
        self.assertTrue(any("شیت" in w for w in r.warnings))
        self.assertEqual(load_file(raw, filename="m.xlsx", sheet="other").df.shape, (11, 1))
        self.assertEqual(load_file(raw, filename="m.xlsx", sheet=2).df.shape, (11, 1))
        for bad in ("nope", 9):
            with self.assertRaises(DataLoadError) as cm:
                load_file(raw, filename="m.xlsx", sheet=bad)
            self.assertEqual(cm.exception.code, "BAD_SHEET")

    def test_excel_dtypes_survive(self):
        r = load_file(sample("mixed_customers.xlsx"))
        self.assertTrue(pd.api.types.is_numeric_dtype(r.df["income"]))
        self.assertEqual(r.df.shape, (1200, 9))


if __name__ == "__main__":
    unittest.main()
