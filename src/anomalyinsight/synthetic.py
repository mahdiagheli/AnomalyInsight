"""
دیتاست‌های آزمایشی مشترک تیم + فایل‌های «خراب» برای تست Loader.

همه‌ی دیتاست‌های تمیز ستون `is_anomaly` (۰/۱) دارند تا نفر دوم بتواند Precision/Recall/F1/AUC را بسنجد؛
دیتاست‌های سری زمانی ستون `anomaly_type` هم دارند (point / contextual / collective).
دیتاست‌ها مصنوعی‌اند: فقط برای تست و توسعه، نه ادعای علمی درباره‌ی داده‌ی واقعی.

    from anomalyinsight.synthetic import write_sample_datasets
    manifest = write_sample_datasets("data/sample")
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ====================================================================== عددی
def make_numeric(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """۵ ویژگی عددی همبسته؛ ۳٪ ناهنجاریِ سراسری؛ ۲٪ مقدار گمشده."""
    rng = np.random.default_rng(seed)
    corr = np.full((5, 5), 0.5) + np.eye(5) * 0.5          # همبستگی 0.5 بین ویژگی‌ها
    scales = np.array([2.0, 5.0, 1.0, 10.0, 0.7])
    means = np.array([10.0, 50.0, 0.0, 100.0, 5.0])
    X = (rng.normal(size=(n, 5)) @ np.linalg.cholesky(corr).T) * scales + means
    X = np.round(X, 3)
    y = np.zeros(n, dtype=int)
    anom = rng.choice(n, size=int(n * 0.03), replace=False)
    for i in anom:
        cols = rng.choice(5, size=rng.integers(1, 4), replace=False)
        X[i, cols] += rng.choice([-1, 1], size=len(cols)) * rng.uniform(6, 10, size=len(cols)) * X.std(axis=0)[cols]
        y[i] = 1
    df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(5)])
    mask = rng.random(df.shape) < 0.02
    df = df.mask(mask)
    df.insert(0, "id", np.arange(1, n + 1))
    df["is_anomaly"] = y
    return df


# ==================================================================== دسته‌ای
def make_categorical(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """
    ۴ ویژگی دسته‌ای. ناهنجاری‌ها (۳٪) دو نوع‌اند:
      * مقدار نادر: شهر «Zanjan» که فقط در ناهنجاری‌ها هست؛
      * ترکیب نادر: Monitor + cash (هر کدام جدا شایع‌اند، ولی ترکیبشان در داده‌ی عادی نیست).
    """
    rng = np.random.default_rng(seed)
    city = rng.choice(["Tehran", "Shiraz", "Tabriz", "Isfahan", "Mashhad"], n, p=[.35, .2, .15, .15, .15])
    product = rng.choice(["Laptop", "Phone", "Tablet", "Monitor"], n, p=[.25, .4, .2, .15])
    payment = np.where(product == "Monitor",
                       rng.choice(["card", "transfer"], n, p=[.7, .3]),
                       rng.choice(["card", "cash", "transfer"], n, p=[.5, .3, .2]))
    channel = rng.choice(["web", "store", "app"], n, p=[.4, .35, .25])
    y = np.zeros(n, dtype=int)
    idx = rng.choice(n, size=int(n * 0.03), replace=False)
    half = len(idx) // 2
    city = city.astype(object)
    city[idx[:half]] = "Zanjan"
    product[idx[half:]] = "Monitor"
    payment[idx[half:]] = "cash"
    y[idx] = 1
    return pd.DataFrame({"tx_id": [f"T{i:05d}" for i in range(1, n + 1)], "city": city, "product": product,
                         "payment": payment, "channel": channel, "is_anomaly": y})


# ===================================================================== ترکیبی
def make_mixed(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """عددی + دسته‌ای + یک هدف دسته‌بندی (churn) + برچسب ناهنجاری. ۳٪ ناهنجاری."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "standard", "premium"], n, p=[.5, .35, .15])
    base_income = {"basic": 30, "standard": 55, "premium": 90}
    income = np.array([base_income[p] for p in plan]) * rng.lognormal(0, 0.15, n)
    age = np.clip(rng.normal(40, 10, n), 18, 80).round()
    calls = rng.poisson(30, n)
    df = pd.DataFrame({
        "customer_id": np.arange(1000, 1000 + n), "age": age, "income": income.round(2),
        "city": rng.choice(["Tehran", "Shiraz", "Tabriz", "Isfahan"], n, p=[.4, .25, .2, .15]),
        "plan": plan, "gender": rng.choice(["F", "M"], n), "calls_per_month": calls,
    })
    df["churn"] = (rng.random(n) < 0.2).astype(int)
    y = np.zeros(n, dtype=int)
    idx = rng.choice(n, size=int(n * 0.03), replace=False)
    for k, i in enumerate(idx):
        if k % 2 == 0:       # عددی: درآمد بسیار زیاد برای پلن ارزان
            df.loc[i, "income"] = 400.0
            df.loc[i, "plan"] = "basic"
        else:                # ترکیب غیرعادی: سن 18 با پلن premium و تماس بسیار زیاد
            df.loc[i, "age"] = 18
            df.loc[i, "plan"] = "premium"
            df.loc[i, "calls_per_month"] = 300
        y[i] = 1
    df["is_anomaly"] = y
    return df


# ============================================================ سری زمانی تک‌متغیره
def make_ts_univariate(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """ساعتی؛ فصل روزانه + روند؛ سه نوع ناهنجاری point / contextual / collective."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="h")
    h = np.arange(n)
    value = 50 + 10 * np.sin(2 * np.pi * (h % 24) / 24) + 0.005 * h + rng.normal(0, 1, n)
    y = np.zeros(n, dtype=int)
    typ = np.array([""] * n, dtype=object)
    used = np.zeros(n, dtype=bool)

    for start in (400, 1100, 1700):                                   # collective: جابه‌جایی سطح
        value[start:start + 20] += 7
        y[start:start + 20] = 1
        typ[start:start + 20] = "collective"
        used[max(start - 2, 0):start + 22] = True

    trough = [i for i in range(50, n - 50) if i % 24 == 18 and not used[i]]    # contextual: اوج در ساعت کم‌ترین مقدار
    for i in rng.choice(trough, size=6, replace=False):
        value[i] = 60 + rng.normal(0, .5)
        y[i], typ[i] = 1, "contextual"
        used[i] = True

    free = np.flatnonzero(~used)
    free = free[(free > 50) & (free < n - 50)]
    for i in rng.choice(free, size=8, replace=False):                 # point: جهش ناگهانی
        value[i] += rng.choice([-1, 1]) * rng.uniform(8, 12)
        y[i], typ[i] = 1, "point"
    return pd.DataFrame({"timestamp": t.strftime("%Y-%m-%d %H:%M:%S"), "value": value.round(3),
                         "is_anomaly": y, "anomaly_type": typ})


# ========================================== سری زمانی چندمتغیره و چندموجودیتی
def make_ts_multivariate(n_per_device: int = 800, seed: int = 0) -> pd.DataFrame:
    """
    ۳ دستگاه × ۳ کانال (temp, vibration, power)، هر ۱۰ دقیقه. عمداً «کثیف»:
    ردیف‌ها بُر خورده‌اند، ۳٪ زمان‌ها حذف شده‌اند (شکاف)، ۱٪ مقدارها NaN و چند Timestamp تکراری دارد.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for d, (name, offset) in enumerate([("D1", 0.0), ("D2", 3.0), ("D3", -2.0)]):
        k = np.arange(n_per_device)
        t = pd.date_range(f"2024-03-0{d + 1}", periods=n_per_device, freq="10min")
        temp = 20 + offset + 5 * np.sin(2 * np.pi * (k % 144) / 144) + rng.normal(0, .5, n_per_device)
        vib = 0.5 + np.abs(rng.normal(0, .1, n_per_device))
        power = 100 + 3 * (temp - 20 - offset) + rng.normal(0, 2, n_per_device)
        y = np.zeros(n_per_device, dtype=int)
        typ = np.array([""] * n_per_device, dtype=object)
        s = 300 + 100 * d                                              # collective چندکاناله
        vib[s:s + 15] *= 4
        power[s:s + 15] += 25
        y[s:s + 15], typ[s:s + 15] = 1, "collective"
        pts = rng.choice(np.arange(20, 280), 5, replace=False)         # point
        temp[pts] += 12
        y[pts], typ[pts] = 1, "point"
        night = [i for i in range(500, 700) if (i % 144) in range(100, 110)][:3]   # contextual
        temp[night] = 20 + offset + 5 + rng.normal(0, .3, len(night))
        y[night], typ[night] = 1, "contextual"
        frames.append(pd.DataFrame({"device": name, "timestamp": t, "temp": temp.round(3),
                                    "vibration": vib.round(4), "power": power.round(3),
                                    "is_anomaly": y, "anomaly_type": typ}))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(index=rng.choice(len(df), size=int(len(df) * 0.03), replace=False))     # شکاف
    dup = df.sample(6, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)                                         # Timestamp تکراری
    nan_mask = rng.random((len(df), 3)) < 0.0033
    df[["temp", "vibration", "power"]] = df[["temp", "vibration", "power"]].mask(nan_mask)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)                     # بُر زدن
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


# ============================================================ فایل‌های «خراب»
def write_messy_files(out_dir, seed: int = 0) -> dict:
    """فایل‌هایی برای تست Loader. خروجی: {نام فایل: رفتار مورد انتظار}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    expect = {}

    # ۱) فارسی با cp1256 ، جداکننده‌ی «;» ، اعشار با کاما ، «-» به‌جای گمشده (حرف «ی» فارسی در cp1256 وجود ندارد)
    rows = ["شهر;سن;درآمد;وضعیت"]
    for i in range(60):
        city = rng.choice(["تهران", "شیراز", "تبریز"])
        age = "-" if i % 15 == 0 else str(int(rng.integers(20, 60)))
        income = f"{rng.uniform(20, 90):.1f}".replace(".", ",")
        status = rng.choice(["فعال", "غیرفعال"])
        rows.append(f"{city};{age};{income};{status}")
    text = ("\r\n".join(rows) + "\r\n").replace("ی", "ي")      # cp1256 فقط «ي» عربی دارد (کل متن، از جمله هدر)
    (out / "messy_persian_cp1256_semicolon.csv").write_bytes(text.encode("cp1256"))
    expect["messy_persian_cp1256_semicolon.csv"] = {"ok": True, "encoding": "cp1256", "delimiter": ";",
                                                    "n_rows": 60, "n_cols": 4}

    # ۲) utf-8 با BOM ، ارقام فارسی ، هزارگان
    rows = ["نام,سن,حقوق"]
    for i in range(40):
        age = "".join("۰۱۲۳۴۵۶۷۸۹"[int(c)] for c in str(20 + i))
        sal = f'"{1000 + 37 * i:,}"'
        rows.append(f"کاربر{i},{age},{sal}")
    (out / "messy_persian_digits_utf8bom.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    expect["messy_persian_digits_utf8bom.csv"] = {"ok": True, "encoding": "utf-8-sig", "delimiter": ",",
                                                  "n_rows": 40, "n_cols": 3}

    # ۳) UTF-16 با جداکننده‌ی تب (خروجی «Unicode Text» اکسل)
    pd.DataFrame({"a": range(30), "b": rng.normal(size=30).round(3), "c": ["x", "y", "z"] * 10}).to_csv(
        out / "messy_utf16_tab.txt", sep="\t", index=False, encoding="utf-16")
    expect["messy_utf16_tab.txt"] = {"ok": True, "delimiter": "\t", "n_rows": 30, "n_cols": 3}

    # ۴) ردیف‌هایی با تعداد فیلد نادرست
    lines = ["a,b,c,d"] + [f"{i},{i * 2},{i * 3},{i * 4}" for i in range(20)]
    lines[5] = "5,10,15,20,25,30"
    lines[12] = "12,24,36,48,60"
    (out / "messy_bad_lines.csv").write_text("\n".join(lines) + "\n")
    expect["messy_bad_lines.csv"] = {"ok": True, "n_rows": 18, "n_cols": 4, "skipped_bad_lines": 2}

    # ۵) بدون هدر
    pd.DataFrame(rng.normal(size=(25, 3)).round(3)).to_csv(out / "messy_no_header.csv", header=False, index=False)
    expect["messy_no_header.csv"] = {"ok": True, "header": False, "n_rows": 25, "n_cols": 3,
                                     "columns": ["col_0", "col_1", "col_2"]}

    # ۶) هدر تکراری و بی‌نام
    (out / "messy_duplicate_headers.csv").write_text("a,a,,b\n1,2,3,4\n5,6,7,8\n9,10,11,12\n")
    expect["messy_duplicate_headers.csv"] = {"ok": True, "columns": ["a", "a.1", "col_2", "b"], "n_rows": 3}

    # ۷) خط راهنمای sep=
    (out / "messy_sep_hint.csv").write_text("sep=;\nx;y\n1;2\n3;4\n5;6\n")
    expect["messy_sep_hint.csv"] = {"ok": True, "delimiter": ";", "n_rows": 3, "n_cols": 2}

    # ۸) فایل خالی / فقط هدر / فقط فاصله
    (out / "messy_empty.csv").write_bytes(b"")
    (out / "messy_header_only.csv").write_text("a,b,c\n")
    (out / "messy_whitespace.csv").write_text("   \n\n  \n")
    expect["messy_empty.csv"] = {"ok": False, "code": "EMPTY_FILE"}
    expect["messy_header_only.csv"] = {"ok": False, "code": "NO_DATA_ROWS"}
    expect["messy_whitespace.csv"] = {"ok": False, "code": "EMPTY_FILE"}

    # ۹) Excel با ردیف‌های خالی بالای جدول
    pd.DataFrame({"u": range(15), "v": rng.normal(size=15).round(2)}).to_excel(
        out / "messy_excel_leading_blank_rows.xlsx", index=False, startrow=3)
    expect["messy_excel_leading_blank_rows.xlsx"] = {"ok": True, "n_rows": 15, "n_cols": 2, "columns": ["u", "v"]}

    # ۱۰) Excel خراب و فرمت پشتیبانی‌نشده
    (out / "messy_corrupt.xlsx").write_bytes(b"PK\x03\x04" + bytes(rng.integers(0, 255, 400, dtype=np.uint8)))
    (out / "messy_unsupported.pdf").write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n")
    expect["messy_corrupt.xlsx"] = {"ok": False, "code": "CORRUPT_EXCEL"}
    expect["messy_unsupported.pdf"] = {"ok": False, "code": "UNSUPPORTED_FORMAT"}
    return expect


# ================================================================== نوشتن همه
def write_sample_datasets(out_dir, seed: int = 0) -> dict:
    """همه‌ی دیتاست‌های تمیز و فایل‌های خراب را می‌نویسد و `manifest.json` را برمی‌گرداند."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    make_numeric(seed=seed).to_csv(out / "numeric_sensors.csv", index=False)
    make_categorical(seed=seed).to_csv(out / "categorical_transactions.csv", index=False)
    make_mixed(seed=seed).to_excel(out / "mixed_customers.xlsx", index=False)
    make_ts_univariate(seed=seed).to_csv(out / "ts_univariate.csv", index=False)
    make_ts_multivariate(seed=seed).to_csv(out / "ts_multivariate_devices.csv", index=False)

    label = {"target": "is_anomaly", "target_kind": "anomaly_label", "anomaly_value": 1}
    manifest = {
        "numeric_sensors.csv": {"expected_kind": "numeric", "roles": {
            "features": [f"f{i}" for i in range(1, 6)], "id_col": "id", **label}},
        "categorical_transactions.csv": {"expected_kind": "categorical", "roles": {
            "features": ["city", "product", "payment", "channel"], "id_col": "tx_id", **label}},
        "mixed_customers.xlsx": {"expected_kind": "mixed", "roles": {
            "features": ["age", "income", "city", "plan", "gender", "calls_per_month"],
            "id_col": "customer_id", "excluded": ["churn"], **label}},
        "ts_univariate.csv": {"expected_kind": "timeseries", "roles": {
            "features": ["value"], "timestamp": "timestamp", "excluded": ["anomaly_type"], **label}},
        "ts_multivariate_devices.csv": {"expected_kind": "timeseries", "roles": {
            "features": ["temp", "vibration", "power"], "timestamp": "timestamp", "entity_id": "device",
            "excluded": ["anomaly_type"], **label}},
    }
    manifest["_messy"] = write_messy_files(out, seed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
