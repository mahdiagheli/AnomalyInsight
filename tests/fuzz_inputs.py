"""
تست تصادفی (fuzz): دیتافریم‌های عجیب می‌سازد و بررسی می‌کند فقط خطاهای تعریف‌شده‌ی پروژه
(AnomalyInsightError) یا ValueError (تنظیمات نامعتبر) پرتاب شود، نه خطای ناشناخته (کرش رابط کاربری).

    python tests/fuzz_inputs.py [تعداد] [seed]
"""
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warnings
warnings.filterwarnings("ignore")

from anomalyinsight.config import PreprocessConfig
from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.pipeline import prepare
from anomalyinsight.profiler import profile_dataframe
from anomalyinsight.roles import suggest_roles


def rand_column(rng, n, kind):
    if kind == "int":
        return rng.integers(-5, 1000, n)
    if kind == "float":
        return rng.normal(size=n) * rng.choice([1, 1e-9, 1e9])
    if kind == "float_nan":
        v = rng.normal(size=n); v[rng.random(n) < rng.choice([0.1, 0.9, 1.0])] = np.nan; return v
    if kind == "float_inf":
        v = rng.normal(size=n); v[rng.random(n) < 0.1] = np.inf; v[rng.random(n) < 0.1] = -np.inf; return v
    if kind == "const":
        return np.full(n, 7.0)
    if kind == "bool":
        return rng.random(n) < 0.5
    if kind == "cat":
        return rng.choice(["a", "b", "c", "شيراز", "شیراز", " A ", "-", "N/A", ""], n)
    if kind == "cat_many":
        return np.array([f"v{i}" for i in rng.integers(0, max(n, 1), n)])
    if kind == "text":
        return np.array(["لورم ایپسوم " * 10 + str(i) for i in range(n)])
    if kind == "numstr":
        return np.array([rng.choice(["1,234", "۱۲٫۵", "3,14", "abc", "-", "7"]) for _ in range(n)])
    if kind == "date":
        return pd.date_range("2024-01-01", periods=n, freq="h").astype(str).to_numpy()
    if kind == "date_bad":
        return np.array([rng.choice(["2024-01-01", "garbage", "", "2024/13/45"]) for _ in range(n)])
    if kind == "mixed_obj":
        return np.array([rng.choice([1, "x", 2.5, None, True]) for _ in range(n)], dtype=object)
    if kind == "huge":
        return rng.choice([1e300, -1e300, 1.0, 2.0], n)
    if kind == "empty":
        return np.full(n, np.nan)
    if kind == "label":
        return rng.integers(0, 2, n)
    raise ValueError(kind)


KINDS = ["int", "float", "float_nan", "float_inf", "const", "bool", "cat", "cat_many", "text", "numstr", "date",
         "date_bad", "mixed_obj", "huge", "empty", "label"]
NAMES = ["a", "b", "c", "id", "timestamp", "device", "is_anomaly", "label", "x y", "ستون", "ي", "col.1", "0", "Unnamed: 3"]


def one_case(rng):
    n = int(rng.choice([0, 1, 2, 3, 10, 50, 300]))
    k = int(rng.integers(1, 7))
    kinds = rng.choice(KINDS, k)
    names = list(dict.fromkeys(rng.choice(NAMES, k)))
    kinds = kinds[:len(names)]
    df = pd.DataFrame({nm: rand_column(rng, n, kd) for nm, kd in zip(names, kinds)})
    if rng.random() < 0.3:
        df.index = rng.permutation(n)
    df.index.name = "row_id"
    return df, list(kinds)


def main(n_cases=300, seed=0):
    rng = np.random.default_rng(seed)
    outcomes, crashes = Counter(), []
    for i in range(n_cases):
        df, kinds = one_case(rng)
        cfg = PreprocessConfig(
            missing_numeric=str(rng.choice(["median", "mean", "zero", "drop_rows"])),
            missing_categorical=str(rng.choice(["category", "mode", "drop_rows"])),
            duplicates=str(rng.choice(["keep", "drop"])),
            scaler=str(rng.choice(["auto", "robust", "standard", "minmax", "none"])),
            resample_rule=str(rng.choice([None, "1h", "10min"])) if rng.random() < 0.3 else None,
            missing_timeseries=str(rng.choice(["interpolate", "ffill", "median", "drop_rows"])),
            duplicate_timestamps=str(rng.choice(["mean", "first", "last", "keep"])),
            categorical_encoding=str(rng.choice(["auto", "onehot", "frequency"])),
            max_rows=int(rng.choice([10, 100])) if rng.random() < 0.2 else None)
        stage = "profile"
        try:
            profile_dataframe(df)
            stage = "roles"
            roles = suggest_roles(df, assume_timeseries=bool(rng.random() < 0.3) or None)
            stage = "prepare"
            p = prepare(df, roles, cfg)
            p.validate()
            outcomes["ok"] += 1
        except AnomalyInsightError as e:
            outcomes[f"handled:{e.code}"] += 1
        except ValueError as e:
            outcomes["ValueError(config)"] += 1 if "نامعتبر" in str(e) else 0
            if "نامعتبر" not in str(e):
                crashes.append((i, stage, kinds, repr(e), traceback.format_exc()))
        except Exception as e:                                           # noqa: BLE001
            crashes.append((i, stage, kinds, repr(e), traceback.format_exc()))
    return outcomes, crashes


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    outcomes, crashes = main(n, seed)
    print(f"{n} cases, seed={seed}")
    for k, v in outcomes.most_common():
        print(f"  {v:4d}  {k}")
    print(f"UNHANDLED CRASHES: {len(crashes)}")
    seen = set()
    for i, stage, kinds, err, tb in crashes:
        key = (stage, err[:80])
        if key in seen:
            continue
        seen.add(key)
        print(f"\n--- case {i} stage={stage} kinds={kinds}\n{err}\n{tb.splitlines()[-4]}\n{tb.splitlines()[-3]}")
    sys.exit(1 if crashes else 0)
