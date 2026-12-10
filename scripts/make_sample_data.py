"""ساخت دیتاست‌های آزمایشی مشترک (با ناهنجاری معلوم) و فایل‌های «خراب» برای تست Loader.

    python scripts/make_sample_data.py            # -> data/sample
"""
import argparse

import _common
from anomalyinsight.synthetic import write_sample_datasets

p = argparse.ArgumentParser()
p.add_argument("--out", default=str(_common.ROOT / "data" / "sample"))
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
m = write_sample_datasets(a.out, a.seed)
print("نوشته شد ->", a.out)
for k, v in m.items():
    if not k.startswith("_"):
        print(f"  {k:34s} kind={v['expected_kind']}")
print(f"  + {len(m['_messy'])} فایل خراب (messy_*) برای تست Loader؛ شرح در manifest.json")
