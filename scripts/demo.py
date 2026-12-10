"""
اجرای کل مسیر نفر اول روی دیتاست‌های نمونه (یا هر فایل دلخواه) و چاپ خلاصه.

    python scripts/demo.py                       # همه‌ی نمونه‌ها
    python scripts/demo.py --file my_data.csv    # فایل خودتان (نقش‌ها خودکار پیشنهاد می‌شود)
    python scripts/demo.py --file x.csv --algorithm lof
"""
import argparse
import json
from pathlib import Path

import _common
from anomalyinsight.errors import AnomalyInsightError
from anomalyinsight.pipeline import quick_prepare

p = argparse.ArgumentParser()
p.add_argument("--file")
p.add_argument("--algorithm")
p.add_argument("--sample-dir", default=str(_common.ROOT / "data" / "sample"))
a = p.parse_args()

if a.file:
    files = [Path(a.file)]
else:
    man = json.loads((Path(a.sample_dir) / "manifest.json").read_text(encoding="utf-8"))
    files = [Path(a.sample_dir) / k for k in man if not k.startswith("_")]

for f in files:
    print("=" * 78)
    print(f.name)
    try:
        load, prof, roles, prep = quick_prepare(f, algorithm=a.algorithm)
    except AnomalyInsightError as e:
        print(f"  [{e.code}] {e.user_message}")
        continue
    print(f"  بارگذاری : {load.meta.get('format')} ، encoding={load.meta.get('encoding')} ، "
          f"delimiter={load.meta.get('delimiter')!r} ، {prof.n_rows} ردیف × {prof.n_cols} ستون")
    print(f"  نوع‌ها    : { {k: v for k, v in prof.type_counts.items() if v} }")
    print(f"  نقش‌ها    : ویژگی={roles.features} id={roles.id_col} target={roles.target} "
          f"time={roles.timestamp} entity={roles.entity_id} excluded={roles.excluded}")
    print(f"  خروجی     : kind={prep.kind} X={prep.X.shape} " +
          (f"distance={prep.distance_matrix.shape} " if prep.distance_matrix is not None else "") +
          (f"segments={len(prep.segments)} " if prep.segments else "") +
          (f"ناهنجاری‌های واقعی={int(prep.y_true.sum())}" if prep.y_true is not None else ""))
    print("  مراحل:")
    for s in prep.steps:
        print("    -", s)
    for w in (load.warnings + prep.warnings)[:6]:
        print("    !", w)
