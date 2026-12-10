"""کمک‌ابزار مشترک تست‌ها: مسیر پکیج و دیتاست‌های نمونه (یک‌بار ساخته می‌شوند)."""
import atexit
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from anomalyinsight.synthetic import write_sample_datasets  # noqa: E402

_DIR = Path(tempfile.mkdtemp(prefix="ai_samples_"))
atexit.register(lambda: shutil.rmtree(_DIR, ignore_errors=True))
MANIFEST = write_sample_datasets(_DIR)
SAMPLE_DIR = _DIR
CLEAN = {k: v for k, v in MANIFEST.items() if not k.startswith("_")}
MESSY = MANIFEST["_messy"]


def sample(name):
    return str(SAMPLE_DIR / name)


def roles_from_manifest(entry):
    from anomalyinsight.contracts import ColumnRoles
    r = entry["roles"]
    return ColumnRoles(features=list(r["features"]), id_col=r.get("id_col"), target=r.get("target"),
                       timestamp=r.get("timestamp"), entity_id=r.get("entity_id"), excluded=list(r.get("excluded", [])),
                       target_kind=r.get("target_kind"), anomaly_value=r.get("anomaly_value", 1))


def make_ts_df(n=60, entities=("A",), freq="10min", start="2024-01-01"):
    """سری زمانی ساده: v = شماره‌ی گام (خطی)، w = 2v. ایندکس = row_id."""
    frames = []
    for e in entities:
        t = pd.date_range(start, periods=n, freq=freq)
        frames.append(pd.DataFrame({"t": t, "dev": e, "v": np.arange(n, dtype=float), "w": np.arange(n) * 2.0}))
    df = pd.concat(frames, ignore_index=True)
    df.index.name = "row_id"
    return df
