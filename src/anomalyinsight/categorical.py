"""
پیش‌پردازش داده‌های دسته‌ای + گزارش مقدارها و ترکیب‌های نادر.

دو نمایش از داده‌ی دسته‌ای ساخته می‌شود:
  * X_raw : مقدارهای نرمال‌شده (برای الگوریتم‌های مبتنی بر فراوانی؛ هیچ مقدار نادری گروه‌بندی نمی‌شود)
  * X     : کدگذاری عددی (One-Hot یا Frequency) برای الگوریتم‌های sklearn/PyOD
گروه‌بندی مقدارهای نادر فقط در کدگذاری One-Hot و فقط برای محدود کردن ابعاد انجام می‌شود.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd

from .textnorm import normalize_series

MISSING_LABEL = "__MISSING__"
OTHER_LABEL = "__OTHER__"


@dataclass
class EncodedBlock:
    X: np.ndarray
    names: List[str]
    info: Dict[str, dict] = field(default_factory=dict)      # برای هر ستون: روش کدگذاری، تعداد دسته، ...


def coerce_categorical_columns(df: pd.DataFrame, cols: List[str], cfg) -> pd.DataFrame:
    out = {}
    for c in cols:
        s = df[c]
        if cfg.normalize_text:
            out[c] = normalize_series(s, lowercase=cfg.lowercase)
        else:
            out[c] = s.astype(object).where(s.notna(), np.nan)
    return pd.DataFrame(out, index=df.index)


def fill_missing_categorical(df: pd.DataFrame, cfg):
    """(جدول پرشده، ماسک ردیف‌ها، تعداد پرشده)."""
    mask = df.isna().any(axis=1).to_numpy()
    n = int(df.isna().sum().sum())
    filled = df.copy()
    for c in df.columns:
        if not df[c].isna().any():
            continue
        if cfg.missing_categorical == "mode":
            m = df[c].mode(dropna=True)
            filled[c] = df[c].fillna(m.iloc[0] if len(m) else MISSING_LABEL)
        else:
            filled[c] = df[c].fillna(MISSING_LABEL)
    return filled, mask, n


# ============================================================== گزارش نادرها
def find_rare_values(df: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    """مقدارهایی که فراوانی نسبی‌شان کمتر از threshold است. ستون‌ها: column, value, count, fraction."""
    rows = []
    for c in df.columns:
        vc = df[c].dropna().value_counts()
        n = int(vc.sum())
        if n == 0:
            continue
        for v, k in vc.items():
            if k / n < threshold:
                rows.append({"column": c, "value": v, "count": int(k), "fraction": float(k / n)})
    return pd.DataFrame(rows, columns=["column", "value", "count", "fraction"]).sort_values(
        ["fraction", "column"]).reset_index(drop=True)


def find_rare_combinations(df: pd.DataFrame, max_fraction: float = 0.02, max_ratio: float = 0.5,
                           min_single_fraction: float = 0.05, max_columns: int = 8,
                           max_cardinality: int = 50, max_results: int = 200) -> pd.DataFrame:
    """
    ترکیب دوتایی از مقدارها که «کم‌تکرار ولی هر کدام به‌تنهایی شایع‌اند».
    شرط: تعداد مشاهده‌ی ترکیب ≤ max_fraction × n ، و کمتر از max_ratio × مقدار مورد انتظار در حالت استقلال،
    و هر مقدار به‌تنهایی حداقل min_single_fraction از ردیف‌ها را دارد.
    ستون‌ها: col_a, value_a, col_b, value_b, count, expected, ratio.
    """
    cols = [c for c in df.columns if 2 <= df[c].nunique() <= max_cardinality][:max_columns]
    n = len(df)
    rows = []
    for a, b in combinations(cols, 2):
        sub = df[[a, b]].dropna()
        m = len(sub)
        if m == 0:
            continue
        pa = sub[a].value_counts(normalize=True)
        pb = sub[b].value_counts(normalize=True)
        for (va, vb), k in sub.groupby([a, b]).size().items():
            if k / n > max_fraction or pa[va] < min_single_fraction or pb[vb] < min_single_fraction:
                continue
            expected = m * pa[va] * pb[vb]
            if k < max_ratio * expected:
                rows.append({"col_a": a, "value_a": va, "col_b": b, "value_b": vb, "count": int(k),
                             "expected": float(expected), "ratio": float(k / expected)})
    out = pd.DataFrame(rows, columns=["col_a", "value_a", "col_b", "value_b", "count", "expected", "ratio"])
    return out.sort_values("ratio").head(max_results).reset_index(drop=True)


# ================================================================ کدگذاری
def encode_categorical(df: pd.DataFrame, cfg, steps: List[str], warnings: List[str]) -> EncodedBlock:
    """df: مقدارهای نرمال‌شده و بدون NaN."""
    n = len(df)
    blocks, names, info = [], [], {}
    for c in df.columns:
        s = df[c].fillna(MISSING_LABEL).astype(str)
        vc = s.value_counts()
        k = len(vc)
        mode = cfg.categorical_encoding
        onehot = mode == "onehot" or (mode == "auto" and k <= cfg.max_onehot_cardinality)
        if onehot:
            order = [v for v, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))]
            if len(order) > cfg.max_onehot_cardinality:
                keep = order[: cfg.max_onehot_cardinality - 1]
                warnings.append(f"ستون «{c}» {k} دسته دارد؛ برای One-Hot فقط {len(keep)} دسته‌ی پرتکرار نگه داشته و بقیه "
                                f"در «{OTHER_LABEL}» گروه شد (X_raw دست‌نخورده است).")
                s2 = s.where(s.isin(keep), OTHER_LABEL)
                order = keep + [OTHER_LABEL]
            else:
                s2 = s
            codes = pd.Categorical(s2, categories=order).codes
            mat = (codes[:, None] == np.arange(len(order))[None, :]).astype("float64")
            blocks.append(mat)
            names += [f"{c}={v}" for v in order]
            info[c] = {"encoding": "onehot", "n_categories": k, "n_columns": len(order)}
        else:
            blocks.append((s.map(vc / n)).to_numpy(dtype="float64")[:, None])
            names.append(f"{c}__freq")
            info[c] = {"encoding": "frequency", "n_categories": k, "n_columns": 1}
    X = np.hstack(blocks) if blocks else np.zeros((n, 0))
    oh = [c for c, i in info.items() if i["encoding"] == "onehot"]
    fr = [c for c, i in info.items() if i["encoding"] == "frequency"]
    if oh:
        steps.append(f"کدگذاری One-Hot برای: {', '.join(oh)}")
    if fr:
        steps.append(f"کدگذاری فراوانی (Frequency) برای ستون‌های پرتنوع: {', '.join(fr)}")
    return EncodedBlock(X=X, names=names, info=info)
