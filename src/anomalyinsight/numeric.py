"""
پیش‌پردازش داده‌های عددی (و Boolean به‌صورت 0/1).

ترتیب: تبدیل نوع ← مقدار گمشده ← حذف ستون ثابت ← مقیاس‌بندی.
تصمیم‌های طراحی برای کشف ناهنجاری:
  * فقط ستونِ «دقیقاً ثابت» حذف می‌شود؛ ستونِ «تقریباً ثابت» (≥۹۹٪ یک مقدار) فقط هشدار می‌گیرد چون مقدارهای
    نادرش خودشان ناهنجاری‌اند.
  * مقیاس‌بندی پیش‌فرض Robust است (میانه و IQR)؛ میانگین/انحراف معیار خودشان تحت تأثیر ناهنجاری‌اند.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from . import config as C
from .textnorm import normalize_text, to_numeric_series

_TRUE = {"true", "yes", "y", "t", "1", "بله", "درست", "صحیح"}
_FALSE = {"false", "no", "n", "f", "0", "خیر", "نادرست", "غلط"}
_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
MAX_ABS_VALUE = 1e100      # بزرگ‌تر از این (مثل نگهبان‌های 1e308) در محاسبه‌ی واریانس به inf سرریز می‌شود


def normalize_algorithm_name(name: Optional[str]) -> Optional[str]:
    return None if name is None else name.strip().lower().replace("-", "_").replace(" ", "_")


def choose_scaler(cfg) -> str:
    """مقیاس‌بندی نهایی: انتخاب صریح کاربر، یا (auto) بر اساس الگوریتم، یا Robust."""
    if cfg.scaler != "auto":
        return cfg.scaler
    key = normalize_algorithm_name(cfg.algorithm)
    return C.SCALER_BY_ALGORITHM.get(key, C.DEFAULT_SCALER) if key else C.DEFAULT_SCALER


@dataclass
class NumericBlock:
    raw: pd.DataFrame                      # تمیز و بدون مقیاس‌بندی (index اصلی حفظ شده)
    X: np.ndarray                          # مقیاس‌بندی‌شده (+ ستون‌های نشانگر گمشدگی)
    names: List[str]                       # نام ستون‌های X
    raw_names: List[str]
    scaler_name: str
    scaler: object = None
    imputed_mask: Optional[np.ndarray] = None
    dropped_constant: List[str] = field(default_factory=list)
    fill_values: Dict[str, float] = field(default_factory=dict)


def coerce_boolean_columns(df: pd.DataFrame, cols: List[str], warnings: List[str]) -> pd.DataFrame:
    out = {}
    for c in cols:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            v = s.astype("float64")
        else:
            def f(x):
                if pd.isna(x):
                    return np.nan
                t = normalize_text(x)
                return 1.0 if t in _TRUE else (0.0 if t in _FALSE else np.nan)
            v = s.map(f).astype("float64")
            bad = int(v.isna().sum() - s.isna().sum())
            if bad:
                warnings.append(f"ستون Boolean «{c}»: {bad} مقدار شناخته نشد و گمشده حساب شد.")
        out[c] = v
    return pd.DataFrame(out, index=df.index)


def coerce_numeric_columns(df: pd.DataFrame, cols: List[str], cfg, warnings: List[str]) -> pd.DataFrame:
    """به float تبدیل می‌کند؛ inf و مقدارهای نگهبان (cfg.invalid_values) را گمشده می‌کند."""
    out = {}
    for c in cols:
        v, n_failed = to_numeric_series(df[c])
        if n_failed:
            warnings.append(f"ستون «{c}»: {n_failed} مقدار قابل‌تبدیل به عدد نبود و گمشده حساب شد.")
        n_inf = int(np.isinf(v).sum())
        if n_inf:
            warnings.append(f"ستون «{c}»: {n_inf} مقدار بی‌نهایت (inf) گمشده حساب شد.")
            v = v.replace([np.inf, -np.inf], np.nan)
        huge = v.abs() > MAX_ABS_VALUE
        if huge.any():
            warnings.append(f"ستون «{c}»: {int(huge.sum())} مقدار با قدر مطلق بیش از {MAX_ABS_VALUE:.0e} گمشده حساب شد "
                            "(احتمالاً مقدار نگهبان یا خطای ثبت).")
            v = v.mask(huge)
        if cfg.invalid_values:
            bad = v.isin(list(cfg.invalid_values))
            if bad.any():
                warnings.append(f"ستون «{c}»: {int(bad.sum())} مقدار نگهبان {tuple(cfg.invalid_values)} گمشده حساب شد.")
                v = v.mask(bad)
        out[c] = v
    return pd.DataFrame(out, index=df.index)


def impute_numeric(df: pd.DataFrame, boolean_cols: List[str], cfg):
    """(جدول پرشده، ماسک ردیف‌های پرشده، مقدارهای جایگزین)."""
    filled = df.copy()
    row_mask = df.isna().any(axis=1).to_numpy()
    fills: Dict[str, float] = {}
    for c in df.columns:
        if not df[c].isna().any():
            continue
        s = df[c]
        if c in boolean_cols:
            m = s.mode(dropna=True)
            val = float(m.iloc[0]) if len(m) else 0.0
        elif cfg.missing_numeric == "mean":
            val = float(s.mean())
        elif cfg.missing_numeric == "zero":
            val = 0.0
        elif cfg.missing_numeric == "constant":
            val = float(cfg.missing_numeric_constant)
        else:                                   # median (و drop_rows که ردیف‌هایش قبلاً حذف شده)
            val = float(s.median())
        if not np.isfinite(val):
            val = 0.0
        fills[c] = val
        filled[c] = s.fillna(val)
    return filled, row_mask, fills


def make_scaler(name: str):
    return None if name == "none" else _SCALERS[name]()


def prepare_numeric_block(df: pd.DataFrame, boolean_cols: List[str], cfg, steps: List[str],
                          warnings: List[str]) -> NumericBlock:
    """df: ستون‌های float (قبلاً با coerce_* ساخته شده‌اند)."""
    n_missing = int(df.isna().sum().sum())
    indicators = {f"{c}__was_missing": df[c].isna().astype(float).to_numpy()
                  for c in df.columns if df[c].isna().any()} if cfg.add_missing_indicator else {}
    filled, row_mask, fills = impute_numeric(df, boolean_cols, cfg)
    if n_missing:
        how = {"median": "میانه", "mean": "میانگین", "zero": "صفر", "constant": f"مقدار ثابت {cfg.missing_numeric_constant}",
               "drop_rows": "میانه"}[cfg.missing_numeric]
        steps.append(f"پر کردن {n_missing} مقدار گمشده‌ی عددی با {how} ستون (Boolean: با پرتکرارترین مقدار)")
    if indicators:
        steps.append(f"افزودن {len(indicators)} ستون نشانگر گمشدگی به X")

    const = [c for c in filled.columns if filled[c].nunique(dropna=True) <= 1]
    if const:
        warnings.append(f"ستون‌های ثابت حذف شدند: {'، '.join(const)}")
        steps.append(f"حذف ستون‌های ثابت: {', '.join(const)}")
        filled = filled.drop(columns=const)
        indicators = {k: v for k, v in indicators.items() if k.rsplit("__was_missing", 1)[0] not in const}
    for c in filled.columns:
        top = filled[c].round(10).value_counts(normalize=True).iloc[0]
        if top >= 0.99:
            warnings.append(f"ستون «{c}» تقریباً ثابت است (≥۹۹٪ یک مقدار)؛ حفظ شد چون مقدارهای نادرش ممکن است ناهنجاری باشند.")
    if filled.shape[1] == 0:
        return NumericBlock(raw=filled, X=np.zeros((len(filled), 0)), names=[], raw_names=[], scaler_name="none",
                            imputed_mask=row_mask, dropped_constant=const, fill_values=fills)

    sname = choose_scaler(cfg)
    scaler = make_scaler(sname)
    X = filled.to_numpy(dtype="float64")
    # ستون Boolean را مقیاس‌بندی نمی‌کنیم (0/1 بماند)
    if scaler is not None:
        scale_idx = [i for i, c in enumerate(filled.columns) if c not in boolean_cols]
        if scale_idx:
            X = X.copy()
            X[:, scale_idx] = scaler.fit_transform(X[:, scale_idx])
        steps.append(f"مقیاس‌بندی با {sname.capitalize()}Scaler" +
                     (f" (انتخاب‌شده برای الگوریتم {cfg.algorithm})" if cfg.scaler == "auto" and cfg.algorithm else ""))
    else:
        steps.append("بدون مقیاس‌بندی (الگوریتم به مقیاس حساس نیست یا کاربر خواسته است)")
    names = list(filled.columns)
    if indicators:
        X = np.column_stack([X] + list(indicators.values()))
        names += list(indicators)
    return NumericBlock(raw=filled.reset_index(drop=True), X=X, names=names, raw_names=list(filled.columns),
                        scaler_name=sname, scaler=scaler, imputed_mask=row_mask, dropped_constant=const,
                        fill_values=fills)
