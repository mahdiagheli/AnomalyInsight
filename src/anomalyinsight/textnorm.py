"""
نرمال‌سازی متن و عدد (فارسی/عربی) و تبدیل ستون‌ها به نوع درست.

نکته‌ی مهم برای کشف ناهنجاری دسته‌ای: «شيراز» (ي عربی) و «شیراز» (ی فارسی) دو دسته‌ی جدا حساب می‌شوند
و الگوریتم فراوانی یکی را «کمیاب» و غیرعادی می‌بیند. نرمال‌سازی این خطای کاذب را حذف می‌کند.
"""
from __future__ import annotations

import re
from typing import Tuple

import numpy as np
import pandas as pd

# ------------------------------------------------------------- جدول‌های تبدیل
_DIGITS = {}
for _i, _ch in enumerate("۰۱۲۳۴۵۶۷۸۹"):
    _DIGITS[ord(_ch)] = str(_i)
for _i, _ch in enumerate("٠١٢٣٤٥٦٧٨٩"):
    _DIGITS[ord(_ch)] = str(_i)

_TEXT_TABLE = dict(_DIGITS)
_TEXT_TABLE.update({
    0x064A: "ی", 0x0649: "ی", 0x0643: "ک",           # ي ى ك  ->  ی ی ک
    0x0640: None,                                      # کشیده
    0x200C: " ", 0x00A0: " ",                          # نیم‌فاصله و NBSP -> فاصله
    0x200B: None, 0x200D: None, 0x200E: None, 0x200F: None, 0xFEFF: None,
})
for _c in list(range(0x064B, 0x0653)) + [0x0670]:      # اعراب
    _TEXT_TABLE[_c] = None

_NUM_TABLE = dict(_DIGITS)
_NUM_TABLE.update({0x066B: ".", 0x066C: ",", 0x00A0: None, 0x200C: None, 0x0020: None})

_WS = re.compile(r"\s+")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")

# نشانه‌هایی که در عمل «مقدار گمشده» هستند
MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "missing"})


def is_text_like(s: pd.Series) -> bool:
    """رشته‌ای بودن یک ستون (سازگار با pandas 2 و 3)."""
    return (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype))


def normalize_text(value, lowercase: bool = True) -> str:
    t = str(value).translate(_TEXT_TABLE)
    t = _WS.sub(" ", t).strip()
    return t.lower() if lowercase else t


def normalize_series(s: pd.Series, lowercase: bool = True, tokens_to_nan: bool = True) -> pd.Series:
    """متن را نرمال می‌کند و نشانه‌های گمشدگی ('-'، 'N/A'، ...) را NaN می‌کند. (map روی مقدارهای یکتا: سریع)"""
    obj = s.astype(object)
    mapping = {}
    for u in pd.unique(obj.dropna()):
        t = normalize_text(u, lowercase)
        if tokens_to_nan and t.lower() in MISSING_TOKENS:
            t = np.nan
        mapping[u] = t
    return obj.map(mapping)


def to_numeric_series(s: pd.Series) -> Tuple[pd.Series, int]:
    """
    ستون را به float تبدیل می‌کند. رشته‌ها را هم می‌فهمد: ارقام فارسی، جداکننده‌ی هزارگان («1,234.5»)،
    ممیز اعشاری به‌صورت کاما («3,14») و «٫». خروجی: (سری float، تعداد مقدارهای غیرقابل‌تبدیل).
    مقدارهای گمشده (NaN، '-'، 'N/A') «غیرقابل‌تبدیل» حساب نمی‌شوند.
    """
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return s.astype("float64"), 0
    obj = s.astype(object)
    uniq = pd.unique(obj.dropna())
    strs = {u: str(u).translate(_NUM_TABLE).strip() for u in uniq}
    comma_vals = [v for v in strs.values() if "," in v]
    if comma_vals:
        if all(_THOUSANDS.match(v) for v in comma_vals):
            strs = {u: v.replace(",", "") for u, v in strs.items()}
        elif all(_DECIMAL_COMMA.match(v) for v in comma_vals):
            strs = {u: v.replace(",", ".") for u, v in strs.items()}
    parsed, bad = {}, set()
    for u, v in strs.items():
        if v.lower() in MISSING_TOKENS:
            parsed[u] = np.nan
            continue
        try:
            parsed[u] = float(v)
        except ValueError:
            parsed[u] = np.nan
            bad.add(u)
    out = obj.map(parsed).astype("float64")
    n_failed = int(obj.isin(list(bad)).sum()) if bad else 0
    return out, n_failed


def numeric_parse_rate(s: pd.Series) -> float:
    """کسری از مقدارهای غیرخالی که عدد هستند."""
    nn = s.dropna()
    if nn.empty:
        return 0.0
    vals, failed = to_numeric_series(nn)
    nonmissing = (vals.notna() | nn.astype(object).map(lambda x: normalize_text(x) not in MISSING_TOKENS)).sum()
    ok = vals.notna().sum()
    return float(ok / max(nonmissing, 1))


_DATE_RE = re.compile(
    r"^\s*(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}[-/.]\d{1,2})"
    r"([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?\s*(Z|[+-]\d{2}:?\d{2})?\s*$"
)
_DATE_NAME_RE = re.compile(r"^\s*([A-Za-z]{3,9}\.? \d{1,2},? \d{4}|\d{1,2} [A-Za-z]{3,9}\.? \d{4})", re.I)


def looks_like_date_strings(s: pd.Series, min_fraction: float = 0.8, sample: int = 200) -> bool:
    nn = s.dropna().astype(str)
    if nn.empty:
        return False
    nn = nn.head(sample).map(lambda x: x.translate(_DIGITS))
    hit = nn.map(lambda x: bool(_DATE_RE.match(x) or _DATE_NAME_RE.match(x)))
    return bool(hit.mean() >= min_fraction)


def coerce_datetime(s: pd.Series, dayfirst: bool = False) -> Tuple[pd.Series, int, list]:
    """
    ستون را به datetime (بدون timezone، UTC) تبدیل می‌کند.
    پشتیبانی: رشته‌ی تاریخ، datetime خود pandas، و عددِ Unix epoch (ثانیه/میلی‌ثانیه).
    خروجی: (سری datetime، تعداد مقدارهای غیرقابل‌تبدیل، یادداشت‌ها)
    """
    notes = []
    before_missing = int(s.isna().sum())
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_convert("UTC").dt.tz_localize(None)
            notes.append("timezone به UTC تبدیل و حذف شد")
    elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        vals = s.astype("float64")
        med = float(np.nanmedian(np.abs(vals))) if vals.notna().any() else 0.0
        if 1e9 <= med < 1e11:
            unit = "s"
        elif 1e11 <= med < 1e14:
            unit = "ms"
        elif 1e14 <= med < 1e17:
            unit = "us"
        else:
            return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]"), int(s.notna().sum()), \
                ["ستون عددی است ولی شبیه Unix timestamp نیست"]
        out = pd.to_datetime(vals, unit=unit, errors="coerce")
        notes.append(f"عدد به‌عنوان Unix epoch ({unit}) خوانده شد")
    else:
        strs = s.astype(object).map(lambda x: str(x).translate(_DIGITS).strip() if pd.notna(x) else x)
        out = pd.to_datetime(strs, errors="coerce", dayfirst=dayfirst, format="mixed", utc=True)
        out = out.dt.tz_localize(None)
    n_failed = int(out.isna().sum()) - before_missing
    valid = out.dropna()
    if not valid.empty:
        yr = float(valid.dt.year.median())
        if 1300 <= yr <= 1500:
            notes.append("سال‌ها در بازه‌ی تقویم شمسی‌اند؛ ترتیب زمانی حفظ می‌شود ولی فاصله‌ها تقریبی‌اند "
                         "(تاریخ شمسی به میلادی تبدیل نمی‌شود)")
    return out, max(n_failed, 0), notes
