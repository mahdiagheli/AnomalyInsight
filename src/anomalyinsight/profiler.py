"""
Data Profiler: شناخت ساختار و کیفیت دیتاست.

    from anomalyinsight.profiler import profile_dataframe
    prof = profile_dataframe(df)
    prof.to_frame()          # جدول خلاصه برای نمایش
    prof.columns["age"]      # ColumnProfile با آمار کامل
    prof.warnings            # هشدارهای کیفیت داده

تشخیص نوع ستون «حدس» است؛ کاربر باید بتواند آن را اصلاح کند (ColumnRoles.dtypes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .textnorm import (coerce_datetime, is_text_like, looks_like_date_strings, normalize_series,
                       normalize_text, numeric_parse_rate, to_numeric_series)

_BOOL_TOKENS = frozenset({"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1",
                          "بله", "خیر", "درست", "نادرست", "صحیح", "غلط"})
_ID_NAME = re.compile(r"(^|[_\-\s.])(id|uuid|guid|key|index|idx|no|num|number|code)$|^(id|uuid|guid|index)([_\-\s.]|$)"
                      r"|شناسه|شماره|ردیف", re.I)
_SAMPLE = 20_000


@dataclass
class ColumnProfile:
    name: str
    dtype: str                                   # numeric | categorical | boolean | datetime | text | empty
    pandas_dtype: str
    n_missing: int
    pct_missing: float
    n_unique: int
    unique_ratio: float
    is_constant: bool = False
    is_near_constant: bool = False               # ≥۹۹٪ یک مقدار (برای ناهنجاری ارزشمند است؛ حذف نمی‌شود)
    is_id_candidate: bool = False
    is_high_cardinality: bool = False
    low_cardinality_numeric: bool = False        # عددی صحیح با مقدارهای یکتای کم؛ شاید در واقع دسته‌ای باشد
    stats: Dict[str, Any] = field(default_factory=dict)
    top_values: List[Tuple[Any, int, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    n_duplicate_rows: int
    memory_mb: float
    columns: Dict[str, ColumnProfile]
    type_counts: Dict[str, int]
    total_missing_cells: int
    pct_missing_cells: float
    constant_columns: List[str]
    id_candidates: List[str]
    datetime_columns: List[str]
    high_cardinality_columns: List[str]
    warnings: List[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for c in self.columns.values():
            example = ""
            if c.dtype == C.T_NUMERIC and c.stats:
                example = f"min={c.stats.get('min'):.4g} ، median={c.stats.get('median'):.4g} ، max={c.stats.get('max'):.4g}"
            elif c.top_values:
                example = "، ".join(f"{v} ({n})" for v, n, _ in c.top_values[:3])
            elif c.dtype == C.T_DATETIME and c.stats:
                example = f"{c.stats.get('min')} → {c.stats.get('max')}"
            rows.append({"column": c.name, "type": c.dtype, "missing": c.n_missing,
                         "missing_%": round(100 * c.pct_missing, 2), "unique": c.n_unique,
                         "id_candidate": c.is_id_candidate, "constant": c.is_constant,
                         "high_cardinality": c.is_high_cardinality, "summary": example})
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        return {k: (v if not isinstance(v, dict) else v) for k, v in self.__dict__.items() if k != "columns"} | \
               {"columns": {n: c.__dict__ for n, c in self.columns.items()}}


# ============================================================== نوع ستون
def _sample(s: pd.Series, n: int = _SAMPLE) -> pd.Series:
    nn = s.dropna()
    return nn.sample(n, random_state=0) if len(nn) > n else nn


def infer_column_type(s: pd.Series, name: str = "") -> Tuple[str, List[str]]:
    """نوع منطقی یک ستون و یادداشت‌های مرتبط. (حدس است؛ کاربر می‌تواند اصلاح کند.)"""
    notes: List[str] = []
    if is_text_like(s):
        norm = normalize_series(s, lowercase=True)
        if norm.dropna().empty:
            return C.T_EMPTY, notes
    elif s.dropna().empty:
        return C.T_EMPTY, notes

    if pd.api.types.is_bool_dtype(s):
        return C.T_BOOLEAN, notes
    if pd.api.types.is_datetime64_any_dtype(s):
        return C.T_DATETIME, notes
    if isinstance(s.dtype, pd.CategoricalDtype):
        return C.T_CATEGORICAL, notes

    if pd.api.types.is_numeric_dtype(s):
        vals = pd.unique(s.dropna())
        if len(vals) <= 2 and set(np.asarray(vals, dtype=float).tolist()) <= {0.0, 1.0}:
            return C.T_BOOLEAN, notes
        return C.T_NUMERIC, notes

    # ---- ستون رشته‌ای
    samp = _sample(normalize_series(s, lowercase=True))
    uniq = pd.unique(samp)
    if len(uniq) <= 2 and set(map(str, uniq)) <= _BOOL_TOKENS:
        return C.T_BOOLEAN, notes
    if numeric_parse_rate(_sample(s)) >= 0.95:
        notes.append("عدد به‌صورت متن ذخیره شده بود و به عدد تبدیل می‌شود")
        return C.T_NUMERIC, notes
    if looks_like_date_strings(samp):
        parsed, failed, dnotes = coerce_datetime(samp)
        if parsed.notna().mean() >= 0.9:
            notes.extend(dnotes)
            return C.T_DATETIME, notes
    n_unique = len(pd.unique(normalize_series(s, lowercase=True).dropna()))
    n_nonnull = int(normalize_series(s, lowercase=True).notna().sum())
    ratio = n_unique / max(n_nonnull, 1)
    avg_len = float(samp.astype(str).str.len().mean()) if len(samp) else 0.0
    if (n_unique > 50 and ratio > 0.5) or avg_len > 60:
        notes.append("تنوع بسیار زیاد یا متن بلند؛ برای تحلیل دسته‌ای قابل‌استفاده نیست")
        return C.T_TEXT, notes
    return C.T_CATEGORICAL, notes


# ============================================================== شناسه
def _looks_like_id(s: pd.Series, ctype: str, name: str, n_unique: int, n_nonnull: int) -> bool:
    if n_nonnull == 0:
        return False
    ratio = n_unique / n_nonnull
    hint = bool(_ID_NAME.search(name.lower()))
    if ctype == C.T_NUMERIC:
        vals = to_numeric_series(s)[0].dropna()
        is_int = len(vals) > 0 and bool((np.mod(vals.to_numpy(), 1) == 0).all())
        if not is_int:
            return False
        if ratio >= 0.99:
            mono = bool(vals.is_monotonic_increasing or vals.is_monotonic_decreasing)
            return hint or mono
        return hint and ratio >= 0.9
    if ctype in (C.T_TEXT, C.T_CATEGORICAL):
        return ratio >= 0.99 or (hint and ratio >= 0.9)
    return False


# ============================================================== یک ستون
def profile_column(s: pd.Series, name: Optional[str] = None, forced_type: Optional[str] = None,
                   high_cardinality_threshold: int = 20) -> ColumnProfile:
    name = str(s.name if name is None else name)
    inferred, notes = infer_column_type(s, name)
    ctype = forced_type or inferred
    n = len(s)
    text_like = is_text_like(s)

    if text_like and ctype in (C.T_CATEGORICAL, C.T_BOOLEAN, C.T_TEXT, C.T_EMPTY):
        view = normalize_series(s, lowercase=False)                 # «شيراز» = «شیراز» ؛ '-' = گمشده
        raw_unique = len(pd.unique(s.dropna()))
        if len(pd.unique(view.dropna())) < raw_unique:
            notes.append("چند مقدار فقط از نظر ي/ی، ك/ک، فاصله یا ارقام فارسی با هم فرق داشتند و یکی حساب شدند")
    else:
        view = s
    if ctype == C.T_NUMERIC:
        view, n_failed = to_numeric_series(s)
        if n_failed:
            notes.append(f"{n_failed} مقدار قابل‌تبدیل به عدد نبود (گمشده حساب می‌شود)")
    n_missing = int(view.isna().sum())
    nn = view.dropna()
    n_unique = int(nn.nunique())
    n_nonnull = len(nn)
    prof = ColumnProfile(name=name, dtype=ctype, pandas_dtype=str(s.dtype), n_missing=n_missing,
                         pct_missing=n_missing / max(n, 1), n_unique=n_unique,
                         unique_ratio=n_unique / max(n_nonnull, 1), notes=notes)
    prof.is_constant = n_unique <= 1 and n_nonnull > 0

    if ctype == C.T_NUMERIC and n_nonnull:
        v = nn.astype(float)
        n_inf = int(np.isinf(v).sum())
        v = v[np.isfinite(v)]
        if len(v):
            q1, med, q3 = v.quantile([.25, .5, .75]).tolist()
            iqr = q3 - q1
            prof.stats = {
                "count": int(len(v)), "mean": float(v.mean()), "std": float(v.std()) if len(v) > 1 else 0.0,
                "min": float(v.min()), "q25": float(q1), "median": float(med), "q75": float(q3), "max": float(v.max()),
                "skew": float(v.skew()) if len(v) > 2 else float("nan"),
                "n_zero": int((v == 0).sum()), "n_negative": int((v < 0).sum()), "n_inf": n_inf,
                "n_iqr_outliers": int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0,
            }
            top = v.round(10).value_counts(normalize=True).iloc[0] if len(v) else 0
            prof.is_near_constant = (not prof.is_constant) and top >= 0.99
            prof.low_cardinality_numeric = bool(
                np.mod(v.to_numpy(), 1).sum() == 0 and n_unique <= 10 and n_unique / max(n_nonnull, 1) < 0.05)
        if n_inf:
            notes.append(f"{n_inf} مقدار بی‌نهایت (inf) وجود دارد")
    elif ctype in (C.T_CATEGORICAL, C.T_BOOLEAN, C.T_TEXT) and n_nonnull:
        vc = nn.astype(str).value_counts()
        prof.top_values = [(k, int(c), float(c / n_nonnull)) for k, c in vc.head(10).items()]
        prof.is_near_constant = (not prof.is_constant) and vc.iloc[0] / n_nonnull >= 0.99
        prof.is_high_cardinality = ctype == C.T_CATEGORICAL and n_unique > high_cardinality_threshold
        rare = int((vc / n_nonnull < 0.01).sum())
        prof.stats = {"n_rare_values": rare, "mode": str(vc.index[0]), "mode_fraction": float(vc.iloc[0] / n_nonnull)}
    elif ctype == C.T_DATETIME and n_nonnull:
        parsed, failed, dnotes = coerce_datetime(s)
        notes.extend(x for x in dnotes if x not in notes)
        p = parsed.dropna()
        if len(p):
            u = p.drop_duplicates().sort_values()
            deltas = u.diff().dropna()
            prof.stats = {
                "min": str(p.min()), "max": str(p.max()), "span_days": float((p.max() - p.min()) / pd.Timedelta(days=1)),
                "is_monotonic_increasing": bool(parsed.dropna().is_monotonic_increasing),
                "n_duplicate_timestamps": int(p.duplicated().sum()),
                "median_interval": str(deltas.median()) if len(deltas) else None,
                "n_unparsable": int(failed),
            }
            if failed:
                notes.append(f"{failed} مقدار قابل‌تبدیل به تاریخ نبود")

    prof.is_id_candidate = _looks_like_id(s, ctype, name, n_unique, n_nonnull) if ctype != C.T_BOOLEAN else False
    return prof


# ================================================================ کل دیتاست
def profile_dataframe(df: pd.DataFrame, type_overrides: Optional[Dict[str, str]] = None,
                      high_cardinality_threshold: int = 20) -> DatasetProfile:
    type_overrides = type_overrides or {}
    cols = {c: profile_column(df[c], c, type_overrides.get(c), high_cardinality_threshold) for c in df.columns}
    n_rows, n_cols = df.shape
    try:
        n_dup = int(df.duplicated().sum())
    except TypeError:       # ستون‌هایی با مقدار غیر hashable
        n_dup = 0
    type_counts = {t: sum(1 for c in cols.values() if c.dtype == t) for t in C.COLUMN_TYPES}
    total_missing = int(sum(c.n_missing for c in cols.values()))
    prof = DatasetProfile(
        n_rows=n_rows, n_cols=n_cols, n_duplicate_rows=n_dup,
        memory_mb=float(df.memory_usage(deep=True).sum() / 1e6), columns=cols, type_counts=type_counts,
        total_missing_cells=total_missing, pct_missing_cells=total_missing / max(n_rows * n_cols, 1),
        constant_columns=[c.name for c in cols.values() if c.is_constant],
        id_candidates=[c.name for c in cols.values() if c.is_id_candidate],
        datetime_columns=[c.name for c in cols.values() if c.dtype == C.T_DATETIME],
        high_cardinality_columns=[c.name for c in cols.values() if c.is_high_cardinality],
    )
    w = prof.warnings
    if n_dup:
        w.append(f"{n_dup} ردیف کاملاً تکراری وجود دارد ({100 * n_dup / max(n_rows, 1):.1f}٪).")
    for c in cols.values():
        if c.dtype == C.T_EMPTY:
            w.append(f"ستون «{c.name}» کاملاً خالی است.")
        elif c.pct_missing > 0.5:
            w.append(f"ستون «{c.name}» بیش از ۵۰٪ مقدار گمشده دارد ({100 * c.pct_missing:.0f}٪).")
        if c.is_constant:
            w.append(f"ستون «{c.name}» ثابت است (یک مقدار) و اطلاعاتی ندارد.")
        elif c.is_near_constant:
            w.append(f"ستون «{c.name}» تقریباً ثابت است (≥۹۹٪ یک مقدار)؛ مقدارهای نادرش می‌توانند ناهنجاری باشند.")
        if c.is_high_cardinality:
            w.append(f"ستون دسته‌ای «{c.name}» تنوع زیادی دارد ({c.n_unique} مقدار).")
        if c.dtype == C.T_TEXT:
            w.append(f"ستون «{c.name}» متن/شناسه‌ی رشته‌ای است و در تحلیل استفاده نمی‌شود مگر نوعش را اصلاح کنید.")
        if c.stats.get("n_inf"):
            w.append(f"ستون «{c.name}» مقدار بی‌نهایت دارد.")
    return prof
