"""
تعیین نقش ستون‌ها.

    suggest_roles(df, profile)     -> ColumnRoles   (پیشنهاد سامانه؛ کاربر می‌تواند همه‌چیز را عوض کند)
    resolve_roles(df, roles)       -> (ColumnRoles, [RoleIssue])   (اعتبارسنجی + اصلاح خودکار)

هدف اصلی: «جلوگیری از ورود تصادفی شناسه‌ها و Target به مدل‌های بدون نظارت». هر ستونی که نقش دیگری دارد
(شناسه، هدف، زمان، موجودیت، حذف‌شده) خودکار از ویژگی‌ها کنار گذاشته می‌شود. ستونی که اسمش شبیه برچسب است
(is_anomaly ، anomaly_type ، churn ، ...) به‌طور پیش‌فرض «حذف‌شده» پیشنهاد می‌شود تا نشت اطلاعات نداشته باشیم.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .contracts import ColumnRoles
from .profiler import DatasetProfile, infer_column_type, profile_dataframe
from .textnorm import coerce_datetime, normalize_text

_ANOM = re.compile(r"anomal|outlier|fraud|attack|intrusion|defect|fault|ناهنجار|پرت|تقلب", re.I)
_LABEL = re.compile(r"(^|[_\-\s.])(label|target|class|y|churn|outcome|response)($|[_\-\s.])|برچسب|هدف", re.I)
_TYPE_COL = re.compile(r"type|kind|category|نوع", re.I)
_ENTITY = re.compile(r"device|sensor|machine|entity|unit|station|meter|node|asset|equipment|plant|vehicle|turbine"
                     r"|دستگاه|سنسور|ماشین|ایستگاه", re.I)
_TIME_NAME = re.compile(r"time|date|stamp|datetime|(^|[_\-])ts$|زمان|تاریخ", re.I)
_ANOMALY_TOKENS = {"anomaly", "anomalous", "outlier", "abnormal", "attack", "fraud", "fault", "defect",
                   "yes", "true", "1", "ناهنجار", "بله", "پرت", "غیرعادی"}


@dataclass
class RoleIssue:
    level: str          # "error" | "warning"
    code: str
    message: str


def _py(v):
    return v.item() if hasattr(v, "item") else v


def guess_anomaly_value(s: pd.Series):
    """مقداری از ستون برچسب که احتمالاً «ناهنجار» است."""
    vals = list(pd.unique(s.dropna()))
    if not vals:
        return 1
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        if set(np.asarray(vals, dtype=float).tolist()) <= {0.0, 1.0}:
            return 1
    for v in vals:
        if normalize_text(v) in _ANOMALY_TOKENS:
            return _py(v)
    return _py(s.value_counts().index[-1])          # در غیر این صورت کلاس اقلیت


# ================================================================ پیشنهاد
def suggest_roles(df: pd.DataFrame, profile: Optional[DatasetProfile] = None,
                  assume_timeseries: Optional[bool] = None) -> ColumnRoles:
    """
    نقش ستون‌ها را پیشنهاد می‌دهد.
    assume_timeseries: None = تشخیص خودکار ؛ True = ستون زمان حتماً انتخاب شود ؛ False = هرگز سری زمانی نباشد.
    (تشخیص خودکار حدس است؛ رابط کاربری باید به کاربر اجازه‌ی تأیید یا تغییر بدهد.)
    """
    prof = profile or profile_dataframe(df)
    cols = prof.columns
    roles = ColumnRoles(features=[], dtypes={c: p.dtype for c, p in cols.items()})
    why = roles.reasons
    taken = set()

    # ---- هدف / برچسب
    anom_binary = [c for c in cols if _ANOM.search(c) and not _TYPE_COL.search(c) and cols[c].n_unique == 2]
    labels = [c for c in cols if _LABEL.search(c) and c not in anom_binary and cols[c].n_unique <= 20]
    if anom_binary:
        t = anom_binary[0]
        roles.target, roles.target_kind = t, "anomaly_label"
        roles.anomaly_value = guess_anomaly_value(df[t])
        why[t] = f"برچسب ناهنجاری (مقدار ناهنجار: {roles.anomaly_value!r})؛ فقط برای ارزیابی، وارد مدل نمی‌شود"
    elif labels:
        t = labels[0]
        roles.target, roles.target_kind = t, "other"
        why[t] = "ستون هدف احتمالی؛ وارد مدل نمی‌شود"
    if roles.target:
        taken.add(roles.target)
    for c in cols:
        if c in taken:
            continue
        if _ANOM.search(c) or _LABEL.search(c):
            roles.excluded.append(c)
            why[c] = "نام ستون شبیه برچسب/هدف است؛ برای جلوگیری از نشت اطلاعات حذف شد (در صورت لزوم برگردانید)"
            taken.add(c)

    # ---- شناسه
    ids = [c for c in prof.id_candidates if c not in taken]
    if ids:
        roles.id_col = ids[0]
        why[ids[0]] = "شبیه شناسه‌ی ردیف است؛ وارد مدل نمی‌شود"
        taken.add(ids[0])
        for extra in ids[1:]:
            roles.excluded.append(extra)
            why[extra] = "شبیه شناسه است و از ویژگی‌ها کنار گذاشته شد"
            taken.add(extra)

    # ---- زمان
    if assume_timeseries is not False:
        dts = [c for c in prof.datetime_columns if c not in taken]
        if dts:
            def rank(c):
                mono = bool(cols[c].stats.get("is_monotonic_increasing"))
                return (not _TIME_NAME.search(c), not mono, c)
            cand = sorted(dts, key=rank)[0]
            looks_ts = bool(_TIME_NAME.search(cand)) or bool(cols[cand].stats.get("is_monotonic_increasing"))
            if assume_timeseries or looks_ts:
                roles.timestamp = cand
                taken.add(cand)
                why[cand] = "ستون زمان؛ داده به‌عنوان سری زمانی در نظر گرفته می‌شود (اگر سری زمانی نیست آن را خالی کنید)"
    is_ts = roles.timestamp is not None

    # ---- موجودیت (دستگاه/سنسور)
    if is_ts:
        n = prof.n_rows
        for c in cols:
            if c in taken or cols[c].dtype not in (C.T_CATEGORICAL, C.T_TEXT, C.T_NUMERIC):
                continue
            if _ENTITY.search(c) and 2 <= cols[c].n_unique <= min(1000, max(2, n // 10)):
                roles.entity_id = c
                taken.add(c)
                why[c] = "شناسه‌ی دستگاه/موجودیت؛ هر مقدار یک سری زمانی جدا"
                break

    # ---- ویژگی‌ها
    for c, p in cols.items():
        if c in taken:
            continue
        if p.is_constant:
            roles.excluded.append(c); why[c] = "ثابت است (اطلاعاتی ندارد)"
        elif p.dtype == C.T_EMPTY:
            roles.excluded.append(c); why[c] = "کاملاً خالی است"
        elif p.dtype == C.T_TEXT:
            roles.excluded.append(c); why[c] = "متن/شناسه‌ی رشته‌ای؛ برای تحلیل قابل‌استفاده نیست"
        elif p.dtype == C.T_DATETIME:
            roles.excluded.append(c); why[c] = "ستون تاریخ که نقش زمان ندارد؛ از ویژگی‌ها کنار گذاشته شد"
        elif p.dtype == C.T_CATEGORICAL and is_ts:
            roles.excluded.append(c); why[c] = "در سری زمانی فقط ویژگی عددی پشتیبانی می‌شود"
        else:
            roles.features.append(c)
    return roles


# ============================================================== اعتبارسنجی
def resolve_roles(df: pd.DataFrame, roles: ColumnRoles) -> Tuple[ColumnRoles, List[RoleIssue]]:
    """
    نقش‌ها را اعتبارسنجی و اصلاح می‌کند. خروجی: (نقش‌های اصلاح‌شده، مشکلات).
    مشکل با level="error" یعنی تحلیل ممکن نیست؛ "warning" یعنی خودکار اصلاح شد.
    """
    r = copy.deepcopy(roles)
    issues: List[RoleIssue] = []
    err = lambda code, msg: issues.append(RoleIssue("error", code, msg))
    warn = lambda code, msg: issues.append(RoleIssue("warning", code, msg))
    cols = set(df.columns)

    for label, val in [("شناسه", r.id_col), ("هدف", r.target), ("زمان", r.timestamp), ("موجودیت", r.entity_id)]:
        if val is not None and val not in cols:
            err("COLUMN_NOT_FOUND", f"ستون {label} «{val}» در داده نیست.")
    missing = [c for c in list(r.features) + list(r.excluded) if c not in cols]
    if missing:
        err("COLUMN_NOT_FOUND", f"ستون‌های «{'، '.join(missing)}» در داده نیستند.")
    if any(i.level == "error" for i in issues):
        return r, issues

    if r.entity_id and not r.timestamp:
        warn("ENTITY_WITHOUT_TIME", "شناسه‌ی موجودیت بدون ستون زمان معنی ندارد و نادیده گرفته شد.")
        r.entity_id = None
    if r.target_kind == "anomaly_label" and not r.target:
        warn("NO_TARGET", "نوع هدف «برچسب ناهنجاری» است ولی ستون هدف انتخاب نشده؛ نادیده گرفته شد.")
        r.target_kind = None

    # ستونی که نقش دیگری دارد، ویژگی نیست
    others = {c: n for c, n in [(r.id_col, "شناسه"), (r.target, "هدف"), (r.timestamp, "زمان"),
                                (r.entity_id, "موجودیت")] if c}
    for c in r.excluded:
        others.setdefault(c, "حذف‌شده")
    feats, seen = [], set()
    for c in r.features:
        if c in seen:
            continue
        seen.add(c)
        if c in others:
            warn("FEATURE_HAS_ROLE", f"ستون «{c}» نقش «{others[c]}» دارد و از ویژگی‌ها حذف شد.")
            continue
        feats.append(c)

    # نوع ستون‌ها
    is_ts = r.timestamp is not None
    ok = []
    for c in feats:
        t = r.dtypes.get(c) or infer_column_type(df[c], c)[0]
        r.dtypes[c] = t
        if t in (C.T_TEXT, C.T_EMPTY, C.T_DATETIME):
            warn("UNUSABLE_TYPE", f"ستون «{c}» از نوع «{t}» است و در تحلیل استفاده نمی‌شود.")
        elif is_ts and t == C.T_CATEGORICAL:
            warn("TS_CATEGORICAL", f"ستون دسته‌ای «{c}» در سری زمانی پشتیبانی نمی‌شود و کنار گذاشته شد.")
        else:
            ok.append(c)
    r.features = ok
    if not r.features:
        err("NO_FEATURES", "هیچ ستون قابل‌تحلیلی برای ویژگی باقی نمانده است. ستون‌ها و نقش‌ها را بررسی کنید.")

    if r.timestamp:
        parsed, failed, _ = coerce_datetime(df[r.timestamp].head(2000))
        if parsed.notna().mean() < 0.8:
            err("BAD_TIMESTAMP", f"ستون «{r.timestamp}» به‌عنوان تاریخ/زمان خوانده نمی‌شود.")
        r.dtypes[r.timestamp] = C.T_DATETIME

    if r.target is not None and r.target_kind == "anomaly_label":
        vals = df[r.target].dropna()
        if len(vals) == 0:
            warn("EMPTY_TARGET", "ستون برچسب ناهنجاری خالی است؛ ارزیابی ممکن نیست.")
        elif not _label_present(vals, r.anomaly_value):
            warn("ANOMALY_VALUE_ABSENT", f"مقدار ناهنجار {r.anomaly_value!r} در ستون «{r.target}» وجود ندارد.")
    return r, issues


def _label_present(vals: pd.Series, anomaly_value) -> bool:
    return bool(labels_to_binary(vals, anomaly_value).any())


def labels_to_binary(s: pd.Series, anomaly_value) -> np.ndarray:
    """ستون برچسب را به 0/1 تبدیل می‌کند (1 = ناهنجار). مقدار گمشده → 0."""
    if pd.api.types.is_bool_dtype(s):
        target = bool(anomaly_value) if not isinstance(anomaly_value, str) else normalize_text(anomaly_value) in _ANOMALY_TOKENS
        return (s.astype(bool) == target).to_numpy().astype(int)
    if pd.api.types.is_numeric_dtype(s):
        try:
            return (s.astype("float64") == float(anomaly_value)).to_numpy().astype(int)
        except (TypeError, ValueError):
            pass
    norm = s.map(lambda x: normalize_text(x) if pd.notna(x) else None)
    return (norm == normalize_text(anomaly_value)).to_numpy().astype(int)
