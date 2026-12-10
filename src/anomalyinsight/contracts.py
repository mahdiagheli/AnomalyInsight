"""
قرارداد داده‌ی تیم: سه شیء که ماژول‌ها به هم می‌دهند.

    LoadResult   : خروجی Data Loader
    ColumnRoles  : نقش ستون‌ها (تشخیص سامانه + انتخاب کاربر)
    PreparedData : خروجی نهایی نفر اول و ورودی Detection Engine (نفر دوم)

قاعده‌ی طلایی: همه‌ی آرایه‌ها و DataFrame های PreparedData «موقعیتی هم‌ردیف‌اند»؛ یعنی ردیف i در X،
X_raw، timestamps، y_true و ... یک نمونه است و `row_ids[i]` شماره‌ی ردیف آن در فایل اصلی (۰ = اولین ردیف داده).
`row_ids[i] == -1` یعنی ردیفِ ساخته‌شده توسط Resampling که در فایل اصلی وجود نداشت.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .errors import PreparationError


@dataclass
class LoadResult:
    df: pd.DataFrame                       # index = شماره‌ی ردیف اصلی فایل (row_id)
    warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)   # format, encoding, delimiter, sheet, ...

    def preview(self, n: int = 5) -> pd.DataFrame:
        return self.df.head(n)


@dataclass
class ColumnRoles:
    features: List[str]
    dtypes: Dict[str, str] = field(default_factory=dict)   # numeric | categorical | boolean | datetime | text | empty
    id_col: Optional[str] = None
    target: Optional[str] = None
    timestamp: Optional[str] = None
    entity_id: Optional[str] = None
    excluded: List[str] = field(default_factory=list)
    target_kind: Optional[str] = None      # "anomaly_label" | "other" | None
    anomaly_value: Any = 1                 # مقداری از target که یعنی «ناهنجار» (وقتی target_kind="anomaly_label")
    reasons: Dict[str, str] = field(default_factory=dict)   # توضیح پیشنهادهای سامانه برای هر ستون

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ColumnRoles":
        return ColumnRoles(**d)


@dataclass
class Segment:
    """بازه‌ی پیوسته‌ی ردیف‌های یک موجودیت (دستگاه/سنسور) در PreparedData سری زمانی. stop انحصاری است."""
    entity_id: Any
    start: int
    stop: int

    def __len__(self):
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass
class PreparedData:
    kind: str                                   # numeric | categorical | mixed | timeseries
    X: np.ndarray                               # (n, d) float64؛ بدون NaN/inf؛ مقیاس‌بندی/کدگذاری‌شده
    X_raw: pd.DataFrame                         # ویژگی‌های اصلی بعد از پاک‌سازی، بدون مقیاس‌بندی/کدگذاری (RangeIndex)
    row_ids: np.ndarray                         # (n,) شماره‌ی ردیف اصلی؛ -1 = ردیف ساخته‌شده
    feature_names: List[str]                    # نام ستون‌های X
    raw_feature_names: List[str]                # نام ستون‌های X_raw
    distance_matrix: Optional[np.ndarray] = None   # (n, n) float32 ؛ فقط داده‌ی ترکیبی (Gower)
    timestamps: Optional[np.ndarray] = None     # (n,) datetime64 ؛ فقط سری زمانی
    entity_ids: Optional[np.ndarray] = None     # (n,) ؛ فقط سری زمانیِ چندموجودیتی
    segments: List[Segment] = field(default_factory=list)  # سری زمانی: بازه‌ی هر موجودیت
    imputed_mask: Optional[np.ndarray] = None   # (n,) bool ؛ ردیفی که حداقل یک مقدارش پر شده یا ساخته شده
    y_true: Optional[np.ndarray] = None         # (n,) 0/1 ؛ 1 = ناهنجار (فقط وقتی target برچسب ناهنجاری است)
    target_values: Optional[np.ndarray] = None  # (n,) مقدار خام ستون هدف (برای نمایش)
    steps: List[str] = field(default_factory=list)       # شرح پیش‌پردازش (برای گزارش نهایی)
    warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def is_multivariate(self) -> bool:
        return len(self.raw_feature_names) > 1

    def summary(self) -> dict:
        return {
            "kind": self.kind, "n_rows": self.n_rows, "n_features_X": self.n_features,
            "n_features_raw": len(self.raw_feature_names), "has_labels": self.y_true is not None,
            "n_true_anomalies": None if self.y_true is None else int(self.y_true.sum()),
            "has_distance_matrix": self.distance_matrix is not None,
            "n_entities": len(self.segments) if self.segments else None,
            "n_imputed_rows": None if self.imputed_mask is None else int(self.imputed_mask.sum()),
            "dropped_rows": {k: len(v) for k, v in self.meta.get("dropped_rows", {}).items()},
            "n_steps": len(self.steps), "n_warnings": len(self.warnings),
        }

    def original_rows(self, df: pd.DataFrame, positions=None) -> pd.DataFrame:
        """ردیف‌های اصلی فایل برای موقعیت‌های داده‌شده (پیش‌فرض: همه). ردیف‌های ساخته‌شده (-1) حذف می‌شوند."""
        ids = self.row_ids if positions is None else self.row_ids[np.asarray(positions)]
        return df.loc[ids[ids >= 0]]

    def validate(self) -> "PreparedData":
        """بررسی سازگاری درونی؛ pipeline در پایان آن را صدا می‌زند."""
        n = self.n_rows
        problems = []
        if self.X.ndim != 2:
            problems.append("X باید دوبعدی باشد")
        if not np.isfinite(self.X).all():
            problems.append("X شامل NaN یا inf است")
        if len(self.X_raw) != n or len(self.row_ids) != n:
            problems.append("X ، X_raw و row_ids هم‌طول نیستند")
        real = self.row_ids[self.row_ids >= 0]
        if len(np.unique(real)) != len(real):
            problems.append("row_ids تکراری دارد")
        for name in ("timestamps", "entity_ids", "imputed_mask", "y_true", "target_values"):
            arr = getattr(self, name)
            if arr is not None and len(arr) != n:
                problems.append(f"{name} هم‌طول X نیست")
        if self.distance_matrix is not None and self.distance_matrix.shape != (n, n):
            problems.append("distance_matrix باید n×n باشد")
        if self.segments and (self.segments[0].start != 0 or self.segments[-1].stop != n
                              or any(a.stop != b.start for a, b in zip(self.segments, self.segments[1:]))):
            problems.append("segments کل ردیف‌ها را پیوسته نمی‌پوشانند")
        if problems:
            raise PreparationError("PreparedData ناسازگار است: " + "؛ ".join(problems), "INCONSISTENT_OUTPUT")
        return self
