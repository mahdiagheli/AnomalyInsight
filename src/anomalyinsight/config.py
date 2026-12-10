"""ثابت‌ها و تنظیمات پیش‌پردازش."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

# ----------------------------------------------------------- نوع ستون‌ها
T_NUMERIC = "numeric"
T_CATEGORICAL = "categorical"
T_BOOLEAN = "boolean"
T_DATETIME = "datetime"
T_TEXT = "text"        # متن آزاد، نام‌ها و شناسه‌های رشته‌ای (برای تحلیل قابل‌استفاده نیست)
T_EMPTY = "empty"      # ستونی که همه‌ی مقدارهایش خالی است
COLUMN_TYPES = (T_NUMERIC, T_CATEGORICAL, T_BOOLEAN, T_DATETIME, T_TEXT, T_EMPTY)

# ------------------------------------------------------- نوع داده (kind)
K_NUMERIC = "numeric"
K_CATEGORICAL = "categorical"
K_MIXED = "mixed"
K_TIMESERIES = "timeseries"
KINDS = (K_NUMERIC, K_CATEGORICAL, K_MIXED, K_TIMESERIES)

# -------------------------------------------- مقیاس‌بندی پیش‌فرض هر الگوریتم
# «none» یعنی الگوریتم به مقیاس حساس نیست (درختی/رتبه‌ای/آماری) و داده‌ی خام بهتر است.
# فهرست را نفر دوم می‌تواند کامل یا اصلاح کند؛ کلیدها با نرمال‌سازی (حروف کوچک و _) تطبیق داده می‌شوند.
SCALER_BY_ALGORITHM = {
    "zscore": "none", "iqr": "none", "mad": "none", "hampel": "none",
    "isolation_forest": "none", "iforest": "none", "ecod": "none", "copod": "none",
    "frequency": "none", "seasonal_decomposition": "none",
    "lof": "robust", "local_outlier_factor": "robust", "dbscan": "robust", "knn": "robust",
    "ocsvm": "robust", "oneclasssvm": "robust", "pca": "standard", "kmeans": "standard",
    "matrix_profile": "none", "timeseries_od": "robust",
}
DEFAULT_SCALER = "robust"   # برای کشف ناهنجاری مقاوم‌تر از Standard است (میانگین/انحراف معیار خودشان تحت تأثیر ناهنجاری‌اند)

_ALLOWED = {
    "duplicates": ("keep", "drop"),
    "missing_numeric": ("median", "mean", "zero", "constant", "drop_rows"),
    "missing_categorical": ("category", "mode", "drop_rows"),
    "scaler": ("auto", "standard", "minmax", "robust", "none"),
    "categorical_encoding": ("auto", "onehot", "frequency"),
    "gower_numeric_norm": ("range", "iqr", "std"),
    "missing_timeseries": ("interpolate", "ffill", "median", "drop_rows"),
    "duplicate_timestamps": ("mean", "first", "last", "keep"),
    "resample_agg": ("mean", "median", "first", "last", "sum", "max", "min"),
}


@dataclass
class PreprocessConfig:
    """همه‌ی انتخاب‌های پیش‌پردازش. مقدارهای پیش‌فرض برای کشف ناهنجاری انتخاب شده‌اند."""
    # ---- عمومی
    duplicates: str = "keep"                 # keep | drop  (رکورد تکراری روی ستون‌های ویژگی)
    max_rows: Optional[int] = None           # نمونه‌گیری تصادفی (برای سری زمانی نادیده گرفته می‌شود)
    random_state: int = 0
    drop_all_missing_rows: bool = True       # ردیفی که همه‌ی ویژگی‌هایش خالی است حذف شود
    # ---- عددی
    missing_numeric: str = "median"          # median | mean | zero | constant | drop_rows
    missing_numeric_constant: float = 0.0
    add_missing_indicator: bool = False      # ستون «این مقدار گمشده بود» (فقط در X)
    invalid_values: Tuple = ()               # مقدارهای نگهبان (مثل -999) که گمشده حساب شوند
    scaler: str = "auto"                     # auto | standard | minmax | robust | none
    algorithm: Optional[str] = None          # برای انتخاب خودکار مقیاس‌بندی (scaler="auto")
    # ---- دسته‌ای
    missing_categorical: str = "category"    # category | mode | drop_rows
    normalize_text: bool = True              # یکسان‌سازی ي/ی، ك/ک، ارقام فارسی، فاصله‌ها
    lowercase: bool = True
    categorical_encoding: str = "auto"       # auto | onehot | frequency
    max_onehot_cardinality: int = 20
    rare_threshold: float = 0.01             # کسر فراوانی زیر آن «نادر» است (فقط گزارش؛ از X_raw حذف نمی‌شود)
    # ---- ترکیبی
    compute_distance: bool = True            # ماتریس فاصله‌ی Gower برای داده‌ی ترکیبی
    gower_max_rows: int = 5000               # بالاتر از آن ماتریس ساخته نمی‌شود (حافظه n^2)
    gower_numeric_norm: str = "range"        # range | iqr | std
    # ---- سری زمانی
    dayfirst: bool = False
    missing_timeseries: str = "interpolate"  # interpolate | ffill | median | drop_rows
    duplicate_timestamps: str = "mean"       # mean | first | last | keep
    resample_rule: Optional[str] = None      # مثلاً "1h" ، "10min" ، "1D" ؛ None = بدون Resampling
    resample_agg: str = "mean"
    ts_scale_per_entity: bool = True
    ts_min_points: int = 10                  # موجودیتی با نقطه‌ی کمتر کنار گذاشته می‌شود
    ts_gap_factor: float = 1.5               # فاصله‌ی بزرگ‌تر از این ضریب × فاصله‌ی معمول = شکاف

    def validate(self):
        for name, allowed in _ALLOWED.items():
            val = getattr(self, name)
            if val not in allowed:
                raise ValueError(f"{name}={val!r} نامعتبر است؛ مقدارهای مجاز: {allowed}")
        if self.max_rows is not None and self.max_rows < 10:
            raise ValueError("max_rows باید حداقل 10 باشد")
        if not 0 < self.rare_threshold < 1:
            raise ValueError("rare_threshold باید بین 0 و 1 باشد")
        return self
