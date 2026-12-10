"""
داده‌ی ترکیبی: فاصله‌ی Gower.

    D[i, j] = میانگین وزنی فاصله‌ی ویژگی‌ها:
        عددی   : |x_i - x_j| / دامنه‌ی ستون   (دامنه = max - min ؛ یا IQR/std با clip به 1)
        دسته‌ای : 0 اگر برابر، وگرنه 1
    مقدار در [0, 1] ؛ متقارن ؛ قطر صفر. ورودی نباید NaN داشته باشد (پیش‌پردازش پرشان می‌کند).

حافظه n² است (float32: ۵۰۰۰ ردیف ≈ ۱۰۰ مگابایت)؛ محاسبه بلوکی انجام می‌شود تا موقت‌ها بزرگ نشوند.
فقط الگوریتم‌هایی که ماتریس فاصله لازم دارند (LOF/DBSCAN با metric="precomputed") به آن نیاز دارند.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .errors import PreparationError


def estimate_distance_memory_mb(n: int, dtype=np.float32) -> float:
    return n * n * np.dtype(dtype).itemsize / 1e6


def gower_distance(numeric: Optional[pd.DataFrame], categorical: Optional[pd.DataFrame],
                   numeric_norm: str = "range", weights: Optional[Sequence[float]] = None,
                   block_mb: float = 64.0) -> np.ndarray:
    """ماتریس فاصله‌ی Gower (n×n، float32). weights به ترتیب [ستون‌های عددی..., ستون‌های دسته‌ای...]."""
    num = np.empty((0, 0)) if numeric is None or numeric.shape[1] == 0 else numeric.to_numpy(dtype="float64")
    cat_codes = []
    if categorical is not None and categorical.shape[1]:
        for c in categorical.columns:
            cat_codes.append(pd.factorize(categorical[c].astype(str))[0])
    n = len(numeric) if numeric is not None and numeric.shape[1] else (len(categorical) if cat_codes else 0)
    d_num, d_cat = (num.shape[1] if num.size else 0), len(cat_codes)
    if n == 0 or d_num + d_cat == 0:
        raise PreparationError("برای فاصله‌ی Gower حداقل یک ستون و یک ردیف لازم است.", "EMPTY_DISTANCE_INPUT")
    if num.size and np.isnan(num).any():
        raise PreparationError("ورودی Gower نباید NaN داشته باشد.", "NAN_IN_GOWER")
    w = np.ones(d_num + d_cat) if weights is None else np.asarray(weights, dtype="float64")
    if len(w) != d_num + d_cat:
        raise PreparationError("تعداد وزن‌ها با تعداد ستون‌ها برابر نیست.", "BAD_WEIGHTS")
    total = float(w.sum())

    scale = np.ones(d_num)
    for j in range(d_num):
        col = num[:, j]
        mm = float(col.max() - col.min())
        if numeric_norm == "range":
            sc = mm
        elif numeric_norm == "iqr":
            q1, q3 = np.percentile(col, [25, 75])
            sc = float(q3 - q1) or mm
        else:
            sc = float(col.std()) or mm
        scale[j] = sc if sc > 0 else 1.0
    clip = numeric_norm != "range"

    D = np.zeros((n, n), dtype=np.float32)
    rows_per_block = max(1, int(block_mb * 1e6 / (n * 4)))
    for start in range(0, n, rows_per_block):
        sl = slice(start, min(n, start + rows_per_block))
        acc = np.zeros((sl.stop - sl.start, n), dtype=np.float32)
        for j in range(d_num):
            diff = np.abs(num[sl, j][:, None] - num[:, j][None, :]) / scale[j]
            if clip:
                np.minimum(diff, 1.0, out=diff)
            acc += (w[j] * diff).astype(np.float32)
        for j, codes in enumerate(cat_codes):
            acc += (w[d_num + j] * (codes[sl][:, None] != codes[None, :])).astype(np.float32)
        D[sl] = acc / total
    np.fill_diagonal(D, 0.0)
    return D
