"""
پیش‌پردازش سری زمانی.

ورودی: ستون زمان، ستون(های) اندازه‌گیری عددی، و (اختیاری) شناسه‌ی موجودیت (دستگاه/سنسور).
خروجی: ردیف‌ها مرتب شده بر اساس (موجودیت، زمان)، هر موجودیت یک `Segment` پیوسته.

حفظ ارتباط با داده‌ی اصلی:
  * row_ids[i] شماره‌ی ردیف اصلی فایل است (Timestamp های تکراری: اولین ردیف گروه).
  * row_ids[i] == -1 یعنی ردیف توسط Resampling ساخته شده (در فایل نبود).
  * imputed_mask[i] == True یعنی حداقل یک مقدار آن ردیف پر یا درون‌یابی شده.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .contracts import PreparedData, Segment
from .errors import PreparationError
from .numeric import choose_scaler, make_scaler
from .textnorm import normalize_text

LABEL = "__label"
TARGET = "__target"
RID = "__rid"
ENT = "__ent"
INS = "__inserted"


@dataclass
class TSBlock:
    raw: pd.DataFrame
    X: np.ndarray
    names: List[str]
    row_ids: np.ndarray
    timestamps: np.ndarray
    entity_ids: Optional[np.ndarray]
    segments: List[Segment]
    imputed_mask: np.ndarray
    y: Optional[np.ndarray]
    target_values: Optional[np.ndarray]
    scaler_name: str
    info: Dict[str, dict] = field(default_factory=dict)


def analyze_timestamps(ts: pd.Series, gap_factor: float = 1.5) -> dict:
    """منظم بودن فاصله‌ها و شکاف‌ها (ts مرتب‌شده)."""
    n = len(ts)
    out = {"n_points": n, "start": str(ts.iloc[0]) if n else None, "end": str(ts.iloc[-1]) if n else None,
           "median_interval": None, "n_duplicate_timestamps": 0, "n_gaps": 0, "max_gap": None,
           "irregular_fraction": 0.0, "is_regular": True}
    if n < 2:
        return out
    d = ts.diff().dropna()
    out["n_duplicate_timestamps"] = int((d == pd.Timedelta(0)).sum())
    pos = d[d > pd.Timedelta(0)]
    if pos.empty:
        return out
    med = pos.median()
    out["median_interval"] = str(med)
    gaps = pos[pos > gap_factor * med]
    out["n_gaps"] = int(len(gaps))
    out["max_gap"] = str(gaps.max()) if len(gaps) else None
    irr = float(((pos - med).abs() > 0.01 * med).mean())
    out["irregular_fraction"] = irr
    out["is_regular"] = irr <= 0.05
    return out


def _validate_rule(rule: str):
    try:
        return pd.tseries.frequencies.to_offset(rule)
    except Exception:
        raise PreparationError(f"قاعده‌ی Resampling «{rule}» نامعتبر است (مثال: '10min' ، '1h' ، '1D').", "BAD_RESAMPLE_RULE")


def prepare_timeseries(df: pd.DataFrame, features: List[str], boolean_cols: List[str], timestamp: str,
                       entity: Optional[str], cfg, steps: List[str], warnings: List[str],
                       dropped: Dict[str, np.ndarray]) -> TSBlock:
    """
    df: ایندکس = شماره‌ی ردیف اصلی؛ ستون‌ها: features (float) ، timestamp (datetime) ، entity (اختیاری)،
        LABEL (0/1، اختیاری) ، TARGET (اختیاری).
    """
    work = df.copy()
    work[RID] = work.index.to_numpy()
    has_label, has_target = LABEL in work.columns, TARGET in work.columns
    bool_set = set(boolean_cols)

    # ---- زمان نامعتبر
    bad_t = work[timestamp].isna()
    if bad_t.any():
        dropped["invalid_timestamp"] = work.loc[bad_t, RID].to_numpy()
        warnings.append(f"{int(bad_t.sum())} ردیف به‌خاطر زمان نامعتبر یا خالی حذف شد.")
        work = work[~bad_t]
    if work.empty:
        raise PreparationError("هیچ ردیفی با زمان معتبر باقی نماند.", "NO_VALID_TIMESTAMPS")

    # ---- موجودیت
    if entity:
        ent = work[entity].map(lambda x: normalize_text(x, lowercase=False) if pd.notna(x) else "__missing__")
        if (ent == "__missing__").any():
            warnings.append(f"{int((ent == '__missing__').sum())} ردیف شناسه‌ی موجودیت نداشت و در گروه «__missing__» آمد.")
        work[ENT] = ent.to_numpy()
    else:
        work[ENT] = "__all__"

    # ---- مرتب‌سازی
    # شماره‌ی ردیف اصلی کلید سوم مرتب‌سازی است تا «اولین/آخرین» ردیف Timestamp های تکراری به ترتیب ردیف‌ها در فایل
    # بستگی نداشته باشد (بُر زدن فایل نباید خروجی را عوض کند).
    work = work.sort_values([ENT, timestamp, RID], kind="stable")
    steps.append("مرتب‌سازی ردیف‌ها بر اساس (" + ("موجودیت، " if entity else "") + "زمان)")

    # ---- Timestamp تکراری
    dup_extra = work.duplicated([ENT, timestamp], keep="first")
    n_dup = int(dup_extra.sum())
    if n_dup:
        policy = cfg.duplicate_timestamps
        if policy == "keep":
            warnings.append(f"{n_dup} Timestamp تکراری وجود دارد و نگه داشته شد؛ بعضی الگوریتم‌ها به زمان یکتا نیاز دارند.")
        elif policy in ("first", "last"):
            keep = policy
            drop_mask = work.duplicated([ENT, timestamp], keep=keep)
            dropped["duplicate_timestamp"] = work.loc[drop_mask, RID].to_numpy()
            work = work[~drop_mask]
            steps.append(f"Timestamp های تکراری ({n_dup} ردیف اضافه): نگه‌داشتن {'اولین' if keep == 'first' else 'آخرین'} مقدار")
        else:
            dropped["duplicate_timestamp"] = work.loc[dup_extra, RID].to_numpy()
            agg = {f: ("max" if f in bool_set else "mean") for f in features}
            agg[RID] = "first"
            if has_label:
                agg[LABEL] = "max"
            if has_target:
                agg[TARGET] = "first"
            work = work.groupby([ENT, timestamp], sort=False, as_index=False).agg(agg)
            steps.append(f"Timestamp های تکراری ({n_dup} ردیف اضافه): میانگین‌گیری مقدارها (برچسب: بیشینه)")

    # ---- پردازش هر موجودیت
    rule = cfg.resample_rule
    if rule:
        _validate_rule(rule)
    blocks, info, short = [], {}, []
    for name, e in work.groupby(ENT, sort=True):
        if len(e) < cfg.ts_min_points:
            short.append((name, e[RID].to_numpy()))
            continue
        info[str(name)] = analyze_timestamps(e[timestamp], cfg.ts_gap_factor)
        if rule:
            fr = e.set_index(timestamp)
            num_cols = [f for f in features if f not in bool_set]
            parts = []
            if num_cols:
                parts.append(fr[num_cols].resample(rule).agg(cfg.resample_agg))
            if bool_set:
                parts.append(fr[[f for f in features if f in bool_set]].resample(rule).max())
            out = pd.concat(parts, axis=1)[features]
            rid = fr[RID].resample(rule).first()
            out[RID] = rid.fillna(-1).astype("int64")
            out[INS] = rid.isna().to_numpy()
            if has_label:
                out[LABEL] = fr[LABEL].resample(rule).max().fillna(0)
            if has_target:
                out[TARGET] = fr[TARGET].resample(rule).first()
            out[ENT] = name
            out = out.reset_index().rename(columns={out.index.name or "index": timestamp})
            info[str(name)]["resampled_points"] = int(len(out))
            info[str(name)]["inserted_points"] = int(out[INS].sum())
            info[str(name)]["rows_merged_into_bins"] = int(len(e) - (~out[INS]).sum())
        else:
            out = e.copy()
            out[INS] = False
        blocks.append(out)
    if short:
        ids = np.concatenate([r for _, r in short])
        dropped["short_entity"] = ids
        warnings.append(f"موجودیت‌های «{'، '.join(str(n) for n, _ in short)}» کمتر از {cfg.ts_min_points} نقطه داشتند و کنار گذاشته شدند.")
    if not blocks:
        raise PreparationError(f"هیچ موجودیتی حداقل {cfg.ts_min_points} نقطه ندارد.", "TS_TOO_SHORT")
    if rule:
        steps.append(f"Resampling با قاعده‌ی «{rule}» و تجمیع «{cfg.resample_agg}»")

    # ---- مقدار گمشده (برای هر موجودیت)
    method = cfg.missing_timeseries
    filled_blocks, imputed_parts, n_filled = [], [], 0
    for out in blocks:
        had = (out[features].isna().any(axis=1) | out[INS]).to_numpy()
        if method == "drop_rows":
            drop = had
            ids = out.loc[drop, RID].to_numpy()
            if len(ids[ids >= 0]):
                dropped.setdefault("missing_values", np.array([], dtype="int64"))
                dropped["missing_values"] = np.concatenate([dropped["missing_values"], ids[ids >= 0]])
            out = out[~drop]
            had = np.zeros(len(out), dtype=bool)
        else:
            vals = out[features]
            if method == "interpolate":
                uniq_time = out[timestamp].is_unique
                tmp = vals.set_axis(pd.DatetimeIndex(out[timestamp])) if uniq_time else vals
                tmp = tmp.interpolate(method="time" if uniq_time else "linear", limit_direction="both")
                new = tmp.to_numpy()
            elif method == "ffill":
                new = vals.ffill().bfill().to_numpy()
            else:
                new = vals.fillna(vals.median()).to_numpy()
            n_filled += int(vals.isna().sum().sum())
            out = out.copy()
            out[features] = new
        filled_blocks.append(out)
        imputed_parts.append(had)
    if n_filled:
        how = {"interpolate": "درون‌یابی خطی بر حسب زمان", "ffill": "پر کردن با مقدار قبلی (و بعدی در ابتدا)",
               "median": "میانه‌ی موجودیت"}[method]
        steps.append(f"پر کردن {n_filled} مقدار گمشده/ساخته‌شده با {how}")
    elif method == "drop_rows":
        steps.append("حذف ردیف‌های دارای مقدار گمشده")

    frame = pd.concat(filled_blocks, ignore_index=True)
    imputed = np.concatenate(imputed_parts) if imputed_parts else np.zeros(0, dtype=bool)
    if frame.empty:
        raise PreparationError("بعد از حذف ردیف‌های گمشده داده‌ای نماند.", "NO_DATA_LEFT")

    # ---- مقدار باقی‌مانده (ستونی که در یک موجودیت کاملاً خالی بود)
    left = frame[features].isna()
    if left.any().any():
        for c in features:
            if left[c].any():
                med = frame[c].median()
                frame[c] = frame[c].fillna(med if np.isfinite(med) else 0.0)
        imputed = imputed | left.any(axis=1).to_numpy()
        warnings.append("بعضی ستون‌ها در یک یا چند موجودیت کاملاً خالی بودند و با میانه‌ی کل داده پر شدند.")

    # ---- کانال ثابت
    const = [c for c in features if frame[c].nunique() <= 1]
    if const:
        warnings.append(f"کانال‌های ثابت حذف شدند: {'، '.join(const)}")
        steps.append(f"حذف کانال‌های ثابت: {', '.join(const)}")
        features = [c for c in features if c not in const]
        if not features:
            raise PreparationError("همه‌ی کانال‌ها ثابت‌اند؛ داده‌ای برای تحلیل نیست.", "NO_VARIATION")

    # ---- بخش‌بندی
    sizes = [len(b) for b in filled_blocks]
    bounds = np.cumsum([0] + sizes)
    ents = frame[ENT].to_numpy()
    segments = [Segment(None if not entity else ents[bounds[i]], int(bounds[i]), int(bounds[i + 1]))
                for i in range(len(sizes)) if sizes[i] > 0]
    # ---- مقیاس‌بندی
    Xraw = frame[features].to_numpy(dtype="float64")
    sname = choose_scaler(cfg)
    X = Xraw.copy()
    if sname != "none":
        idx = [i for i, c in enumerate(features) if c not in bool_set]
        if idx:
            if cfg.ts_scale_per_entity and len(segments) > 1:
                for seg in segments:
                    X[seg.slice, idx] = make_scaler(sname).fit_transform(Xraw[seg.slice][:, idx])
            else:
                X[:, idx] = make_scaler(sname).fit_transform(Xraw[:, idx])
        steps.append(f"مقیاس‌بندی با {sname.capitalize()}Scaler" + (" (جداگانه برای هر موجودیت)" if
                     cfg.ts_scale_per_entity and len(segments) > 1 else ""))
    else:
        steps.append("بدون مقیاس‌بندی")

    uni = "تک‌متغیره" if len(features) == 1 else f"چندمتغیره ({len(features)} کانال)"
    steps.append(f"سری زمانی {uni}" + (f" با {len(segments)} موجودیت" if entity else ""))
    return TSBlock(
        raw=frame[features].reset_index(drop=True), X=X, names=list(features),
        row_ids=frame[RID].to_numpy(dtype="int64"), timestamps=frame[timestamp].to_numpy(dtype="datetime64[ns]"),
        entity_ids=(frame[ENT].to_numpy(dtype=object) if entity else None), segments=segments,
        imputed_mask=imputed, y=frame[LABEL].to_numpy(dtype=int) if has_label else None,
        target_values=frame[TARGET].to_numpy(dtype=object) if has_target else None,
        scaler_name=sname, info=info)


# ================================================================ پنجره‌بندی
@dataclass
class WindowSet:
    windows: np.ndarray            # (W, window_size, d)  (فقط‌خواندنی؛ view)
    start_pos: np.ndarray          # (W,) موقعیت اولین ردیف هر پنجره در PreparedData
    segment_index: np.ndarray      # (W,) شماره‌ی موجودیت (اندیس در prepared.segments)
    window_size: int
    step: int
    skipped_segments: List[int] = field(default_factory=list)   # موجودیت‌هایی که از پنجره کوتاه‌تر بودند

    def positions(self, i: int) -> np.ndarray:
        """موقعیت ردیف‌های PreparedData که پنجره‌ی i را می‌سازند (برای نگاشت نتیجه به row_ids)."""
        return np.arange(self.start_pos[i], self.start_pos[i] + self.window_size)


def make_windows(prepared: PreparedData, window_size: int, step: int = 1, source: str = "X",
                 max_bytes: float = 500e6) -> WindowSet:
    """
    پنجره‌های لغزان روی هر موجودیت (هیچ پنجره‌ای از مرز دو موجودیت عبور نمی‌کند).
    source: "X" (مقیاس‌بندی‌شده) یا "X_raw".
    برای روش‌های Subsequence (Matrix Profile ، Window-Based) و نگاشت پنجره به ردیف‌های اصلی از positions() و
    prepared.row_ids استفاده کنید.
    """
    if prepared.kind != "timeseries":
        raise PreparationError("پنجره‌بندی فقط برای داده‌ی سری زمانی است.", "NOT_TIMESERIES")
    if window_size < 2 or step < 1:
        raise PreparationError("window_size باید ≥ 2 و step باید ≥ 1 باشد.", "BAD_WINDOW")
    arr = prepared.X if source == "X" else prepared.X_raw.to_numpy(dtype="float64")
    segs = prepared.segments or [Segment(None, 0, len(arr))]
    wins, starts, sidx, skipped = [], [], [], []
    total = 0
    for si, seg in enumerate(segs):
        n = len(seg)
        if n < window_size:
            skipped.append(si)
            continue
        total += ((n - window_size) // step + 1) * window_size * arr.shape[1] * 8
        if total > max_bytes:
            raise PreparationError(f"پنجره‌ها بیش از {max_bytes / 1e6:.0f} مگابایت حافظه می‌خواهند؛ window_size کوچک‌تر یا step "
                                   "بزرگ‌تر انتخاب کنید.", "WINDOWS_TOO_LARGE")
        v = np.lib.stride_tricks.sliding_window_view(arr[seg.slice], window_size, axis=0)   # (n-w+1, d, w)
        v = np.transpose(v, (0, 2, 1))[::step]
        wins.append(v)
        starts.append(seg.start + np.arange(0, n - window_size + 1, step))
        sidx.append(np.full(len(v), si))
    if not wins:
        raise PreparationError(f"هیچ موجودیتی حداقل {window_size} نقطه ندارد.", "WINDOW_LARGER_THAN_SERIES")
    return WindowSet(windows=np.concatenate(wins), start_pos=np.concatenate(starts),
                     segment_index=np.concatenate(sidx), window_size=window_size, step=step,
                     skipped_segments=skipped)
