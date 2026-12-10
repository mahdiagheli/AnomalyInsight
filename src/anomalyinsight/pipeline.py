"""
تابع اصلی نفر اول: `prepare(df, roles, config, algorithm)` ← `PreparedData`.

    from anomalyinsight.loader import load_file
    from anomalyinsight.profiler import profile_dataframe
    from anomalyinsight.roles import suggest_roles
    from anomalyinsight.pipeline import prepare

    res = load_file("data.csv")
    roles = suggest_roles(res.df)            # کاربر می‌تواند عوضش کند
    prepared = prepare(res.df, roles, algorithm="isolation_forest")

نوع داده (kind) از روی نقش‌ها تعیین می‌شود:
    timestamp تعیین شده            -> timeseries
    عددی + دسته‌ای                 -> mixed
    فقط عددی (+Boolean)            -> numeric
    فقط دسته‌ای/Boolean            -> categorical
"""
from __future__ import annotations

from dataclasses import asdict, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as C
from .categorical import (coerce_categorical_columns, encode_categorical, fill_missing_categorical,
                          find_rare_combinations, find_rare_values)
from .config import PreprocessConfig
from .contracts import ColumnRoles, LoadResult, PreparedData
from .errors import PreparationError, RoleError
from .mixed import estimate_distance_memory_mb, gower_distance
from .numeric import (coerce_boolean_columns, coerce_numeric_columns, prepare_numeric_block)
from .profiler import profile_dataframe
from .roles import labels_to_binary, resolve_roles, suggest_roles
from .textnorm import coerce_datetime
from .timeseries import ENT, LABEL, TARGET, prepare_timeseries


def decide_kind(roles: ColumnRoles) -> str:
    if roles.timestamp:
        return C.K_TIMESERIES
    types = [roles.dtypes.get(c) for c in roles.features]
    has_num = any(t == C.T_NUMERIC for t in types)
    has_cat = any(t == C.T_CATEGORICAL for t in types)
    if has_num and has_cat:
        return C.K_MIXED
    return C.K_NUMERIC if has_num else C.K_CATEGORICAL


def _record(dropped: Dict[str, np.ndarray], reason: str, ids: np.ndarray):
    if len(ids):
        prev = dropped.get(reason)
        dropped[reason] = ids if prev is None else np.concatenate([prev, ids])


def prepare(df: pd.DataFrame, roles: ColumnRoles, config: Optional[PreprocessConfig] = None,
            algorithm: Optional[str] = None) -> PreparedData:
    """
    داده را برای Detection Engine آماده می‌کند.

    algorithm: نام الگوریتم (مثلاً "isolation_forest" ، "lof") برای انتخاب خودکار مقیاس‌بندی؛ اختیاری.
    خطاها: RoleError (نقش‌های نامعتبر) و PreparationError (آماده‌سازی ممکن نیست)؛ هر دو user_message فارسی و code دارند.
    """
    cfg = replace(config) if config is not None else PreprocessConfig()
    if algorithm is not None:
        cfg.algorithm = algorithm
    cfg.validate()

    roles, issues = resolve_roles(df, roles)
    errs = [i for i in issues if i.level == "error"]
    if errs:
        raise RoleError(errs[0].message, errs[0].code, {"issues": [(i.level, i.code, i.message) for i in issues]})
    warnings: List[str] = [i.message for i in issues if i.level == "warning"]
    steps: List[str] = []
    dropped: Dict[str, np.ndarray] = {}
    kind = decide_kind(roles)

    feats = list(roles.features)
    num_cols = [c for c in feats if roles.dtypes[c] == C.T_NUMERIC]
    bool_cols = [c for c in feats if roles.dtypes[c] == C.T_BOOLEAN]
    cat_cols = [c for c in feats if roles.dtypes[c] == C.T_CATEGORICAL]
    n_input = len(df)

    # ------------------------------------------------ تبدیل نوع ستون‌ها
    parts = []
    if num_cols:
        parts.append(coerce_numeric_columns(df, num_cols, cfg, warnings))
    if bool_cols:
        parts.append(coerce_boolean_columns(df, bool_cols, warnings))
    if cat_cols:
        parts.append(coerce_categorical_columns(df, cat_cols, cfg))
    feat_df = pd.concat(parts, axis=1)[feats]
    if cfg.normalize_text and cat_cols:
        steps.append("نرمال‌سازی متن دسته‌ای (ي→ی ، ك→ک ، ارقام فارسی→انگلیسی ، فاصله‌ها" +
                     (" ، حروف کوچک" if cfg.lowercase else "") + ") و تبدیل نشانه‌های گمشدگی ('-' ، 'N/A' ، ...) به گمشده")

    # ------------------------------------------------ برچسب و هدف
    y_full = tgt_full = None
    if roles.target:
        tgt_full = df[roles.target]
        if roles.target_kind == "anomaly_label":
            n_na = int(tgt_full.isna().sum())
            if n_na:
                warnings.append(f"{n_na} ردیف برچسب ناهنجاری ندارد و «عادی» (0) حساب شد.")
            y_full = pd.Series(labels_to_binary(tgt_full, roles.anomaly_value), index=df.index)

    # ================================================= سری زمانی
    if kind == C.K_TIMESERIES:
        ts_feats = [c for c in feats if c in num_cols + bool_cols]
        ts, failed, notes = coerce_datetime(df[roles.timestamp], cfg.dayfirst)
        warnings.extend(notes)
        ts_df = feat_df[ts_feats].copy()
        ts_df[roles.timestamp] = ts
        if roles.entity_id:
            ts_df[roles.entity_id] = df[roles.entity_id]
        if y_full is not None:
            ts_df[LABEL] = y_full
        if tgt_full is not None:
            ts_df[TARGET] = tgt_full
        blk = prepare_timeseries(ts_df, ts_feats, bool_cols, roles.timestamp, roles.entity_id, cfg, steps, warnings,
                                 dropped)
        X, names, X_raw = blk.X, blk.names, blk.raw
        prepared = PreparedData(
            kind=kind, X=X, X_raw=X_raw, row_ids=blk.row_ids, feature_names=names, raw_feature_names=list(X_raw.columns),
            timestamps=blk.timestamps, entity_ids=blk.entity_ids, segments=blk.segments, imputed_mask=blk.imputed_mask,
            y_true=blk.y, target_values=blk.target_values,
            steps=steps, warnings=warnings,
            meta={"ts_info": blk.info, "scaler": blk.scaler_name, "multivariate": len(X_raw.columns) > 1})
        return _finish(prepared, roles, cfg, dropped, n_input, kind)

    # ================================================= جدولی (numeric / categorical / mixed)
    n_all_missing = 0
    if cfg.drop_all_missing_rows:
        all_na = feat_df.isna().all(axis=1)
        if all_na.any():
            n_all_missing = int(all_na.sum())
            _record(dropped, "all_features_missing", feat_df.index[all_na].to_numpy())
            warnings.append(f"{n_all_missing} ردیف که همه‌ی ویژگی‌هایش خالی بود حذف شد.")
            feat_df = feat_df[~all_na]

    if cfg.duplicates == "drop":
        dup = feat_df.duplicated(keep="first")
        if dup.any():
            _record(dropped, "duplicate", feat_df.index[dup].to_numpy())
            steps.append(f"حذف {int(dup.sum())} رکورد تکراری (روی ستون‌های ویژگی؛ اولین نگه داشته شد)")
            feat_df = feat_df[~dup]

    if cfg.missing_numeric == "drop_rows" and (num_cols or bool_cols):
        bad = feat_df[num_cols + bool_cols].isna().any(axis=1)
        if bad.any():
            _record(dropped, "missing_numeric", feat_df.index[bad].to_numpy())
            steps.append(f"حذف {int(bad.sum())} ردیف دارای مقدار گمشده‌ی عددی")
            feat_df = feat_df[~bad]
    if cfg.missing_categorical == "drop_rows" and cat_cols:
        bad = feat_df[cat_cols].isna().any(axis=1)
        if bad.any():
            _record(dropped, "missing_categorical", feat_df.index[bad].to_numpy())
            steps.append(f"حذف {int(bad.sum())} ردیف دارای مقدار گمشده‌ی دسته‌ای")
            feat_df = feat_df[~bad]

    if cfg.max_rows and len(feat_df) > cfg.max_rows:
        rng = np.random.default_rng(cfg.random_state)
        keep = np.sort(rng.choice(len(feat_df), cfg.max_rows, replace=False))
        out_mask = np.ones(len(feat_df), dtype=bool)
        out_mask[keep] = False
        _record(dropped, "sampled_out", feat_df.index[out_mask].to_numpy())
        steps.append(f"نمونه‌گیری تصادفی {cfg.max_rows} ردیف از {len(feat_df)} ردیف (seed={cfg.random_state})")
        feat_df = feat_df.iloc[keep]

    if len(feat_df) < 2:
        raise PreparationError("بعد از پاک‌سازی کمتر از ۲ ردیف باقی ماند؛ تحلیل ممکن نیست.", "TOO_FEW_ROWS")
    row_ids = feat_df.index.to_numpy(dtype="int64")
    n = len(feat_df)
    meta: dict = {"scaler": None}
    imputed = np.zeros(n, dtype=bool)
    distance = None

    nb = None
    if num_cols or bool_cols:
        if kind == C.K_CATEGORICAL:                          # Boolean در داده‌ی دسته‌ای = دسته‌ی «0»/«1»
            nb = None
        else:
            nb = prepare_numeric_block(feat_df[num_cols + bool_cols], bool_cols, cfg, steps, warnings)
            imputed |= nb.imputed_mask
            meta["scaler"], meta["fill_values"] = nb.scaler_name, nb.fill_values
            if nb.X.shape[1] == 0:
                raise PreparationError("همه‌ی ستون‌های عددی ثابت‌اند؛ داده‌ای برای تحلیل نیست.", "NO_VARIATION")

    enc = filled = None
    use_cat = cat_cols + (bool_cols if kind == C.K_CATEGORICAL else [])
    if use_cat:
        cat_df = feat_df[use_cat].copy()
        for b in (bool_cols if kind == C.K_CATEGORICAL else []):
            cat_df[b] = feat_df[b].map({0.0: "0", 1.0: "1"})
        filled, cmask, n_fill = fill_missing_categorical(cat_df, cfg)
        filled = filled.reset_index(drop=True)          # هم‌تراز با nb.raw و X (موقعیتی، نه با شماره‌ی ردیف اصلی)
        imputed |= cmask
        if n_fill:
            how = "دسته‌ی «__MISSING__»" if cfg.missing_categorical == "category" else "پرتکرارترین مقدار"
            steps.append(f"پر کردن {n_fill} مقدار گمشده‌ی دسته‌ای با {how}")
        const = [c for c in filled.columns if filled[c].nunique() <= 1]
        if const:
            warnings.append(f"ستون‌های دسته‌ای ثابت حذف شدند: {'، '.join(const)}")
            steps.append(f"حذف ستون‌های دسته‌ای ثابت: {', '.join(const)}")
            filled = filled.drop(columns=const)
        if filled.shape[1]:
            enc = encode_categorical(filled, cfg, steps, warnings)
            meta["encoding"] = enc.info
            meta["rare_values"] = find_rare_values(filled, cfg.rare_threshold)
            meta["rare_combinations"] = find_rare_combinations(filled)
            steps.append(f"شناسایی مقدارهای نادر (فراوانی < {cfg.rare_threshold:.0%}) و ترکیب‌های دسته‌ای کم‌تکرار (گزارش در meta)")
        elif nb is None:
            raise PreparationError("همه‌ی ستون‌های دسته‌ای ثابت‌اند؛ داده‌ای برای تحلیل نیست.", "NO_VARIATION")
        else:
            filled = None

    # ---- X و X_raw
    xs, names, raws = [], [], []
    if nb is not None:
        xs.append(nb.X); names += nb.names; raws.append(nb.raw)
    if enc is not None:
        xs.append(enc.X); names += enc.names; raws.append(filled)
    X = np.hstack(xs)
    X_raw = pd.concat(raws, axis=1)

    # ---- فاصله‌ی Gower برای داده‌ی ترکیبی
    if kind == C.K_MIXED and cfg.compute_distance:
        if n > cfg.gower_max_rows:
            meta["distance_skipped_reason"] = (f"{n} ردیف از سقف {cfg.gower_max_rows} بیشتر است "
                                               f"(حدود {estimate_distance_memory_mb(n):.0f} مگابایت)")
            warnings.append("ماتریس فاصله‌ی Gower ساخته نشد: " + meta["distance_skipped_reason"] +
                            ". برای الگوریتم‌های مبتنی بر فاصله max_rows را کم کنید.")
        else:
            gnum = nb.raw[[c for c in nb.raw_names if c in num_cols]] if nb is not None else None
            gcat = pd.concat([filled] + ([nb.raw[[c for c in nb.raw_names if c in bool_cols]].astype(int).astype(str)]
                                         if bool_cols and nb is not None else []), axis=1) if filled is not None else \
                (nb.raw[[c for c in nb.raw_names if c in bool_cols]].astype(int).astype(str) if bool_cols and nb is not None else None)
            distance = gower_distance(gnum, gcat, cfg.gower_numeric_norm)
            steps.append(f"محاسبه‌ی ماتریس فاصله‌ی Gower ({n}×{n}) برای الگوریتم‌های مبتنی بر فاصله")

    y = y_full.loc[feat_df.index].to_numpy(dtype=int) if y_full is not None else None
    tv = tgt_full.loc[feat_df.index].to_numpy(dtype=object) if tgt_full is not None else None
    prepared = PreparedData(
        kind=kind, X=X, X_raw=X_raw, row_ids=row_ids, feature_names=names, raw_feature_names=list(X_raw.columns),
        distance_matrix=distance, imputed_mask=imputed, y_true=y, target_values=tv, steps=steps, warnings=warnings,
        meta=meta)
    return _finish(prepared, roles, cfg, dropped, n_input, kind)


def _finish(prepared: PreparedData, roles: ColumnRoles, cfg: PreprocessConfig, dropped: dict, n_input: int,
            kind: str) -> PreparedData:
    prepared.meta.update(dropped_rows=dropped, n_rows_input=n_input, roles=roles.to_dict(), config=asdict(cfg),
                         algorithm=cfg.algorithm)
    prepared.steps.insert(0, f"نوع داده: {kind} ؛ {len(roles.features)} ویژگی ورودی از {n_input} ردیف")
    if prepared.y_true is not None and prepared.y_true.sum() == 0:
        prepared.warnings.append("در برچسب ناهنجاری هیچ نمونه‌ی ناهنجاری باقی نماند؛ ارزیابی Precision/Recall ممکن نیست.")
    return prepared.validate()


def quick_prepare(source, algorithm: Optional[str] = None, config: Optional[PreprocessConfig] = None,
                  assume_timeseries: Optional[bool] = None):
    """
    مسیر خودکار کامل (برای دمو و تست): بارگذاری ← شناخت ← پیشنهاد نقش ← آماده‌سازی.
    خروجی: (LoadResult یا None، DatasetProfile، ColumnRoles، PreparedData)
    """
    load = source if isinstance(source, LoadResult) else None
    if isinstance(source, pd.DataFrame):
        df = source
    else:
        from .loader import load_file
        load = load or load_file(source)
        df = load.df
    prof = profile_dataframe(df)
    roles = suggest_roles(df, prof, assume_timeseries)
    return load, prof, roles, prepare(df, roles, config, algorithm)
