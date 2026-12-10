# راهنمای نفر دوم — از «داده‌ی آماده‌شده» تا Detection Engine

بخش نفر اول (Data Engineering & Preprocessing) کامل است. این راهنما می‌گوید خروجی او دقیقاً چیست، چطور
در الگوریتم‌هایت استفاده‌اش کنی و چه چیزهایی را نباید تغییر بدهی. اول بخش‌های ۱ تا ۴ را بخوان.

## ۱. شروع سریع

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m unittest discover -s tests          # باید «OK» ببینی (۱۱۵ تست)
python scripts/demo.py                        # اجرای کل مسیر روی ۵ دیتاست نمونه
```

اگر تست‌ها روی کامپیوتر تو شکست خوردند، قبل از هر کاری به نفر اول خبر بده (احتمالاً اختلاف نسخه‌ی pandas؛ بخش ۹).

```python
from anomalyinsight.pipeline import quick_prepare      # مسیر خودکار: بارگذاری ← شناخت ← نقش‌ها ← آماده‌سازی
load, profile, roles, prepared = quick_prepare("data/sample/numeric_sensors.csv", algorithm="isolation_forest")

prepared.kind          # 'numeric'
prepared.X             # (1000, 5) آماده‌ی sklearn / PyOD
prepared.y_true        # برچسب واقعی ناهنجاری (۰/۱) برای ارزیابی
prepared.row_ids       # شماره‌ی ردیف اصلی فایل برای هر ردیف X
```

## ۲. دیتاست‌های آزمایشی (`data/sample/`)

همه‌ی دیتاست‌های تمیز ستون `is_anomaly` دارند (۱ = ناهنجار)، پس می‌توانی Precision/Recall/F1/AUC را همین حالا بسنجی.
شرح نقش‌ها و ستون‌ها در `data/sample/manifest.json` است.

| فایل | kind | ناهنجاری‌ها |
|---|---|---|
| `numeric_sensors.csv` | numeric | ۳٪ ناهنجاری سراسری (انحراف ۶ تا ۱۰ برابر از ۱ تا ۳ ویژگی)؛ ۲٪ مقدار گمشده |
| `categorical_transactions.csv` | categorical | مقدار نادر (شهر `Zanjan`) و ترکیب نادر (`Monitor` + `cash`) |
| `mixed_customers.xlsx` | mixed | درآمد غیرعادی برای پلن ارزان؛ ترکیب غیرعادی سن/پلن/تماس |
| `ts_univariate.csv` | timeseries | سه نوع: `point` ، `contextual` ، `collective` (ستون `anomaly_type`) |
| `ts_multivariate_devices.csv` | timeseries | ۳ دستگاه × ۳ کانال؛ شکاف زمانی، Timestamp تکراری، مقدار گمشده، ردیف‌های بُرخورده |

این داده‌ها **مصنوعی‌اند**؛ برای تست و توسعه‌اند، نه برای نتیجه‌گیری علمی. فایل‌های `messy_*` برای تست Loader هستند.
هر زمان داده‌ی جدید لازم شد: `python scripts/make_sample_data.py --seed 5`.

## ۳. خروجی: `PreparedData`

نکته‌ی اصلی: **همه‌ی آرایه‌ها و جدول‌ها «موقعیتی هم‌ردیف‌اند»**؛ ردیف `i` در `X` ، `X_raw` ، `timestamps` ،
`y_true` ، `imputed_mask` و ... همان یک نمونه است، و `row_ids[i]` شماره‌ی آن ردیف در فایل اصلی (۰ = اولین ردیف داده).

| فیلد | شکل / نوع | معنی |
|---|---|---|
| `kind` | str | `numeric` / `categorical` / `mixed` / `timeseries` |
| `X` | `(n, d)` float64 | ماتریس آماده‌ی الگوریتم؛ بدون NaN/inf |
| `X_raw` | DataFrame با `n` ردیف | ویژگی‌های اصلی بعد از پاک‌سازی، **قبل** از مقیاس‌بندی/کدگذاری |
| `row_ids` | `(n,)` int | شماره‌ی ردیف اصلی؛ `-1` = ردیفِ ساخته‌شده توسط Resampling |
| `feature_names` / `raw_feature_names` | list | نام ستون‌های `X` / `X_raw` |
| `y_true` | `(n,)` 0/1 یا None | ۱ = ناهنجار. فقط برای **ارزیابی**؛ هرگز وارد مدل نمی‌شود |
| `target_values` | `(n,)` یا None | مقدار خام ستون هدف (برای نمایش) |
| `imputed_mask` | `(n,)` bool | ردیفی که حداقل یک مقدارش پر یا ساخته شده (نتیجه‌ی آن‌ها کم‌اعتمادتر است) |
| `distance_matrix` | `(n, n)` float32 یا None | فقط داده‌ی ترکیبی (Gower) |
| `timestamps` | `(n,)` datetime64 | فقط سری زمانی |
| `entity_ids` | `(n,)` یا None | فقط سری زمانیِ چندموجودیتی |
| `segments` | list of `Segment(entity_id, start, stop)` | سری زمانی: بازه‌ی پیوسته‌ی هر موجودیت (`stop` انحصاری) |
| `steps` | list[str] | شرح پیش‌پردازش (نفر سوم مستقیم در گزارش می‌آورد) |
| `warnings` | list[str] | هشدارهای کیفیت داده |
| `meta` | dict | جزئیات (پایین) |

### فیلدهای `meta`

| کلید | محتوا |
|---|---|
| `dropped_rows` | `{دلیل: آرایه‌ی row_id حذف‌شده‌ها}` — `duplicate` ، `all_features_missing` ، `invalid_timestamp` ، `duplicate_timestamp` ، `short_entity` ، `sampled_out` ، ... |
| `scaler` | `robust` / `standard` / `minmax` / `none` |
| `rare_values` ، `rare_combinations` | (دسته‌ای/ترکیبی) DataFrame مقدارها و ترکیب‌های نادر |
| `encoding` | (دسته‌ای/ترکیبی) روش کدگذاری هر ستون |
| `distance_skipped_reason` | اگر ماتریس Gower به‌خاطر اندازه ساخته نشد |
| `ts_info` | (سری زمانی) برای هر موجودیت: فاصله‌ی معمول، تعداد شکاف، منظم بودن، ... |
| `config` ، `roles` ، `algorithm` | تنظیماتی که اجرا شد |

### هر kind چه می‌دهد

| kind | `X` | `X_raw` | موارد دیگر |
|---|---|---|---|
| numeric | عددی مقیاس‌بندی‌شده (+ Boolean به‌صورت 0/1) | عددی پاک‌شده | — |
| categorical | One-Hot یا فراوانی‌کدگذاری‌شده | مقدارهای دسته‌ای **نرمال‌شده** (رشته) | `rare_values` ، `rare_combinations` |
| mixed | عددی مقیاس‌بندی‌شده + دسته‌ای کدگذاری‌شده | ابتدا ستون‌های عددی، سپس دسته‌ای | `distance_matrix` |
| timeseries | کانال‌ها، مرتب بر اساس (موجودیت، زمان)، مقیاس‌بندی جدا برای هر موجودیت | همان، بدون مقیاس‌بندی | `timestamps` ، `entity_ids` ، `segments` ، `imputed_mask` |

## ۴. نگاشت نتیجه‌ی الگوریتم به رکورد اصلی

الگوریتم تو برای هر ردیف `X` امتیاز می‌دهد. برای برگرداندن نتیجه به نفر سوم:

```python
scores = detector.decision_scores(prepared.X)            # (n,)
top = np.argsort(-scores)[:20]
original_rows = prepared.original_rows(df, positions=top)    # ردیف‌های اصلی فایل (ردیف‌های -1 حذف می‌شوند)
prepared.row_ids[top]                                    # شماره‌ی ردیف‌های اصلی
prepared.timestamps[top]                                 # (سری زمانی) زمان هر نقطه
```

پیشنهاد برای `DetectionResult` (تصمیمش با توست): `row_ids` ، `scores` (جهت یکسان: بزرگ‌تر = ناهنجارتر) ،
`labels` ، `algorithm` ، `params` ، `runtime` و برای سری زمانی `timestamps` ، `entity_ids` و `anomaly_type`.
چون `row_ids` همیشه همراه نتیجه است، نفر سوم می‌تواند رکورد اصلی را نشان بدهد.

## ۵. کدام نمایش برای کدام الگوریتم؟ (پیشنهاد؛ تصمیم با توست)

| الگوریتم | ورودی پیشنهادی |
|---|---|
| Z-Score ، IQR ، MAD ، Hampel | `X_raw` (به مقیاس حساس نیستند؛ `X` هم نتیجه‌ی یکسان می‌دهد) |
| Isolation Forest ، ECOD ، COPOD | `prepare(..., algorithm="isolation_forest")` → `X` بدون مقیاس‌بندی |
| LOF ، DBSCAN ، kNN (عددی) | `X` (Robust) |
| LOF/DBSCAN روی داده‌ی ترکیبی | `distance_matrix` با `metric="precomputed"` (اگر `None` بود، دلیلش در `meta`) |
| مبتنی بر فراوانی (دسته‌ای) | `X_raw` + `meta["rare_values"]` / `meta["rare_combinations"]` |
| سری زمانی (Rolling Median ، Hampel ، Residual) | `X_raw` یا `X` برای هر `segment` جدا |
| تجزیه‌ی فصلی | نیاز به فاصله‌ی زمانی منظم دارد: `PreprocessConfig(resample_rule="1h")` |
| Matrix Profile / روش‌های پنجره‌ای | `make_windows(prepared, window_size, step)` |

مقیاس‌بندی خودکار از `algorithm` انتخاب می‌شود (جدول `config.SCALER_BY_ALGORITHM`). الگوریتمی که در جدول نیست
Robust می‌گیرد. برای افزودن الگوریتم، بدون ویرایش فایل:

```python
from anomalyinsight import config
config.SCALER_BY_ALGORITHM["my_detector"] = "standard"
```

اگر چند الگوریتم را روی یک دیتاست مقایسه می‌کنی، برای هر کدام `prepare(df, roles, algorithm=...)` را جدا صدا بزن
(ماتریس Gower را فقط وقتی لازم داری بساز: `PreprocessConfig(compute_distance=False)`).

### سری زمانی و پنجره‌ها

```python
from anomalyinsight.timeseries import make_windows
ws = make_windows(prepared, window_size=50, step=5)       # ws.windows: (W, 50, d)
ws.positions(i)                                           # موقعیت ردیف‌های PreparedData برای پنجره‌ی i
prepared.row_ids[ws.positions(i)]                         # ردیف‌های اصلی همان پنجره
```

هیچ پنجره‌ای از مرز دو موجودیت رد نمی‌شود. موجودیت کوتاه‌تر از پنجره در `ws.skipped_segments` می‌آید.
برای اینکه نقطه‌ی ناهنجار را روی نمودار نشان بدهی: `prepared.timestamps[pos]` و `prepared.segments[k].entity_id`.

## ۶. تنظیمات (`PreprocessConfig`)

همه‌ی انتخاب‌ها در یک شیء‌اند و مقدار نامعتبر همان لحظه `ValueError` می‌دهد (غلط املایی بی‌صدا رد نمی‌شود).

| گروه | تنظیم | پیش‌فرض |
|---|---|---|
| عمومی | `duplicates` (`keep`/`drop`) ، `max_rows` ، `random_state` | `keep` ، None ، 0 |
| عددی | `missing_numeric` (`median`/`mean`/`zero`/`constant`/`drop_rows`) ، `invalid_values` ، `scaler` (`auto`/`standard`/`minmax`/`robust`/`none`) ، `add_missing_indicator` | `median` ، () ، `auto` ، False |
| دسته‌ای | `missing_categorical` ، `categorical_encoding` (`auto`/`onehot`/`frequency`) ، `max_onehot_cardinality` ، `rare_threshold` ، `normalize_text` ، `lowercase` | `category` ، `auto` ، 20 ، 0.01 ، True ، True |
| ترکیبی | `compute_distance` ، `gower_max_rows` ، `gower_numeric_norm` | True ، 5000 ، `range` |
| سری زمانی | `missing_timeseries` ، `duplicate_timestamps` ، `resample_rule` ، `resample_agg` ، `ts_scale_per_entity` ، `ts_min_points` ، `dayfirst` | `interpolate` ، `mean` ، None ، `mean` ، True ، 10 ، False |

## ۷. تصمیم‌های طراحی که باید بدانی

- **ستون «تقریباً ثابت» حذف نمی‌شود** (فقط هشدار)؛ مقدارهای نادرش خودشان ناهنجاری‌اند. فقط ستونِ دقیقاً ثابت حذف می‌شود.
- **مقیاس‌بندی پیش‌فرض Robust است** (میانه/IQR)؛ میانگین و انحراف معیار خودشان تحت تأثیر ناهنجاری‌اند.
- **مقدارهای نادر دسته‌ای در `X_raw` گروه‌بندی نمی‌شوند.** گروه‌بندی (`__OTHER__`) فقط در One-Hot و فقط برای محدود کردن ابعاد است.
- **نرمال‌سازی متن:** «شيراز» و «شیراز» (ي عربی / ی فارسی) یکی می‌شوند، وگرنه یکی کمیاب و ناهنجار به نظر می‌آمد. ارقام فارسی و عربی به انگلیسی تبدیل می‌شوند و `-` ، `N/A` ، `null` و مشابه‌ها «گمشده» حساب می‌شوند.
- **شناسه و برچسب هرگز وارد مدل نمی‌شوند.** ستونی که نامش شبیه برچسب است (`is_anomaly` ، `anomaly_type` ، `churn` ، `fraud_score` ، ...) به‌طور پیش‌فرض «حذف‌شده» پیشنهاد می‌شود (تست خودکار: عوض کردن ستون هدف و شناسه، `X` را تغییر نمی‌دهد).
- **ترتیب ردیف‌های فایل روی `X` اثر ندارد** (تست خودکار)؛ Timestamp های تکراری با «کمترین شماره‌ی ردیف اصلی» به‌عنوان اولین حساب می‌شوند.
- **Resampling** فقط وقتی انجام می‌شود که `resample_rule` بدهی. ردیف‌های ساخته‌شده `row_ids=-1` و `imputed_mask=True` دارند.
- **ماتریس Gower** `n×n` حافظه می‌خواهد (۵۰۰۰ ردیف ≈ ۱۰۰ مگابایت). بالاتر از `gower_max_rows` ساخته نمی‌شود و دلیلش در `meta` و `warnings` است.
- **بخش کیفیت داده** (`prepared.warnings` و `steps`) برای نمایش در داشبورد و گزارش نهایی آماده است.

## ۸. چه چیزی را تغییر نده / اجرا نکن

| | |
|---|---|
| فایل‌های `src/anomalyinsight/*.py` | تغییر نده. اگر لازم داری، به نفر اول بگو تا هر دو نسخه یکی بماند (در پروژه‌ی قبلی هم همین قاعده را داشتیم). |
| `tests/` | بعد از هر تغییر در کد خودت دوباره اجرا کن؛ باید همچنان `OK` باشد. |
| `data/sample/` | فایل‌ها را دستی ویرایش نکن؛ با `make_sample_data.py` بساز. |
| کد خودت | در فایل‌های **جدید** بنویس (مثلاً `src/anomalyinsight/detectors/`) تا بعداً تداخل پیش نیاید. |

## ۹. محدودیت‌های شناخته‌شده (صادقانه)

- **نسخه‌ها:** کد با Python 3.12 ، pandas 3.0 ، numpy 2.5 و scikit-learn 1.9 تست شده است. `pyproject.toml` حداقل pandas 2.0 را اعلام می‌کند ولی روی pandas 2.x اجرا **نشده**. اگر پایتون پایین‌تر از 3.11 داری، pandas 2.x نصب می‌شود؛ حتماً تست‌ها را اجرا کن.
- **PyOD ، sktime و statsmodels** در محیط ساخت نصب نبودند؛ سازگاری `X` با آن‌ها (شکل و نوع) را روی کاغذ می‌گویم ولی اجرا نکرده‌ام. `X` یک `ndarray` float64 بدون NaN است و همین باید کافی باشد.
- **فایل `.xls` قدیمی** به بسته‌ی `xlrd` نیاز دارد و تست نشده (`.xlsx` تست شده است).
- **شیء آپلود Streamlit** واقعی در محیط ساخت نبود؛ `load_file` با شیء مشابه (`BytesIO` با `.name`) تست شده است.
- **تاریخ شمسی** به میلادی تبدیل نمی‌شود؛ ترتیب حفظ می‌شود ولی فاصله‌ها تقریبی‌اند (هشدار داده می‌شود).
- **ستون دسته‌ای در سری زمانی** پشتیبانی نمی‌شود (کنار گذاشته می‌شود).
- **ستون متن آزاد** (عنوان، توضیح) تحلیل نمی‌شود و «حذف‌شده» پیشنهاد می‌شود.
- پیشنهاد خودکار «این داده سری زمانی است» حدس است (نام ستون یا مرتب بودن). رابط کاربری باید به کاربر اجازه‌ی تأیید/تغییر بدهد (`suggest_roles(df, assume_timeseries=True/False)`).

## ۱۰. مشکلات رایج

| خطا | علت و راه‌حل |
|---|---|
| `No module named 'anomalyinsight'` | venv فعال نیست یا `pip install -e .` از ریشه‌ی پروژه زده نشده. |
| `RoleError` با `NO_FEATURES` | همه‌ی ستون‌ها نقش دیگری گرفته‌اند یا قابل‌تحلیل نیستند. `roles.reasons` را ببین. |
| `PreparationError` با `TS_TOO_SHORT` | هر موجودیت کمتر از `ts_min_points` نقطه دارد. |
| `distance_matrix is None` برای mixed | `meta["distance_skipped_reason"]` را ببین (بیشتر از `gower_max_rows` ردیف). |
| همه‌ی `y_true` صفر است | `roles.anomaly_value` را بررسی کن (مثلاً `"yes"` یا `"anomaly"`). |
| کند است | `max_rows` (نمونه‌گیری) یا `compute_distance=False`. روی ۱ میلیون ردیف آماده‌سازی چند ثانیه است. |

---

# برای نفر سوم (داشبورد): توابعی که صدا می‌زنی

```python
from anomalyinsight.loader import load_file, list_sheets
from anomalyinsight.profiler import profile_dataframe
from anomalyinsight.roles import suggest_roles, resolve_roles
from anomalyinsight.pipeline import prepare
from anomalyinsight.config import PreprocessConfig
from anomalyinsight.errors import AnomalyInsightError
```

| مرحله‌ی داشبورد | تابع | چه چیزی نشان بدهی |
|---|---|---|
| Upload | `load_file(uploaded_file)` (شیء Streamlit را مستقیم می‌گیرد) | `res.df.head()` ، `res.warnings` ، `res.meta` |
| انتخاب شیت Excel | `list_sheets(uploaded_file)` ، سپس `load_file(..., sheet=name)` | لیست شیت‌ها |
| Profiling | `prof = profile_dataframe(res.df)` | `prof.to_frame()` ، `prof.warnings` ، `prof.n_rows` ، `prof.type_counts` ، `prof.columns[c].stats` / `.top_values` |
| نقش ستون‌ها | `roles = suggest_roles(res.df, prof)` | فرم ویرایش؛ دلیل هر پیشنهاد: `roles.reasons[c]` |
| اصلاح نوع ستون | `roles.dtypes["col"] = "categorical"` | |
| اعتبارسنجی فرم | `roles2, issues = resolve_roles(res.df, roles)` | `issues` (سطح `error`/`warning` و پیام فارسی) |
| آماده‌سازی | `prepare(res.df, roles, PreprocessConfig(...), algorithm=...)` | `prep.steps` ، `prep.warnings` ، `prep.summary()` |
| ذخیره در Session State | `roles.to_dict()` / `ColumnRoles.from_dict(d)` | |

- **همه‌ی خطاها** `AnomalyInsightError` هستند و `.user_message` (فارسی، قابل‌نمایش) و `.code` (پایدار) دارند. `st.error(e.user_message)`.
- شیء آپلود Streamlit هر بار دوباره خوانده می‌شود (اشاره‌گر فایل خودکار به ابتدا می‌رود).
- `PreprocessConfig` را از فرم بساز و اگر مقدار نامعتبر بدهی `ValueError` می‌گیری.
- حذف‌شده‌ها: `prep.meta["dropped_rows"]` (چه ردیف‌هایی و چرا)، برای نمایش «چند ردیف کنار گذاشته شد».
