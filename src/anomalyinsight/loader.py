"""
Data Loader: دریافت و اعتبارسنجی CSV و Excel.

    from anomalyinsight.loader import load_file
    res = load_file("data.csv")                        # مسیر
    res = load_file(uploaded_file)                     # شیء آپلود Streamlit (دارای .name و .read())
    res = load_file(bytes_data, filename="data.xlsx")  # بایت خام
    res.df, res.warnings, res.meta

قرارداد: index برابر `row_id` است؛ شماره‌ی ردیف داده در فایل (۰ = اولین ردیف بعد از هدر). این شماره
در همه‌ی مراحل بعدی نگه داشته می‌شود تا نتیجه‌ی الگوریتم به رکورد اصلی برگردد. ردیف‌های کاملاً خالی
حذف می‌شوند ولی شماره‌ی بقیه‌ی ردیف‌ها تغییر نمی‌کند.
"""
from __future__ import annotations

import csv
import io
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .contracts import LoadResult
from .errors import DataLoadError
from .textnorm import normalize_text, to_numeric_series

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:  # pragma: no cover
    csv.field_size_limit(2 ** 31 - 1)

DEFAULT_MAX_BYTES = 200 * 1024 * 1024
SUPPORTED = (".csv", ".tsv", ".txt", ".dat", ".xlsx", ".xlsm", ".xls")
_TEXT_EXT = (".csv", ".tsv", ".txt", ".dat", "")
_DELIMS = [",", ";", "\t", "|"]
_EXTRA_NA = ["-", "--", "?", "missing", "MISSING", "Missing"]
_ARABIC_LETTERS = {0x064A: "ی", 0x0649: "ی", 0x0643: "ک", 0x0640: None}


# ============================================================== ورودی و فرمت
def _read_source(source, filename: Optional[str]) -> Tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise DataLoadError(f"فایل «{p}» پیدا نشد.", "FILE_NOT_FOUND")
        return p.read_bytes(), filename or p.name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), filename or ""
    if hasattr(source, "read"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            data = source.read()
        except Exception as e:  # pragma: no cover
            raise DataLoadError(f"خواندن فایل آپلودشده ممکن نشد: {e}", "READ_FAILED")
        if isinstance(data, str):
            data = data.encode("utf-8")
        return data, filename or getattr(source, "name", "") or ""
    raise DataLoadError("نوع ورودی پشتیبانی نمی‌شود؛ مسیر فایل، بایت یا فایل آپلودشده بدهید.", "BAD_SOURCE")


def _detect_format(data: bytes, name: str) -> str:
    ext = Path(name).suffix.lower()
    if data.startswith(b"%PDF"):
        raise DataLoadError("فایل PDF پشتیبانی نمی‌شود؛ فقط CSV و Excel (.xlsx / .xls).", "UNSUPPORTED_FORMAT")
    if data.startswith(b"PK\x03\x04"):
        return "xlsx"
    if data.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    if ext in (".xlsx", ".xlsm", ".xls"):
        # پسوند Excel دارد ولی محتوا متن است (مثلاً CSV که با پسوند اشتباه ذخیره شده) -> به‌عنوان CSV می‌خوانیم
        return "csv_misnamed"
    if ext not in _TEXT_EXT:
        raise DataLoadError(f"فرمت «{ext}» پشتیبانی نمی‌شود؛ فقط CSV و Excel (.xlsx / .xls).", "UNSUPPORTED_FORMAT")
    return "csv"


# ================================================================== کدگذاری
def _arabic_fraction(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "\u0600" <= c <= "\u06ff") / len(letters)


def _decode(data: bytes) -> Tuple[str, str, Optional[str]]:
    """(متن، نام کدگذاری، هشدار یا None)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16", None
    if b"\x00" in data[:4096]:
        raise DataLoadError("فایل متنی نیست (محتوای باینری دارد). CSV یا Excel معتبر بدهید.", "NOT_TEXT")
    try:
        return data.decode("utf-8-sig"), ("utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8"), None
    except UnicodeDecodeError:
        pass
    # کدگذاری قدیمی: بین ویندوز-عربی/فارسی (cp1256) و غربی (cp1252) با نسبت حروف عربی تصمیم می‌گیریم
    ar = data.decode("cp1256", errors="replace")
    if _arabic_fraction(ar) >= 0.3:
        return ar, "cp1256", "کدگذاری فایل UTF-8 نبود؛ به‌عنوان cp1256 (فارسی/عربی ویندوز) خوانده شد."
    return data.decode("cp1252", errors="replace"), "cp1252", \
        "کدگذاری فایل UTF-8 نبود؛ به‌عنوان cp1252 خوانده شد (ممکن است بعضی نویسه‌ها درست نباشند)."


# ============================================================ جداکننده و هدر
def detect_delimiter(text: str, max_rows: int = 50) -> str:
    sample = text[:200_000]
    best, best_key = None, None
    for d in _DELIMS:
        try:
            counts, first = [], None
            for i, row in enumerate(csv.reader(io.StringIO(sample), delimiter=d)):
                if i >= max_rows:
                    break
                if not row:
                    continue
                if first is None:
                    first = len(row)
                counts.append(len(row))
        except csv.Error:
            continue
        if not counts:
            continue
        modal, freq = Counter(counts).most_common(1)[0]
        consistency = freq / len(counts)
        if modal >= 2 and consistency >= 0.8:
            # اگر ردیف اول (هدر) با تعداد ستون‌های غالب می‌خواند، امتیاز بیشتری می‌گیرد
            # (اعشار با کاما در فایل «;» فقط ردیف‌های داده را به هم می‌ریزد، نه هدر را)
            key = (round(consistency + (0.01 if first == modal else 0.0), 3), modal)
            if best_key is None or key > best_key:
                best, best_key = d, key
    return best or ","


def _is_number(x: str) -> bool:
    x = str(x).strip()
    if not x:
        return False
    vals, failed = to_numeric_series(pd.Series([x]))
    return bool(vals.notna().iloc[0])


def _detect_header(rows: List[List[str]]) -> bool:
    """هدر دارد؟ اگر ردیف اول عمدتاً عددی باشد، هدر نیست."""
    if not rows:
        return True
    first = [c for c in rows[0] if str(c).strip() != ""]
    if not first:
        return True
    frac_num = sum(_is_number(c) for c in first) / len(first)
    return frac_num < 0.5


def _sample_rows(text: str, delim: str, n: int = 30) -> List[List[str]]:
    rows = []
    for i, row in enumerate(csv.reader(io.StringIO(text[:200_000]), delimiter=delim)):
        if i >= n:
            break
        if row:
            rows.append(row)
    return rows


# ============================================================== نام ستون‌ها
def _clean_columns(cols, warnings: List[str]) -> Tuple[List[str], List[bool]]:
    """نام‌ها را تمیز و یکتا می‌کند. خروجی: (نام‌ها، آیا نام خودکار/بی‌نام بود)."""
    out, auto, seen = [], [], Counter()
    renamed_dups, normalized = [], 0
    for i, c in enumerate(cols):
        name = str(c).replace("\ufeff", "").strip()
        fixed = name.translate(_ARABIC_LETTERS)          # ي→ی ، ك→ک تا نام ستون با کیبورد فارسی قابل‌تایپ باشد
        if fixed != name:
            normalized += 1
            name = fixed
        is_auto = False
        if name == "" or re.fullmatch(r"Unnamed: \d+(_level_\d+)?", name) or name.lower() == "nan":
            name, is_auto = f"col_{i}", True
        seen[name] += 1
        if seen[name] > 1:
            new = f"{name}_{seen[name]}"
            while new in seen:
                seen[name] += 1
                new = f"{name}_{seen[name]}"
            renamed_dups.append(f"{name} -> {new}")
            name = new
            seen[name] += 1
        out.append(name)
        auto.append(is_auto)
    if normalized:
        warnings.append(f"در نام {normalized} ستون حروف عربی «ي/ك» به «ی/ک» فارسی تبدیل شد.")
    if any(auto):
        warnings.append(f"{sum(auto)} ستون نام نداشت و نام خودکار (col_i) گرفت.")
    if renamed_dups:
        warnings.append("نام ستون‌های تکراری یکتا شد: " + "، ".join(renamed_dups))
    return out, auto


# ================================================================= خواندن CSV
def _read_csv_text(text: str, delim: str, has_header: bool, warnings: List[str], meta: dict) -> pd.DataFrame:
    kw = dict(sep=delim, header=0 if has_header else None, skip_blank_lines=False, skipinitialspace=True,
              na_values=_EXTRA_NA)
    try:
        return pd.read_csv(io.StringIO(text), engine="c", **kw)
    except (pd.errors.ParserError, ValueError):
        pass
    bad: List[list] = []

    def _skip(fields):
        bad.append(fields)
        return None

    try:
        df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines=_skip, **kw)
    except Exception as e:
        raise DataLoadError(f"ساختار فایل CSV نامعتبر است و خوانده نشد ({type(e).__name__}).", "BAD_STRUCTURE")
    meta["skipped_bad_lines"] = len(bad)
    if bad:
        warnings.append(f"{len(bad)} خط به‌خاطر تعداد فیلد نامعتبر نادیده گرفته شد.")
    return df


def _load_csv(data: bytes, meta: dict, warnings: List[str], header: Optional[bool]) -> pd.DataFrame:
    text, enc, enc_warn = _decode(data)
    meta["encoding"] = enc
    if enc_warn:
        warnings.append(enc_warn)
    if not text.strip():
        raise DataLoadError("فایل خالی است (هیچ داده‌ای ندارد).", "EMPTY_FILE")
    text = re.sub(r"\A\s*sep=.\r?\n", "", text)                 # خط راهنمای اکسل: sep=;
    delim = detect_delimiter(text)
    meta["delimiter"] = delim
    rows = _sample_rows(text, delim)
    has_header = _detect_header(rows) if header is None else header
    meta["header"] = bool(has_header)
    if not has_header:
        warnings.append("هدر تشخیص داده نشد؛ نام ستون‌ها col_0 ، col_1 ، ... گذاشته شد.")
    df = _read_csv_text(text, delim, has_header, warnings, meta)
    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    else:
        raw_names = [str(c).replace("\ufeff", "").strip() for c in rows[0]] if rows else []
        dups = [n for n, c in Counter(raw_names).items() if n and c > 1]
        if dups:    # pandas خودش a را a.1 می‌کند؛ این‌جا فقط کاربر را خبر می‌کنیم
            warnings.append("نام ستون‌های تکراری در هدر یکتا شد (مثلاً a.1): " + "، ".join(dups))
    if df.shape[1] == 1 and len(rows) > 1 and not any(d in text[:2000] for d in (";", "\t", "|")):
        warnings.append("فقط یک ستون تشخیص داده شد؛ اگر انتظار ستون‌های بیشتر دارید جداکننده‌ی فایل را بررسی کنید.")
    return df


# ================================================================ خواندن Excel
def list_sheets(source, filename: Optional[str] = None) -> List[str]:
    """نام شیت‌های یک فایل Excel (برای انتخاب شیت در رابط کاربری)."""
    data, name = _read_source(source, filename)
    fmt = _detect_format(data, name)
    if fmt not in ("xlsx", "xls"):
        return []
    return _excel_file(data, fmt).sheet_names


def _excel_file(data: bytes, fmt: str) -> pd.ExcelFile:
    engine = "openpyxl" if fmt == "xlsx" else "xlrd"
    try:
        return pd.ExcelFile(io.BytesIO(data), engine=engine)
    except ImportError:
        pkg = "openpyxl" if fmt == "xlsx" else "xlrd"
        raise DataLoadError(f"برای خواندن این فایل Excel بسته‌ی «{pkg}» لازم است (pip install {pkg}).", "MISSING_DEPENDENCY")
    except Exception:
        raise DataLoadError("فایل Excel خراب است یا فرمت معتبر ندارد.", "CORRUPT_EXCEL")


def _load_excel(data: bytes, fmt: str, sheet, meta: dict, warnings: List[str], header: Optional[bool]) -> pd.DataFrame:
    xl = _excel_file(data, fmt)
    sheets = xl.sheet_names
    meta["sheets"] = sheets
    if sheet is None:
        chosen = None
        for s in sheets[:20]:
            probe = xl.parse(s, header=None, nrows=5)
            if not probe.dropna(how="all").empty:
                chosen = s
                break
        if chosen is None:
            raise DataLoadError("همه‌ی شیت‌های فایل Excel خالی‌اند.", "EMPTY_FILE")
        sheet = chosen
        if len(sheets) > 1:
            warnings.append(f"فایل {len(sheets)} شیت دارد؛ شیت «{sheet}» خوانده شد. شیت‌ها: {', '.join(map(str, sheets))}")
    elif isinstance(sheet, int):
        if not 0 <= sheet < len(sheets):
            raise DataLoadError(f"شیت شماره‌ی {sheet} وجود ندارد.", "BAD_SHEET")
        sheet = sheets[sheet]
    elif sheet not in sheets:
        raise DataLoadError(f"شیت «{sheet}» وجود ندارد. شیت‌ها: {', '.join(map(str, sheets))}", "BAD_SHEET")
    meta["sheet"] = sheet

    probe = xl.parse(sheet, header=None, nrows=60, dtype=object)
    nonempty = probe.dropna(how="all")
    if nonempty.empty:
        raise DataLoadError(f"شیت «{sheet}» خالی است.", "EMPTY_FILE")
    skip = int(probe.index.get_loc(nonempty.index[0]))           # ردیف‌های خالی بالای جدول
    if skip:
        warnings.append(f"{skip} ردیف خالی بالای جدول نادیده گرفته شد.")
    first = [str(v) for v in nonempty.iloc[0].tolist() if pd.notna(v)]
    first_numeric = [pd.notna(v) and isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                     for v in nonempty.iloc[0].tolist() if pd.notna(v)]
    has_header = (sum(first_numeric) / max(len(first_numeric), 1) < 0.5) if header is None else header
    meta["header"] = bool(has_header)
    df = xl.parse(sheet, header=0 if has_header else None, skiprows=skip)
    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        warnings.append("هدر تشخیص داده نشد؛ نام ستون‌ها col_0 ، col_1 ، ... گذاشته شد.")
    return df


# =================================================================== تابع اصلی
def load_file(source, filename: Optional[str] = None, sheet=None, header: Optional[bool] = None,
              max_bytes: int = DEFAULT_MAX_BYTES) -> LoadResult:
    """
    فایل CSV یا Excel را می‌خواند و `LoadResult` می‌دهد.

    source   : مسیر، بایت یا فایل آپلودشده (دارای .read())
    sheet    : نام یا شماره‌ی شیت Excel (پیش‌فرض: اولین شیت غیرخالی)
    header   : None = تشخیص خودکار ؛ True/False = اجباری
    """
    warnings: List[str] = []
    data, name = _read_source(source, filename)
    meta = {"file_name": name, "size_bytes": len(data)}
    if len(data) == 0:
        raise DataLoadError("فایل خالی است (۰ بایت).", "EMPTY_FILE")
    if len(data) > max_bytes:
        raise DataLoadError(f"حجم فایل ({len(data) / 1e6:.0f} مگابایت) از سقف مجاز ({max_bytes / 1e6:.0f} مگابایت) بیشتر است.",
                            "TOO_LARGE")
    fmt = _detect_format(data, name)
    if fmt == "csv_misnamed":
        warnings.append("پسوند فایل Excel است ولی محتوا متن است؛ به‌عنوان CSV خوانده شد.")
        fmt = "csv"
    meta["format"] = fmt

    if fmt == "csv":
        df = _load_csv(data, meta, warnings, header)
    else:
        df = _load_excel(data, fmt, sheet, meta, warnings, header)

    if df.shape[1] == 0:
        raise DataLoadError("هیچ ستونی در فایل پیدا نشد.", "NO_COLUMNS")

    names, auto = _clean_columns(df.columns, warnings)
    df.columns = names
    df.index = pd.RangeIndex(len(df), name="row_id")             # شماره‌ی ردیف اصلی؛ پیش از هر حذفی

    empty_rows = df.isna().all(axis=1)
    if empty_rows.any():
        meta["dropped_empty_rows"] = int(empty_rows.sum())
        warnings.append(f"{int(empty_rows.sum())} ردیف کاملاً خالی حذف شد (شماره‌ی بقیه‌ی ردیف‌ها تغییر نکرد).")
        df = df[~empty_rows]
    artifact = [c for c, a in zip(df.columns, auto) if a and df[c].isna().all()]
    if artifact:
        meta["dropped_empty_unnamed_columns"] = artifact
        warnings.append(f"{len(artifact)} ستون بی‌نام و کاملاً خالی حذف شد.")
        df = df.drop(columns=artifact)

    if df.shape[1] == 0 or len(df) == 0:
        raise DataLoadError("فایل ستون دارد ولی هیچ ردیف داده‌ای ندارد (فقط هدر)." if df.shape[1] else
                            "داده‌ی قابل‌تحلیلی در فایل نیست.", "NO_DATA_ROWS")
    if len(df) < 10:
        warnings.append(f"فقط {len(df)} ردیف داده وجود دارد؛ نتیجه‌ی کشف ناهنجاری قابل‌اعتماد نخواهد بود.")
    if df.shape[1] == 1:
        warnings.append("فقط یک ستون وجود دارد.")

    meta.update(n_rows=len(df), n_cols=df.shape[1])
    return LoadResult(df=df, warnings=warnings, meta=meta)
