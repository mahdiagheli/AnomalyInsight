"""خطاهای پروژه. هر خطا یک پیام قابل‌نمایش برای کاربر (user_message) و یک کد پایدار (code) دارد."""
from __future__ import annotations


class AnomalyInsightError(Exception):
    code = "ERROR"

    def __init__(self, message: str, code: str = None, details: dict = None):
        super().__init__(message)
        self.user_message = message
        if code:
            self.code = code
        self.details = details or {}


class DataLoadError(AnomalyInsightError):
    """فایل ورودی قابل‌خواندن نیست."""
    code = "LOAD_ERROR"


class RoleError(AnomalyInsightError):
    """نقش ستون‌ها نامعتبر یا ناسازگار است."""
    code = "ROLE_ERROR"


class PreparationError(AnomalyInsightError):
    """آماده‌سازی داده شکست خورد."""
    code = "PREPARE_ERROR"
