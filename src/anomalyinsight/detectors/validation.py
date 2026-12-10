from __future__ import annotations
from typing import Any
from anomalyinsight.errors import AnomalyInsightError
def validate_parameters(parameter_schema:dict[str,Any],
                       params:dict[str,Any] |None=None,
                       )->dict[str,Any]:
    if not isinstance(parameter_schema,dict):
        raise AnomalyInsightError(
            "ساختار تعریف پارامترهای الگوریتم معتبر نیست.",
            code="INVALID_PARAMETER_SCHEMA",
        )
    if params is None:
        params={}
    if not isinstance(params,dict):
         raise AnomalyInsightError(
            "پارامترهای ورودی باید از نوع dict باشند.",
            code="INVALID_PARAMETERS",
        )
    unknown_params=set(params)-set(parameter_schema)
    if unknown_params:
        raise AnomalyInsightError(
            "پارامترهای ناشناخته ارسال شده‌اند.",
            code="UNKNOWN_PARAMETERS",
            details={"parameters": sorted(unknown_params)},
        )
    validated_params: dict[str,Any]={}
    for name ,definition in parameter_schema.items():
        if not isinstance(definition,dict):
            raise AnomalyInsightError(
                f"تعریف پارامتر {name} معتبر نیست.",
                code="INVALID_PARAMETER_SCHEMA",
            )
        if name in params:
            value=params[name]
        elif "default" in definition:
            value=definition["default"]
        elif definition.get("required",False):
           raise AnomalyInsightError(
                f"پارامتر اجباری {name} ارسال نشده است.",
                code="MISSING_REQUIRED_PARAMETER",
                details={"parameter": name},
            )
        else:
            continue 
        expected_type = definition.get("type")

        if expected_type == "int":
            valid_type = isinstance(value, int) and not isinstance(value, bool)
        elif expected_type == "float":
            valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected_type == "str":
            valid_type = isinstance(value, str)
        elif expected_type == "bool":
            valid_type = isinstance(value, bool)
        else:
            raise AnomalyInsightError(
                f"نوع تعریف‌شده برای پارامتر {name} پشتیبانی نمی‌شود.",
                code="UNSUPPORTED_PARAMETER_TYPE",
                details={"parameter": name, "type": expected_type},
            )

        if not valid_type:
            raise AnomalyInsightError(
                f"نوع مقدار پارامتر {name} معتبر نیست.",
                code="INVALID_PARAMETER_TYPE",
                details={
                    "parameter": name,
                    "expected_type": expected_type,
                    "received_type": type(value).__name__,
                },
            )

        if "minimum" in definition and value < definition["minimum"]:
            raise AnomalyInsightError(
                f"مقدار پارامتر {name} از حداقل مجاز کمتر است.",
                code="PARAMETER_BELOW_MINIMUM",
                details={"parameter": name, "minimum": definition["minimum"]},
            )

        if "maximum" in definition and value > definition["maximum"]:
            raise AnomalyInsightError(
                f"مقدار پارامتر {name} از حداکثر مجاز بیشتر است.",
                code="PARAMETER_ABOVE_MAXIMUM",
                details={"parameter": name, "maximum": definition["maximum"]},
            )

        if "choices" in definition and value not in definition["choices"]:
            raise AnomalyInsightError(
                f"مقدار پارامتر {name} در فهرست مقادیر مجاز نیست.",
                code="INVALID_PARAMETER_CHOICE",
                details={
                    "parameter": name,
                    "choices": definition["choices"],
                },
            )

        validated_params[name] = value

    return validated_params
