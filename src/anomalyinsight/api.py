
from __future__ import annotations

from typing import Any
from uuid import uuid4
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import UploadFile, File

from anomalyinsight.loader import load_file
from anomalyinsight.profiler import profile_dataframe
from anomalyinsight.roles import (
    suggest_roles,
    resolve_roles,
    guess_anomaly_value,
)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from anomalyinsight.errors import AnomalyInsightError
from dataclasses import fields
from anomalyinsight.detectors import list_algorithms
from anomalyinsight.config import PreprocessConfig
from anomalyinsight.pipeline import prepare
from anomalyinsight.contracts import ColumnRoles
from anomalyinsight.detectors import DetectionEngine



app = FastAPI(
    title="AnomalyInsight API",
    description="Backend API for anomaly detection dashboard",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Temporary in-memory storage
# ---------------------------------------------------------

DATASETS: dict[str, dict[str, Any]] = {}
PREPARED_DATASETS: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------
# JSON serialization helper
# ---------------------------------------------------------

def make_json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return make_json_safe(value.tolist())

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value

def map_frontend_roles(
    df: pd.DataFrame,
    roles_data: dict[str, Any],
    suggested_roles: ColumnRoles,
) -> ColumnRoles:
    """Convert frontend column-role mapping into ColumnRoles."""

    valid_roles = {
        "feature",
        "label",
        "timestamp",
        "entity_id",
        "id",
        "ignore",
    }

    unknown_columns = set(roles_data) - set(df.columns)
    if unknown_columns:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "UNKNOWN_COLUMNS",
                "columns": sorted(unknown_columns),
            },
        )

    invalid_roles = {
        column: role
        for column, role in roles_data.items()
        if role not in valid_roles
    }
    if invalid_roles:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_COLUMN_ROLES",
                "columns": invalid_roles,
            },
        )

    grouped = {
        role: [
            column
            for column in df.columns
            if roles_data.get(column, "ignore") == role
        ]
        for role in valid_roles
    }

    for role in ("label", "timestamp", "entity_id", "id"):
        if len(grouped[role]) > 1:
            raise HTTPException(
                status_code=422,
                detail=f"فقط یک ستون می‌تواند نقش {role} داشته باشد.",
            )

    target = grouped["label"][0] if grouped["label"] else None

    target_kind = None
    anomaly_value = 1

    if target is not None:
        suggested = suggested_roles

        if target == suggested.target:
            target_kind = suggested.target_kind
            anomaly_value = suggested.anomaly_value
        else:
            target_kind = "anomaly_label"
            anomaly_value = guess_anomaly_value(df[target])

    roles = ColumnRoles(
        features=grouped["feature"],
        dtypes=dict(suggested_roles.dtypes),
        id_col=grouped["id"][0] if grouped["id"] else None,
        target=target,
        timestamp=grouped["timestamp"][0] if grouped["timestamp"] else None,
        entity_id=grouped["entity_id"][0] if grouped["entity_id"] else None,
        excluded=grouped["ignore"],
        target_kind=target_kind,
        anomaly_value=anomaly_value,
    )

    resolved, issues = resolve_roles(df, roles)

    errors = [
        issue.message
        for issue in issues
        if issue.level == "error"
    ]

    if errors:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_COLUMN_ROLES",
                "messages": errors,
            },
        )

    return resolved

def map_frontend_config(config_data: dict[str, Any]) -> PreprocessConfig:
    """Convert frontend preparation settings into PreprocessConfig."""

    numeric_map = {
        "mean": "mean",
        "median": "median",
        "drop": "drop_rows",
    }

    categorical_map = {
        "mode": "mode",
        "drop": "drop_rows",
        "constant": "category",
    }

    scaling_map = {
        "standard": "standard",
        "minmax": "minmax",
        "none": "none",
    }

    encoding_map = {
        "onehot": "onehot",
    }

    numeric_value = config_data.get("numeric_impute", "mean")
    categorical_value = config_data.get("categorical_impute", "mode")
    scaling_value = config_data.get("scaling", "standard")
    encoding_value = config_data.get("encoding", "onehot")
    build_gower = config_data.get("build_gower", True)

    if numeric_value not in numeric_map:
        raise HTTPException(
            status_code=422,
            detail=f"روش جایگزینی مقادیر عددی پشتیبانی نمی‌شود: {numeric_value}",
        )

    if categorical_value not in categorical_map:
        raise HTTPException(
            status_code=422,
            detail=f"روش جایگزینی مقادیر دسته‌ای پشتیبانی نمی‌شود: {categorical_value}",
        )

    if scaling_value not in scaling_map:
        raise HTTPException(
            status_code=422,
            detail=f"روش مقیاس‌بندی پشتیبانی نمی‌شود: {scaling_value}",
        )

    if encoding_value not in encoding_map:
        raise HTTPException(
            status_code=422,
            detail=(
                f"روش کدگذاری {encoding_value} در Pipeline پشتیبانی نمی‌شود. "
                "فقط onehot قابل استفاده است."
            ),
        )

    if not isinstance(build_gower, bool):
        raise HTTPException(
            status_code=422,
            detail="مقدار build_gower باید boolean باشد.",
        )

    return PreprocessConfig(
        missing_numeric=numeric_map[numeric_value],
        missing_categorical=categorical_map[categorical_value],
        scaler=scaling_map[scaling_value],
        categorical_encoding=encoding_map[encoding_value],
        compute_distance=build_gower,
    )
# ---------------------------------------------------------
# Error handling
# ---------------------------------------------------------

@app.exception_handler(AnomalyInsightError)
async def anomaly_error_handler(request, exc: AnomalyInsightError):
    status_code = 400

    if exc.code in {
        "FILE_NOT_FOUND",
        "ALGORITHM_NOT_FOUND",
    }:
        status_code = 404

    elif exc.code in {
        "TOO_LARGE",
        "UNSUPPORTED_FORMAT",
        "BAD_STRUCTURE",
        "BAD_SHEET",
        "NO_DATA_ROWS",
        "EMPTY_FILE",
    }:
        status_code = 422

    return JSONResponse(
        status_code=status_code,
        content=make_json_safe({
            "success": False,
            "error": {
                "code": exc.code,
                "message": exc.user_message,
                "details": exc.details,
            },
        }),
    )


@app.get("/api/health")
async def health():
    return {
        "success": True,
        "service": "AnomalyInsight API",
        "status": "healthy",
    }





@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="نام فایل مشخص نیست.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=422,
            detail="فایل ارسالی خالی است.",
        )

    loaded = load_file(
        content,
        filename=file.filename,
    )

    df = loaded.df
    profile = profile_dataframe(df)
    roles = suggest_roles(df, profile)

    dataset_id = str(uuid4())

    DATASETS[dataset_id] = {
        "df": df,
        "filename": file.filename,
        "load_meta": loaded.meta,
        "load_warnings": loaded.warnings.copy(),
        "profile": profile,
        "suggested_roles": roles,
    }

    preview = df.head(10).reset_index().to_dict(orient="records")

    # Convert suggested roles to frontend role values.
    suggested = roles.to_dict()
    role_by_column = {}

    for column in suggested.get("features", []):
        role_by_column[column] = "feature"

    for column in suggested.get("excluded", []):
        role_by_column[column] = "ignore"

    role_fields = {
        "id_col": "id",
        "target": "label",
        "timestamp": "timestamp",
        "entity_id": "entity_id",
    }

    for field_name, ui_role in role_fields.items():
        column = suggested.get(field_name)
        if column:
            role_by_column[column] = ui_role

    columns = []

    for name, column_profile in profile.columns.items():
        columns.append({
            "name": name,
            "dtype": column_profile.dtype,
            "missing": column_profile.n_missing,
            "unique": column_profile.n_unique,
            "role": role_by_column.get(name, "ignore"),
        })

    return make_json_safe({
        "success": True,
        "dataset_id": dataset_id,
        "filename": file.filename,
        "rows": len(df),
        "cols": len(df.columns),
        "columns": columns,
        "preview": preview,
        "warnings": loaded.warnings,
        "meta": loaded.meta,
    })

@app.post("/api/preparation/run")
async def run_preparation(payload: dict[str, Any]):
    dataset_id = payload.get("dataset_id")

    if not dataset_id or dataset_id not in DATASETS:
        raise HTTPException(
            status_code=404,
            detail="دیتاست پیدا نشد یا شناسه نامعتبر است.",
        )

    roles_data = payload.get("roles")
    if not isinstance(roles_data, dict):
        raise HTTPException(
            status_code=422,
            detail="فیلد roles باید یک شیء معتبر باشد.",
        )

    config_data = payload.get("config") or {}
    if not isinstance(config_data, dict):
        raise HTTPException(
            status_code=422,
            detail="فیلد config باید یک شیء معتبر باشد.",
        )

    stored_dataset = DATASETS[dataset_id]
    df = stored_dataset["df"]

    try:
        roles = map_frontend_roles(
            df=df,
            roles_data=roles_data,
            suggested_roles=stored_dataset["suggested_roles"],
        )

        config = map_frontend_config(config_data)

        prepared = prepare(
            df=df,
            roles=roles,
            config=config,
        )

    except HTTPException:
        raise

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"مقادیر ورودی نامعتبر هستند: {exc}",
        ) from exc

    prepared_id = str(uuid4())

    PREPARED_DATASETS[prepared_id] = {
        "prepared": prepared,
        "dataset_id": dataset_id,
    }

    return make_json_safe({
        "success": True,
        "prepared_id": prepared_id,
        "dataset_id": dataset_id,
        "kind": prepared.kind,
        "has_distance_matrix": prepared.distance_matrix is not None,
        "summary": prepared.summary(),
        "feature_names": prepared.feature_names,
        "raw_feature_names": prepared.raw_feature_names,
        "steps": prepared.steps,
        "warnings": prepared.warnings,
        "roles": prepared.meta.get("roles", {}),
    })
@app.get("/api/detection/algorithms")
async def get_algorithms(kind: str | None = None):
    algorithms = list_algorithms(kind=kind)

    for algorithm in algorithms:
        algorithm["requires_distance_matrix"] = (
            algorithm["algorithm_id"] in {
                "mixed_lof",
                "mixed_dbscan",
            }
        )

    return make_json_safe(algorithms)
@app.post("/api/detection/run")
async def run_detection(payload: dict[str, Any]):
    prepared_id = payload.get("prepared_id")
    algorithm = payload.get("algorithm")
    params = payload.get("params") or {}

    if not prepared_id or prepared_id not in PREPARED_DATASETS:
        raise HTTPException(
            status_code=404,
            detail="داده آماده‌سازی‌شده پیدا نشد.",
        )

    if not isinstance(algorithm, str) or not algorithm.strip():
        raise HTTPException(
            status_code=422,
            detail="شناسه الگوریتم معتبر نیست.",
        )

    if not isinstance(params, dict):
        raise HTTPException(
            status_code=422,
            detail="پارامترهای الگوریتم باید یک شیء معتبر باشند.",
        )

    stored = PREPARED_DATASETS[prepared_id]
    prepared = stored["prepared"]

    engine = DetectionEngine()

    try:
        result = engine.detect(
            prepared=prepared,
            algorithm=algorithm,
            params=params,
        )

    except AnomalyInsightError:
        raise

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"اجرای الگوریتم با خطا مواجه شد: {exc}",
        ) from exc

    return make_json_safe({
        "success": True,
        "prepared_id": prepared_id,
        "dataset_id": stored["dataset_id"],
        **result.to_dict(),
    })



