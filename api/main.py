"""Commercial REST API backend for StockWise AI (v3.0 alpha).

Wraps the tested StockWise AI forecasting, Shopify Orders+Products merger,
MOQ/case-pack inventory engine, and grounded Gemini assistant behind clean,
stateless, in-memory HTTP endpoints ready for:
- A Shopify App Store embedded frontend
- A Google Sheets sidebar add-on
- Zapier / n8n / webhook automation pipelines

Run locally with:
    uvicorn api.main:app --reload
Interactive Swagger docs:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import hmac
import os
from dataclasses import asdict
from io import BytesIO
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile

from models.baseline_forecaster import train_and_evaluate_baselines
from services.genai_assistant import StockWiseAssistant
from services.inventory_engine import (
    InventoryRecommendation,
    build_inventory_report,
    build_supplier_purchase_orders,
)
from utils.data_loader import (
    DataValidationError,
    clean_sales_data,
    compute_sales_summary,
    load_tabular_file,
)
from utils.shopify_merger import merge_shopify_exports

load_dotenv()

MIN_FORECAST_DAYS = 60
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB defensive limit

app = FastAPI(
    title="StockWise AI API",
    description=(
        "Privacy-first demand forecasting, Shopify Orders+Products merging, "
        "MOQ/case-pack reorder math, and grounded Gemini explanations."
    ),
    version="3.0.0-alpha",
)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce constant-time X-API-Key auth whenever STOCKWISE_API_KEY is configured."""
    expected_key = os.getenv("STOCKWISE_API_KEY", "").strip()
    if not expected_key:
        # Local dev / unconfigured mode allows open local testing
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


async def _read_upload_bytes(upload: UploadFile) -> bytes:
    """Read an uploaded file defensively with an explicit size cap."""
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{upload.filename}' is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{upload.filename}' exceeds maximum allowed size (20 MB).",
        )
    return data


def _forecast_and_recommend(
    sales_df: pd.DataFrame,
    service_level: float,
    target_coverage_days: int,
    overstock_days: float,
    test_days: int,
) -> tuple[list[InventoryRecommendation], pd.DataFrame, list[str]]:
    """Run Fast-Mode ML forecasting and build inventory recommendations + PO table."""
    forecast_map: dict[str, tuple[pd.DataFrame, str, float]] = {}
    skipped_short_skus: list[str] = []

    for product_id, group_df in sales_df.groupby("product_id", sort=True):
        pid = str(product_id)
        ordered = group_df.sort_values("date").reset_index(drop=True)
        if len(ordered) < MIN_FORECAST_DAYS:
            skipped_short_skus.append(pid)
            continue

        effective_test = min(test_days, max(7, len(ordered) // 5))
        res = train_and_evaluate_baselines(ordered, test_days=effective_test, random_state=42)
        forecast_map[pid] = (
            res.forecast_30d_df,
            res.best_model_name,
            res.best_metrics.mae,
        )

    if not forecast_map:
        raise HTTPException(
            status_code=400,
            detail=(
                f"No SKU has at least {MIN_FORECAST_DAYS} daily records required "
                "for chronological demand forecasting."
            ),
        )

    recs = build_inventory_report(
        sales_df,
        forecast_map,
        service_level=service_level,
        target_coverage_days=target_coverage_days,
        overstock_days_threshold=overstock_days,
    )
    po_df = build_supplier_purchase_orders(recs)
    return recs, po_df, skipped_short_skus


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Liveness probe for cloud hosts (Render, Cloud Run, Railway, etc.)."""
    return {
        "status": "ok",
        "service": "stockwise-ai-api",
        "version": "3.0.0-alpha",
    }


@app.post(
    "/api/v1/forecast/csv",
    tags=["Forecasting"],
    dependencies=[Depends(verify_api_key)],
)
async def forecast_from_csv(
    file: UploadFile = File(...),
    service_level: float = Query(default=0.95),
    target_coverage_days: int = Query(default=30, ge=1, le=90),
    overstock_days: float = Query(default=45.0, ge=15.0, le=365.0),
    test_days: int = Query(default=60, ge=7, le=180),
    aggregate_order_rows: bool = Query(default=False),
) -> dict[str, Any]:
    """Validate/clean a CSV or Excel file in memory and return forecasts + POs."""
    raw_bytes = await _read_upload_bytes(file)
    try:
        raw_df = load_tabular_file(BytesIO(raw_bytes), filename=file.filename or "upload.csv")
        cleaned_df, cleaning_report = clean_sales_data(
            raw_df,
            aggregate_order_rows=aggregate_order_rows,
        )
        recs, po_df, skipped = _forecast_and_recommend(
            cleaned_df,
            service_level=service_level,
            target_coverage_days=target_coverage_days,
            overstock_days=overstock_days,
            test_days=test_days,
        )
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "sales_summary": compute_sales_summary(cleaned_df),
        "cleaning_report": asdict(cleaning_report),
        "skipped_short_skus": skipped,
        "recommendations": [r.to_dict() for r in recs],
        "purchase_orders": po_df.to_dict(orient="records"),
    }


@app.post(
    "/api/v1/shopify/merge-and-forecast",
    tags=["Shopify"],
    dependencies=[Depends(verify_api_key)],
)
async def shopify_merge_and_forecast(
    orders_file: UploadFile = File(...),
    products_file: UploadFile = File(...),
    lead_time_days: int = Query(default=7, ge=1, le=90),
    moq: int = Query(default=1, ge=1, le=10000),
    case_pack_size: int = Query(default=1, ge=1, le=1000),
    service_level: float = Query(default=0.95),
    target_coverage_days: int = Query(default=30, ge=1, le=90),
    overstock_days: float = Query(default=45.0, ge=15.0, le=365.0),
    exclude_cancelled: bool = Query(default=True),
) -> dict[str, Any]:
    """Merge separate Shopify Orders + Products exports in memory and return forecasts + POs."""
    orders_bytes = await _read_upload_bytes(orders_file)
    products_bytes = await _read_upload_bytes(products_file)

    try:
        cleaned_df, cleaning_report, merge_report = merge_shopify_exports(
            orders_source=BytesIO(orders_bytes),
            products_source=BytesIO(products_bytes),
            orders_filename=orders_file.filename or "orders.csv",
            products_filename=products_file.filename or "products.csv",
            exclude_cancelled=exclude_cancelled,
            default_lead_time_days=lead_time_days,
            default_moq=moq,
            default_case_pack_size=case_pack_size,
        )
        recs, po_df, skipped = _forecast_and_recommend(
            cleaned_df,
            service_level=service_level,
            target_coverage_days=target_coverage_days,
            overstock_days=overstock_days,
            test_days=60,
        )
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "merge_report": {
            **asdict(merge_report),
            "unmatched_order_skus": list(merge_report.unmatched_order_skus),
        },
        "cleaning_report": asdict(cleaning_report),
        "sales_summary": compute_sales_summary(cleaned_df),
        "skipped_short_skus": skipped,
        "recommendations": [r.to_dict() for r in recs],
        "purchase_orders": po_df.to_dict(orient="records"),
    }


@app.post(
    "/api/v1/assistant/ask-csv",
    tags=["GenAI Assistant"],
    dependencies=[Depends(verify_api_key)],
)
async def assistant_ask_csv(
    file: UploadFile = File(...),
    question: str = Form(...),
    service_level: float = Form(default=0.95),
) -> dict[str, Any]:
    """Answer an inventory question strictly grounded in an uploaded CSV/Excel file."""
    raw_bytes = await _read_upload_bytes(file)
    try:
        raw_df = load_tabular_file(BytesIO(raw_bytes), filename=file.filename or "upload.csv")
        cleaned_df, _ = clean_sales_data(raw_df)
        recs, _, _ = _forecast_and_recommend(
            cleaned_df,
            service_level=service_level,
            target_coverage_days=30,
            overstock_days=45.0,
            test_days=60,
        )
        summary = compute_sales_summary(cleaned_df)
        assistant = StockWiseAssistant()
        response = assistant.answer_inventory_question(
            question=question,
            recommendations=recs,
            sales_summary=summary,
        )
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "headline": response.headline,
        "key_findings": list(response.key_findings),
        "recommended_actions": list(response.recommended_actions),
        "risks_and_limitations": list(response.risks_and_limitations),
        "used_llm": response.used_llm,
        "model_name": response.model_name,
        "status_note": response.status_note,
    }
