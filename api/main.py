"""Commercial REST API backend for StockWise AI (v3.0 alpha).

Wraps the tested StockWise AI forecasting, Shopify Orders+Products merger,
MOQ/case-pack inventory engine, and grounded Gemini assistant behind clean,
stateless, in-memory HTTP endpoints ready for:
- A Shopify App Store embedded frontend
- A Google Sheets sidebar add-on
- Zapier / n8n / webhook automation pipelines

Run locally with:
    uvicorn api.main:app --reload
Interactive Swagger docs (local only, hidden in production):
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from io import BytesIO
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from api.security import SecurityMiddleware, check_production_config, is_production
from api.shopify_app import assistant_with_daily_cap
from api.shopify_app import router as shopify_app_router

from models.baseline_forecaster import train_and_evaluate_baselines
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
from utils.shop_store import get_storage_backend

load_dotenv()

API_VERSION = "3.6.1"
MIN_FORECAST_DAYS = 60
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB defensive limit

DEFAULT_CORS_ORIGINS = (
    "http://localhost:8501,"
    "http://127.0.0.1:8501,"
    "http://localhost:3000,"
    "https://stockwise-ai-retail.streamlit.app"
)
_raw_cors_origins = os.getenv("CORS_ALLOWED_ORIGINS", DEFAULT_CORS_ORIGINS)
ALLOWED_CORS_ORIGINS = [
    origin.strip() for origin in _raw_cors_origins.split(",") if origin.strip()
]

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # In production, crash at startup rather than run without the API key or
    # the store-key encryption key.
    check_production_config()
    yield


app = FastAPI(
    title="StockWise AI API",
    description=(
        "Privacy-first demand forecasting, Shopify Orders+Products merging, "
        "MOQ/case-pack reorder math, and grounded Gemini explanations."
    ),
    version=API_VERSION,
    lifespan=lifespan,
    # The docs routes are added below so they can be switched off in production.
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# Added before CORS so CORS stays the outermost layer and its headers also
# reach 429 responses.
app.add_middleware(SecurityMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

app.include_router(shopify_app_router)


class ShopifyProductItem(BaseModel):
    """Product/variant inventory snapshot from Shopify Admin API."""

    sku: str = Field(..., min_length=1, max_length=100)
    title: str = Field(default="", max_length=200)
    category: str = Field(default="Shopify", max_length=100)
    current_stock: int = Field(..., ge=0)
    unit_price: float = Field(default=0.0, ge=0.0)
    unit_cost: float | None = Field(default=None, ge=0.0)
    supplier_name: str = Field(default="Default Supplier", max_length=120)
    lead_time_days: int = Field(default=7, ge=1, le=90)
    moq: int = Field(default=1, ge=1, le=10000)
    case_pack_size: int = Field(default=1, ge=1, le=1000)


class ShopifyOrderLineItem(BaseModel):
    """Single historical Shopify order line aggregated by calendar date."""

    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    sku: str = Field(..., min_length=1, max_length=100)
    quantity: int = Field(..., ge=0)


class ShopifyJsonForecastRequest(BaseModel):
    """Structured JSON request payload from a Shopify App backend."""

    products: list[ShopifyProductItem] = Field(..., min_length=1, max_length=500)
    orders: list[ShopifyOrderLineItem] = Field(..., min_length=1, max_length=50000)
    service_level: float = Field(default=0.95, ge=0.5, le=0.999)
    target_coverage_days: int = Field(default=30, ge=1, le=90)
    overstock_days: float = Field(default=45.0, ge=15.0, le=365.0)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce constant-time X-API-Key auth whenever STOCKWISE_API_KEY is configured."""
    expected_key = os.getenv("STOCKWISE_API_KEY", "").strip()
    if not expected_key:
        if is_production():
            # Never run the API unlocked in production, even if the key goes missing.
            logger.error("STOCKWISE_API_KEY is not set; refusing API request.")
            raise HTTPException(
                status_code=503,
                detail="API is temporarily unavailable: server configuration is incomplete.",
            )
        # Local development only: no key configured means open local testing.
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


@app.api_route("/", methods=["GET", "HEAD"], tags=["System"])
def root() -> dict[str, str]:
    """Basic API discovery metadata."""
    info = {
        "service": "stockwise-ai-api",
        "version": API_VERSION,
        "health": "/health",
    }
    if not is_production():
        info["docs"] = "/docs"
    return info


def _docs_enabled() -> None:
    """The API docs list every route, so they stay local-only."""
    if is_production():
        raise HTTPException(status_code=404, detail="Not Found")


@app.get("/openapi.json", include_in_schema=False)
def openapi_schema() -> JSONResponse:
    _docs_enabled()
    return JSONResponse(app.openapi())


@app.get("/docs", include_in_schema=False)
def swagger_docs() -> HTMLResponse:
    _docs_enabled()
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title=f"{app.title} - Docs",
        oauth2_redirect_url="/docs/oauth2-redirect",
    )


@app.get("/docs/oauth2-redirect", include_in_schema=False)
def swagger_oauth2_redirect() -> HTMLResponse:
    _docs_enabled()
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/redoc", include_in_schema=False)
def redoc_docs() -> HTMLResponse:
    _docs_enabled()
    return get_redoc_html(openapi_url="/openapi.json", title=f"{app.title} - ReDoc")


@app.api_route("/health", methods=["GET", "HEAD"], tags=["System"])
def health_check() -> dict[str, str]:
    """Liveness probe for cloud hosts (Render, Cloud Run, Railway, etc.)."""
    return {
        "status": "ok",
        "service": "stockwise-ai-api",
        "version": API_VERSION,
        "shop_storage": get_storage_backend(),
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
    filename = file.filename or "upload.csv"

    def _run_pipeline() -> dict[str, Any]:
        raw_df = load_tabular_file(BytesIO(raw_bytes), filename=filename)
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
        return {
            "sales_summary": compute_sales_summary(cleaned_df),
            "cleaning_report": asdict(cleaning_report),
            "skipped_short_skus": skipped,
            "recommendations": [r.to_dict() for r in recs],
            "purchase_orders": po_df.to_dict(orient="records"),
        }

    try:
        return await asyncio.to_thread(_run_pipeline)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    orders_filename = orders_file.filename or "orders.csv"
    products_filename = products_file.filename or "products.csv"

    def _run_pipeline() -> dict[str, Any]:
        cleaned_df, cleaning_report, merge_report = merge_shopify_exports(
            orders_source=BytesIO(orders_bytes),
            products_source=BytesIO(products_bytes),
            orders_filename=orders_filename,
            products_filename=products_filename,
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
        return {
            "merge_report": {
                **asdict(merge_report),
                "unmatched_order_skus": list(merge_report.unmatched_order_skus),
                "skus_missing_cost": list(merge_report.skus_missing_cost),
            },
            "cleaning_report": asdict(cleaning_report),
            "sales_summary": compute_sales_summary(cleaned_df),
            "skipped_short_skus": skipped,
            "recommendations": [r.to_dict() for r in recs],
            "purchase_orders": po_df.to_dict(orient="records"),
        }

    try:
        return await asyncio.to_thread(_run_pipeline)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/v1/shopify/forecast-json",
    tags=["Shopify"],
    dependencies=[Depends(verify_api_key)],
)
def shopify_forecast_json(payload: ShopifyJsonForecastRequest) -> dict[str, Any]:
    """Forecast demand and build POs from structured Shopify Admin API JSON payloads."""
    product_map: dict[str, ShopifyProductItem] = {
        item.sku.strip(): item for item in payload.products if item.sku.strip()
    }
    if not product_map:
        raise HTTPException(status_code=400, detail="At least one non-empty product SKU is required.")

    raw_orders = pd.DataFrame(
        [
            {"date": o.date, "sku": o.sku.strip(), "quantity": o.quantity}
            for o in payload.orders
        ]
    )
    raw_orders["date"] = pd.to_datetime(raw_orders["date"], format="%Y-%m-%d", errors="coerce")
    if raw_orders["date"].isna().any():
        raise HTTPException(
            status_code=400,
            detail="One or more order dates are invalid calendar dates (expected YYYY-MM-DD).",
        )

    order_skus = set(raw_orders["sku"].unique())
    unmatched_order_skus = sorted(sku for sku in order_skus if sku not in product_map)
    matched_orders = raw_orders.loc[raw_orders["sku"].isin(product_map)].copy()

    if matched_orders.empty:
        raise HTTPException(
            status_code=400,
            detail="No order SKUs matched any provided product SKUs.",
        )

    daily_orders = (
        matched_orders.groupby(["sku", "date"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "units_sold"})
    )

    min_date = daily_orders["date"].min()
    max_date = daily_orders["date"].max()
    full_calendar = pd.date_range(min_date, max_date, freq="D")

    matched_skus = sorted(daily_orders["sku"].unique())
    panel_frames: list[pd.DataFrame] = []
    for sku in matched_skus:
        prod = product_map[sku]
        sku_sales = (
            daily_orders.loc[daily_orders["sku"] == sku, ["date", "units_sold"]]
            .set_index("date")
            .reindex(full_calendar, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )
        sku_sales["product_id"] = sku
        sku_sales["product_name"] = prod.title.strip() or sku
        sku_sales["category"] = prod.category.strip() or "Shopify"
        sku_sales["current_stock"] = prod.current_stock
        sku_sales["unit_price"] = prod.unit_price
        sku_sales["unit_cost"] = prod.unit_cost if prod.unit_cost is not None else 0.0
        sku_sales["supplier_name"] = prod.supplier_name.strip() or "Default Supplier"
        sku_sales["lead_time_days"] = prod.lead_time_days
        sku_sales["moq"] = prod.moq
        sku_sales["case_pack_size"] = prod.case_pack_size
        panel_frames.append(sku_sales)

    panel_df = pd.concat(panel_frames, ignore_index=True)

    try:
        cleaned_df, _ = clean_sales_data(panel_df, aggregate_order_rows=False)
        recs, po_df, skipped = _forecast_and_recommend(
            cleaned_df,
            service_level=payload.service_level,
            target_coverage_days=payload.target_coverage_days,
            overstock_days=payload.overstock_days,
            test_days=60,
        )
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "matched_skus": len(matched_skus),
        "unmatched_order_skus": unmatched_order_skus,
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
    filename = file.filename or "upload.csv"
    assistant, limit_note = assistant_with_daily_cap("api")

    def _run_pipeline() -> dict[str, Any]:
        raw_df = load_tabular_file(BytesIO(raw_bytes), filename=filename)
        cleaned_df, _ = clean_sales_data(raw_df)
        recs, _, _ = _forecast_and_recommend(
            cleaned_df,
            service_level=service_level,
            target_coverage_days=30,
            overstock_days=45.0,
            test_days=60,
        )
        summary = compute_sales_summary(cleaned_df)
        response = assistant.answer_inventory_question(
            question=question,
            recommendations=recs,
            sales_summary=summary,
        )
        return {
            "headline": response.headline,
            "key_findings": list(response.key_findings),
            "recommended_actions": list(response.recommended_actions),
            "risks_and_limitations": list(response.risks_and_limitations),
            "used_llm": response.used_llm,
            "model_name": response.model_name,
            "status_note": limit_note or response.status_note,
        }

    try:
        return await asyncio.to_thread(_run_pipeline)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
