"""Automated tests for the StockWise AI v3 FastAPI commercial backend."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from utils.data_generator import generate_sample_dataset
from utils.shopify_merger import build_demo_shopify_exports

client = TestClient(app)


def test_health_endpoint() -> None:
    """Health check returns 200 OK with service metadata."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "stockwise-ai-api"


def test_forecast_csv_endpoint_returns_recommendations_and_po(tmp_path: Path) -> None:
    """Uploading a clean/raw CSV returns forecasts, risk tiers, and purchase orders."""
    csv_path = tmp_path / "api_sales.csv"
    generate_sample_dataset(
        output_path=csv_path,
        start_date="2025-09-01",
        end_date="2025-12-31",
        seed=42,
        include_anomalies=True,
    )

    resp = client.post(
        "/api/v1/forecast/csv?service_level=0.95&target_coverage_days=30",
        files={"file": ("api_sales.csv", csv_path.read_bytes(), "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sales_summary"]["num_products"] == 6
    assert data["cleaning_report"]["duplicates_removed"] == 5
    assert len(data["recommendations"]) == 6
    assert len(data["purchase_orders"]) >= 1


def test_shopify_merge_and_forecast_endpoint_with_demo_pair() -> None:
    """Dual Shopify Orders+Products upload merges, filters cancelled orders, and builds POs."""
    orders_bytes, products_bytes = build_demo_shopify_exports(days=100, seed=42)

    resp = client.post(
        "/api/v1/shopify/merge-and-forecast?lead_time_days=7&moq=12&case_pack_size=6",
        files={
            "orders_file": ("orders.csv", orders_bytes, "text/csv"),
            "products_file": ("products.csv", products_bytes, "text/csv"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["merge_report"]["matched_skus"] == 5
    assert data["merge_report"]["untracked_skus_skipped"] == 1
    assert data["merge_report"]["cancelled_rows_excluded"] == 2
    assert any(r["risk_level"] == "CRITICAL" for r in data["recommendations"])
    assert len(data["purchase_orders"]) >= 1
    assert all(po["order_units"] % 6 == 0 for po in data["purchase_orders"])


def test_api_key_auth_enforced_when_configured(monkeypatch) -> None:
    """When STOCKWISE_API_KEY is set, protected endpoints require matching X-API-Key."""
    monkeypatch.setenv("STOCKWISE_API_KEY", "test-secret-key-123")
    orders_bytes, products_bytes = build_demo_shopify_exports(days=90, seed=42)
    files = {
        "orders_file": ("orders.csv", orders_bytes, "text/csv"),
        "products_file": ("products.csv", products_bytes, "text/csv"),
    }

    missing = client.post("/api/v1/shopify/merge-and-forecast", files=files)
    assert missing.status_code == 401

    wrong = client.post(
        "/api/v1/shopify/merge-and-forecast",
        files=files,
        headers={"X-API-Key": "wrong-key"},
    )
    assert wrong.status_code == 401

    ok = client.post(
        "/api/v1/shopify/merge-and-forecast",
        files=files,
        headers={"X-API-Key": "test-secret-key-123"},
    )
    assert ok.status_code == 200


def test_malformed_upload_returns_clean_400() -> None:
    """Invalid CSV missing required columns returns HTTP 400 without tracebacks."""
    bad_csv = b"date,product_id\n2025-01-01,SKU-1\n"
    resp = client.post(
        "/api/v1/forecast/csv",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert resp.status_code == 400
    assert "Missing required column" in resp.json()["detail"]
