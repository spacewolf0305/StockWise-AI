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


def test_root_endpoint_returns_service_metadata() -> None:
    """Root route returns service discovery metadata for cloud probes."""
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "stockwise-ai-api"
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"


def test_head_probes_return_200() -> None:
    """Cloud platform HEAD probes on / and /health return HTTP 200 (not 405)."""
    assert client.head("/").status_code == 200
    assert client.head("/health").status_code == 200


def test_shopify_forecast_json_endpoint_builds_recommendations_and_po() -> None:
    """Structured Shopify Admin JSON payload forecasts demand and tracks unmatched SKUs."""
    from datetime import date, timedelta

    start = date(2025, 9, 1)
    orders: list[dict[str, object]] = []
    for day_idx in range(90):
        day_str = (start + timedelta(days=day_idx)).isoformat()
        qty_a = 8 + (day_idx % 5)
        orders.append({"date": day_str, "sku": "TEE-BLK-M", "quantity": qty_a})
        if day_idx % 2 == 0:
            orders.append({"date": day_str, "sku": "MUG-CER-WHT", "quantity": 4 + (day_idx % 3)})
    orders.append({"date": "2025-11-15", "sku": "UNKNOWN-SKU", "quantity": 2})

    payload = {
        "products": [
            {
                "sku": "TEE-BLK-M",
                "title": "Black Cotton Tee (M)",
                "category": "Apparel",
                "current_stock": 15,
                "unit_price": 24.0,
                "unit_cost": 9.5,
                "supplier_name": "Northstar Textiles",
                "lead_time_days": 7,
                "moq": 12,
                "case_pack_size": 6,
            },
            {
                "sku": "MUG-CER-WHT",
                "title": "White Ceramic Mug",
                "category": "Home",
                "current_stock": 500,
                "unit_price": 14.0,
                "unit_cost": None,
                "supplier_name": "ClayCo",
                "lead_time_days": 5,
                "moq": 10,
                "case_pack_size": 5,
            },
        ],
        "orders": orders,
        "service_level": 0.95,
        "target_coverage_days": 30,
        "overstock_days": 45.0,
    }

    resp = client.post("/api/v1/shopify/forecast-json", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["matched_skus"] == 2
    assert data["unmatched_order_skus"] == ["UNKNOWN-SKU"]
    assert len(data["recommendations"]) == 2
    assert len(data["purchase_orders"]) >= 1
    for po in data["purchase_orders"]:
        if po["supplier_name"] == "Northstar Textiles":
            assert po["order_units"] % 6 == 0
            assert po["order_units"] >= 12


def test_shopify_forecast_json_rejects_unmatched_skus() -> None:
    """Payload with zero matching product SKUs returns clean HTTP 400."""
    payload = {
        "products": [{"sku": "SKU-KNOWN", "current_stock": 20}],
        "orders": [{"date": "2025-10-01", "sku": "SKU-OTHER", "quantity": 3}],
    }
    resp = client.post("/api/v1/shopify/forecast-json", json=payload)
    assert resp.status_code == 400
    assert "No order SKUs matched" in resp.json()["detail"]


def test_api_deployment_configs_stay_lean_and_secure() -> None:
    """Cloud deployment files exclude heavy UI/ML packages and enforce security basics."""
    repo_root = Path(__file__).resolve().parent.parent

    req_api = (repo_root / "requirements-api.txt").read_text(encoding="utf-8").lower()
    for excluded in ("torch", "streamlit", "plotly", "pytest"):
        assert excluded not in req_api

    render_yaml = (repo_root / "render.yaml").read_text(encoding="utf-8")
    assert "healthCheckPath: /health" in render_yaml
    assert "STOCKWISE_API_KEY" in render_yaml

    dockerfile = (repo_root / "Dockerfile.api").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
