"""Automated tests for StockWise AI Shopify App OAuth, webhooks, billing helpers, and UI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from api.main import app
from services.shopify_client import (
    build_panel_from_shopify_admin_payload,
    is_valid_shop_domain,
    verify_oauth_hmac,
    verify_webhook_hmac,
)
from utils.shop_store import delete_shop, get_shop, upsert_shop

client = TestClient(app)


def _sign_webhook(raw_body: bytes, secret: str) -> str:
    """Compute Base64 HMAC-SHA256 matching Shopify webhook verification."""
    return base64.b64encode(hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).digest()).decode(
        "utf-8"
    )


def test_is_valid_shop_domain_prevents_ssrf_and_open_redirects() -> None:
    """Strict regex accepts canonical *.myshopify.com hostnames and rejects spoofing."""
    assert is_valid_shop_domain("brightline-practice.myshopify.com") is True
    assert is_valid_shop_domain("shop123.myshopify.com") is True

    assert is_valid_shop_domain("evil.com") is False
    assert is_valid_shop_domain("myshopify.com.evil.com") is False
    assert is_valid_shop_domain("https://brightline-practice.myshopify.com") is False
    assert is_valid_shop_domain("brightline-practice.myshopify.com/admin") is False
    assert is_valid_shop_domain("-bad.myshopify.com") is False


def test_verify_oauth_hmac_accepts_valid_and_rejects_tampered() -> None:
    """OAuth HMAC-SHA256 hex digest validation detects any modified query param."""
    secret = "shpss_test_secret_abc"
    params = {
        "code": "abc123",
        "shop": "brightline-practice.myshopify.com",
        "state": "12345.nonce.sig",
        "timestamp": "1734700000",
    }
    msg = urlencode(sorted(params.items()), doseq=True)
    valid_hmac = hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()

    assert verify_oauth_hmac({**params, "hmac": valid_hmac}, secret) is True
    assert verify_oauth_hmac({**params, "shop": "other.myshopify.com", "hmac": valid_hmac}, secret) is False
    assert verify_oauth_hmac({**params, "hmac": "deadbeef"}, secret) is False
    assert verify_oauth_hmac(params, secret) is False


def test_verify_webhook_hmac_accepts_valid_and_rejects_tampered() -> None:
    """Webhook Base64 HMAC validation detects body tampering or missing header."""
    secret = "shpss_webhook_secret_xyz"
    body = b'{"domain":"brightline-practice.myshopify.com"}'
    valid_sig = _sign_webhook(body, secret)

    assert verify_webhook_hmac(body, valid_sig, secret) is True
    assert verify_webhook_hmac(body + b" ", valid_sig, secret) is False
    assert verify_webhook_hmac(body, "invalid-sig", secret) is False
    assert verify_webhook_hmac(body, None, secret) is False


def test_shop_store_sqlite_crud_roundtrip(tmp_path: Path) -> None:
    """Parameterized SQLite token store supports upsert, lookup, and delete."""
    db_file = tmp_path / "shops.db"
    domain = "brightline-practice.myshopify.com"

    assert get_shop(domain, db_path=db_file) is None

    upsert_shop(domain, "shpat_offline_token_1", "read_products,read_orders", db_path=db_file)
    record = get_shop(domain, db_path=db_file)
    assert record is not None
    assert record["shop_domain"] == domain
    assert record["access_token"] == "shpat_offline_token_1"
    assert record["billing_plan"] == "free"

    upsert_shop(domain, "shpat_offline_token_2", "read_products", billing_plan="pro", db_path=db_file)
    updated = get_shop(domain, db_path=db_file)
    assert updated is not None
    assert updated["access_token"] == "shpat_offline_token_2"
    assert updated["billing_plan"] == "pro"

    assert delete_shop(domain, db_path=db_file) is True
    assert delete_shop(domain, db_path=db_file) is False
    assert get_shop(domain, db_path=db_file) is None


def test_build_panel_from_shopify_admin_payload_filters_and_reindexes() -> None:
    """Admin API converter skips untracked SKUs, drops cancelled orders, and fills zero-sales days."""
    products = [
        {
            "title": "Canvas Tote",
            "product_type": "Bags",
            "vendor": "Northstar",
            "variants": [
                {
                    "title": "Black",
                    "sku": "TOTE-BLK",
                    "inventory_management": "shopify",
                    "inventory_quantity": 25,
                    "price": "19.99",
                },
                {
                    "title": "Digital Gift Guide",
                    "sku": "GUIDE-PDF",
                    "inventory_management": None,
                    "inventory_quantity": 0,
                    "price": "9.00",
                },
            ],
        }
    ]
    start = datetime(2025, 10, 1, tzinfo=timezone.utc)
    orders = [
        {
            "created_at": start.isoformat(),
            "cancelled_at": None,
            "line_items": [{"sku": "TOTE-BLK", "quantity": 4}, {"sku": "UNKNOWN", "quantity": 1}],
        },
        {
            "created_at": (start + timedelta(days=1)).isoformat(),
            "cancelled_at": (start + timedelta(days=1, hours=2)).isoformat(),
            "line_items": [{"sku": "TOTE-BLK", "quantity": 9}],
        },
        {
            "created_at": (start + timedelta(days=4)).isoformat(),
            "cancelled_at": None,
            "line_items": [{"sku": "TOTE-BLK", "quantity": 6}],
        },
    ]

    panel_df, report = build_panel_from_shopify_admin_payload(products, orders)
    assert report["tracked_skus"] == 1
    assert report["untracked_skus_skipped"] == 1
    assert report["cancelled_orders_excluded"] == 1
    assert report["matched_skus"] == 1
    assert report["unmatched_order_skus"] == ["UNKNOWN"]
    # Oct 1 -> Oct 5 inclusive = 5 calendar days (zero-sales days filled)
    assert len(panel_df) == 5
    assert int(panel_df["units_sold"].sum()) == 10
    assert (panel_df["units_sold"] == 0).sum() == 3


@pytest.mark.parametrize(
    ("path", "topic"),
    [
        ("/shopify/webhooks/app-uninstalled", "app/uninstalled"),
        ("/shopify/webhooks/customers-data-request", "customers/data_request"),
        ("/shopify/webhooks/customers-redact", "customers/redact"),
        ("/shopify/webhooks/shop-redact", "shop/redact"),
    ],
)
def test_shopify_webhooks_verify_hmac_and_delete_on_uninstall_or_redact(
    monkeypatch,
    tmp_path: Path,
    path: str,
    topic: str,
) -> None:
    """All 4 mandatory webhooks reject invalid HMAC (401) and accept valid HMAC (200)."""
    secret = "shpss_test_webhook_secret"
    db_file = tmp_path / "webhook_shops.db"
    domain = "demo-uninstall.myshopify.com"

    monkeypatch.setenv("SHOPIFY_API_SECRET", secret)
    monkeypatch.setenv("SHOPIFY_DB_PATH", str(db_file))
    upsert_shop(domain, "shpat_temp", "read_products,read_orders", db_path=db_file)

    raw_body = json.dumps({"domain": domain, "shop_domain": domain}).encode("utf-8")

    missing = client.post(path, content=raw_body, headers={"Content-Type": "application/json"})
    assert missing.status_code == 401

    bad = client.post(
        path,
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Shopify-Hmac-Sha256": "bad-hmac",
        },
    )
    assert bad.status_code == 401

    ok = client.post(
        path,
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Shopify-Shop-Domain": domain,
            "X-Shopify-Hmac-Sha256": _sign_webhook(raw_body, secret),
        },
    )
    assert ok.status_code == 200
    assert ok.json()["topic"] == topic

    if topic in {"app/uninstalled", "shop/redact"}:
        assert get_shop(domain, db_path=db_file) is None
    else:
        assert get_shop(domain, db_path=db_file) is not None


def test_shopify_demo_dashboard_and_po_csv_export() -> None:
    """Merchant dashboard demo mode and Supplier PO CSV download return HTTP 200."""
    dash = client.get("/shopify/app?demo=true")
    assert dash.status_code == 200
    assert "StockWise AI" in dash.text
    assert "CRITICAL" in dash.text
    assert "Download Supplier PO CSV" in dash.text

    po = client.get("/shopify/app/po.csv?demo=true")
    assert po.status_code == 200
    assert "text/csv" in po.headers["content-type"]
    assert "supplier_name" in po.text


def test_shopify_privacy_and_support_pages_render() -> None:
    """Public privacy policy and support pages required by Shopify App Store return 200."""
    privacy = client.get("/shopify/privacy")
    assert privacy.status_code == 200
    assert "Zero Customer PII Stored" in privacy.text

    support = client.get("/shopify/support")
    assert support.status_code == 200
    assert "StockWise AI Pro" in support.text


def test_shopify_install_rejects_invalid_shop_domain() -> None:
    """OAuth install endpoint refuses non-*.myshopify.com domains with HTTP 400."""
    resp = client.get("/shopify/install?shop=evil.com", follow_redirects=False)
    assert resp.status_code == 400
    assert "Invalid shop domain" in resp.json()["detail"]


def test_shopify_demo_forecast_cache_populates_and_serves_po_csv() -> None:
    """Demo dashboard populates the TTL cache so subsequent PO CSV downloads are instant."""
    from api.shopify_app import _FORECAST_CACHE

    _FORECAST_CACHE.clear()
    dash = client.get("/shopify/app?demo=true")
    assert dash.status_code == 200
    assert "demo" in _FORECAST_CACHE

    po = client.get("/shopify/app/po.csv?demo=true")
    assert po.status_code == 200
    assert "text/csv" in po.headers["content-type"]
    assert "supplier_name" in po.text


def test_create_pro_subscription_success_and_graphql_errors() -> None:
    """Billing helper returns confirmationUrl and surfaces top-level & user GraphQL errors."""
    import asyncio

    import httpx

    from services.shopify_client import create_pro_subscription

    async def _run() -> None:
        def ok_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "appSubscriptionCreate": {
                            "confirmationUrl": "https://brightline-practice.myshopify.com/admin/charges/123",
                            "userErrors": [],
                        }
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as mock_client:
            url = await create_pro_subscription(
                "brightline-practice.myshopify.com",
                "shpat_test",
                "https://stockwise-ai-api.onrender.com/shopify/app?shop=brightline-practice.myshopify.com",
                test_mode=True,
                client=mock_client,
            )
            assert "charges/123" in url

        def top_error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"errors": [{"message": "Access denied for appSubscriptionCreate"}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(top_error_handler)) as mock_client:
            with pytest.raises(RuntimeError, match="Shopify GraphQL error"):
                await create_pro_subscription(
                    "brightline-practice.myshopify.com",
                    "shpat_test",
                    "https://stockwise-ai-api.onrender.com/shopify/app",
                    client=mock_client,
                )

        def user_error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "appSubscriptionCreate": {
                            "confirmationUrl": None,
                            "userErrors": [{"field": ["name"], "message": "Invalid plan"}],
                        }
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(user_error_handler)) as mock_client:
            with pytest.raises(RuntimeError, match="Shopify billing error"):
                await create_pro_subscription(
                    "brightline-practice.myshopify.com",
                    "shpat_test",
                    "https://stockwise-ai-api.onrender.com/shopify/app",
                    client=mock_client,
                )

    asyncio.run(_run())
