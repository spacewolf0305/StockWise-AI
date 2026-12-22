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


def test_exchange_and_refresh_expiring_offline_tokens() -> None:
    """OAuth exchange sends expiring=1 and refresh rotates the refresh_token."""
    import asyncio
    from urllib.parse import parse_qs

    import httpx

    from services.shopify_client import (
        exchange_code_for_expiring_token,
        refresh_shop_access_token,
    )

    seen_bodies: list[dict[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(parse_qs(request.content.decode("utf-8")))
        if len(seen_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "access_token": "shpat_exp_1",
                    "refresh_token": "shprt_rot_1",
                    "expires_in": 3600,
                    "scope": "read_products,read_orders,read_inventory",
                },
            )
        return httpx.Response(
            200,
            json={
                "access_token": "shpat_exp_2",
                "refresh_token": "shprt_rot_2",
                "expires_in": 3600,
                "scope": "read_products,read_orders,read_inventory",
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            exchanged = await exchange_code_for_expiring_token(
                "brightline-practice.myshopify.com",
                "oauth_code_1",
                "client_id_1",
                "client_secret_1",
                client=mock_client,
            )
            assert exchanged["access_token"] == "shpat_exp_1"
            assert exchanged["refresh_token"] == "shprt_rot_1"
            assert exchanged["expires_in"] == 3600.0
            assert seen_bodies[0]["expiring"] == ["1"]

            refreshed = await refresh_shop_access_token(
                "brightline-practice.myshopify.com",
                exchanged["refresh_token"],
                "client_id_1",
                "client_secret_1",
                client=mock_client,
            )
            assert refreshed["access_token"] == "shpat_exp_2"
            assert refreshed["refresh_token"] == "shprt_rot_2"
            assert seen_bodies[1]["grant_type"] == ["refresh_token"]
            assert seen_bodies[1]["refresh_token"] == ["shprt_rot_1"]

    asyncio.run(_run())


def test_shop_store_migrates_legacy_table_and_stores_refresh_token(tmp_path: Path) -> None:
    """Legacy 5-column shops table auto-migrates to persist refresh_token and expires_at."""
    import sqlite3
    from contextlib import closing

    db_file = tmp_path / "legacy_shops.db"
    with closing(sqlite3.connect(str(db_file))) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE shops (
                    shop_domain TEXT PRIMARY KEY,
                    access_token TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    installed_at TEXT NOT NULL,
                    billing_plan TEXT NOT NULL DEFAULT 'free'
                )
                """
            )
            conn.execute(
                "INSERT INTO shops VALUES (?, ?, ?, ?, ?)",
                ("old-shop.myshopify.com", "shpat_old", "read_products", "2026-01-01T00:00:00+00:00", "free"),
            )

    upsert_shop(
        "old-shop.myshopify.com",
        "shpat_new",
        "read_products,read_orders",
        refresh_token="shprt_new",
        expires_at=1800000000.0,
        db_path=db_file,
    )
    record = get_shop("old-shop.myshopify.com", db_path=db_file)
    assert record is not None
    assert record["access_token"] == "shpat_new"
    assert record["refresh_token"] == "shprt_new"
    assert record["expires_at"] == 1800000000.0


def test_fetch_shop_inventory_and_orders_graphql() -> None:
    """GraphQL Admin API sync normalizes products and orders cleanly into daily SKU panel."""
    import asyncio

    import httpx

    from services.shopify_client import fetch_shop_inventory_and_orders

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/admin/api/2026-10/graphql.json")
        body = json.loads(request.content.decode("utf-8"))
        if "StockWiseProducts" in body["query"]:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "products": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "nodes": [
                                {
                                    "title": "Merino Beanie",
                                    "productType": "Accessories",
                                    "vendor": "Alpine",
                                    "variants": {
                                        "nodes": [
                                            {
                                                "title": "Navy",
                                                "sku": "BEANIE-NVY",
                                                "price": "28.00",
                                                "inventoryQuantity": 40,
                                                "inventoryItem": {"tracked": True},
                                            },
                                            {
                                                "title": "E-Book",
                                                "sku": "CARE-PDF",
                                                "price": "5.00",
                                                "inventoryQuantity": 0,
                                                "inventoryItem": {"tracked": False},
                                            },
                                        ]
                                    },
                                }
                            ],
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "orders": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [
                            {
                                "createdAt": "2026-10-01T10:00:00Z",
                                "cancelledAt": None,
                                "lineItems": {"nodes": [{"sku": "BEANIE-NVY", "quantity": 3}]},
                            },
                            {
                                "createdAt": "2026-10-02T10:00:00Z",
                                "cancelledAt": "2026-10-02T11:00:00Z",
                                "lineItems": {"nodes": [{"sku": "BEANIE-NVY", "quantity": 7}]},
                            },
                            {
                                "createdAt": "2026-10-03T10:00:00Z",
                                "cancelledAt": None,
                                "lineItems": {"nodes": [{"sku": "BEANIE-NVY", "quantity": 5}]},
                            },
                        ],
                    }
                }
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            products, orders = await fetch_shop_inventory_and_orders(
                "brightline-practice.myshopify.com",
                "shpat_exp_test",
                days=180,
                client=mock_client,
            )
        panel_df, report = build_panel_from_shopify_admin_payload(products, orders)
        assert report["tracked_skus"] == 1
        assert report["untracked_skus_skipped"] == 1
        assert report["cancelled_orders_excluded"] == 1
        assert len(panel_df) == 3
        assert int(panel_df["units_sold"].sum()) == 8

    asyncio.run(_run())


def test_shop_store_encrypts_tokens_at_rest_and_decrypts_on_read(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Fernet encryption stores enc:v1: ciphertext in SQLite while get_shop returns plaintext."""
    import sqlite3
    from contextlib import closing
    from cryptography.fernet import Fernet

    fernet_key = Fernet.generate_key().decode("utf-8")
    monkeypatch.setenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", fernet_key)
    db_file = tmp_path / "encrypted_shops.db"

    upsert_shop(
        "secure-shop.myshopify.com",
        "shpat_secret_123",
        "read_products,read_orders",
        refresh_token="shprt_secret_456",
        expires_at=1800000000.0,
        db_path=db_file,
    )

    with closing(sqlite3.connect(str(db_file))) as conn:
        raw_access, raw_refresh = conn.execute(
            "SELECT access_token, refresh_token FROM shops WHERE shop_domain = ?",
            ("secure-shop.myshopify.com",),
        ).fetchone()
    assert raw_access.startswith("enc:v1:")
    assert "shpat_secret_123" not in raw_access
    assert raw_refresh.startswith("enc:v1:")
    assert "shprt_secret_456" not in raw_refresh

    record = get_shop("secure-shop.myshopify.com", db_path=db_file)
    assert record is not None
    assert record["access_token"] == "shpat_secret_123"
    assert record["refresh_token"] == "shprt_secret_456"


def test_shop_store_postgresql_backend_adapter_uses_pg_placeholders(monkeypatch) -> None:
    """DATABASE_URL normalizes postgres://, reports postgresql backend, and uses %s placeholders."""
    from cryptography.fernet import Fernet
    import utils.shop_store as store

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@db.example.com/stockwise")
    monkeypatch.setenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"))
    assert store.get_storage_backend() == "postgresql"

    seen_urls: list[str] = []
    executed_sql: list[tuple[str, tuple[object, ...] | None]] = []
    stored_row: dict[str, object] = {}

    class FakeCursor:
        rowcount = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None) -> None:
            executed_sql.append((sql, params))
            if "INSERT INTO shops" in sql and params:
                stored_row.update(
                    {
                        "shop_domain": params[0],
                        "access_token": params[1],
                        "scopes": params[2],
                        "installed_at": params[3],
                        "billing_plan": params[4],
                        "refresh_token": params[5],
                        "expires_at": params[6],
                    }
                )
            elif "UPDATE shops SET billing_plan" in sql and params:
                stored_row["billing_plan"] = params[0]

        def fetchone(self):
            return dict(stored_row) if stored_row else None

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    def fake_connect_postgres(url: str):
        seen_urls.append(url)
        return FakeConn()

    monkeypatch.setattr(store, "_connect_postgres", fake_connect_postgres)

    store.upsert_shop(
        "pg-shop.myshopify.com",
        "shpat_pg_secret",
        "read_products,read_orders",
        refresh_token="shprt_pg_secret",
        expires_at=1800000000.0,
    )
    assert seen_urls[0].startswith("postgresql://")
    assert any("%s" in sql for sql, _ in executed_sql)
    assert str(stored_row["access_token"]).startswith("enc:v1:")
    assert "shpat_pg_secret" not in str(stored_row["access_token"])

    rec = store.get_shop("pg-shop.myshopify.com")
    assert rec is not None
    assert rec["access_token"] == "shpat_pg_secret"
    assert rec["refresh_token"] == "shprt_pg_secret"
    assert store.update_shop_billing_plan("pg-shop.myshopify.com", "pro") is True
    assert stored_row["billing_plan"] == "pro"


def test_fetch_active_subscription_plan_active_and_free() -> None:
    """GraphQL subscription checker distinguishes ACTIVE Pro vs Free plans."""
    import asyncio
    import httpx
    from services.shopify_client import fetch_active_subscription_plan

    async def _run() -> None:
        def active_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "currentAppInstallation": {
                            "activeSubscriptions": [
                                {
                                    "id": "gid://shopify/AppSubscription/1",
                                    "name": "StockWise AI Pro",
                                    "status": "ACTIVE",
                                    "test": True,
                                    "trialDays": 14,
                                    "currentPeriodEnd": "2027-01-20T00:00:00Z",
                                }
                            ]
                        }
                    }
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(active_handler)) as mock_client:
            pro = await fetch_active_subscription_plan(
                "brightline-practice.myshopify.com",
                "shpat_test",
                client=mock_client,
            )
            assert pro["plan"] == "pro"
            assert pro["status"] == "ACTIVE"
            assert pro["trial_days"] == 14

        def free_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"data": {"currentAppInstallation": {"activeSubscriptions": []}}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(free_handler)) as mock_client:
            free = await fetch_active_subscription_plan(
                "brightline-practice.myshopify.com",
                "shpat_test",
                client=mock_client,
            )
            assert free["plan"] == "free"
            assert free["status"] is None

    asyncio.run(_run())


def test_shopify_app_sets_csp_frame_ancestors_header() -> None:
    """Embedded merchant UI sends Shopify-required Content-Security-Policy frame-ancestors header."""
    resp = client.get("/shopify/app?shop=brightline-practice.myshopify.com&demo=true")
    assert resp.status_code == 200
    csp = resp.headers.get("content-security-policy", "")
    assert "frame-ancestors https://brightline-practice.myshopify.com https://admin.shopify.com;" in csp
    assert "AI Inventory Advisor" in resp.text
    assert "risk-filter" in resp.text


def test_shopify_app_ask_endpoint_returns_grounded_answer() -> None:
    """Embedded AI Advisor endpoint returns structured answers and rejects empty questions."""
    ok = client.post(
        "/shopify/app/ask",
        json={"demo": True, "question": "Which SKUs risk stockout first?"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert "headline" in body and body["headline"]
    assert isinstance(body["key_findings"], list)
    assert isinstance(body["recommended_actions"], list)

    bad = client.post("/shopify/app/ask", json={"demo": True, "question": "hi"})
    assert bad.status_code == 422


def test_shopify_app_toml_registers_all_mandatory_compliance_webhooks() -> None:
    """Declarative shopify.app.toml manifest defines 2026-10 scopes and all 4 webhook URIs."""
    repo_root = Path(__file__).resolve().parent.parent
    toml_text = (repo_root / "shopify.app.toml").read_text(encoding="utf-8")

    assert 'api_version = "2026-10"' in toml_text
    assert 'scopes = "read_products,read_orders,read_inventory"' in toml_text
    for path in (
        "/shopify/webhooks/app-uninstalled",
        "/shopify/webhooks/customers-data-request",
        "/shopify/webhooks/customers-redact",
        "/shopify/webhooks/shop-redact",
    ):
        assert path in toml_text
    assert "shpss_" not in toml_text
    assert "shpat_" not in toml_text


def test_token_exchange_sends_shopify_id_token_grant() -> None:
    """Managed install: ID token is traded for an expiring offline token."""
    import asyncio
    from urllib.parse import parse_qs

    import httpx

    from services.shopify_client import exchange_id_token_for_offline_token

    seen: list[tuple[str, dict[str, list[str]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), parse_qs(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={
                "access_token": "shpat_te_1",
                "refresh_token": "shprt_te_1",
                "expires_in": 3600,
                "scope": "read_products,read_orders,read_inventory",
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            result = await exchange_id_token_for_offline_token(
                "brightline-practice.myshopify.com",
                "header.payload.signature",
                "client_id_1",
                "client_secret_1",
                client=mock_client,
            )
        assert result["access_token"] == "shpat_te_1"
        assert result["refresh_token"] == "shprt_te_1"
        url, body = seen[0]
        assert url == "https://brightline-practice.myshopify.com/admin/oauth/access_token"
        assert body == {
            "client_id": ["client_id_1"],
            "client_secret": ["client_secret_1"],
            "grant_type": ["urn:ietf:params:oauth:grant-type:token-exchange"],
            "subject_token": ["header.payload.signature"],
            "subject_token_type": ["urn:ietf:params:oauth:token-type:id_token"],
            "requested_token_type": ["urn:shopify:params:oauth:token-type:offline-access-token"],
            "expiring": ["1"],
        }

    asyncio.run(_run())


def test_fetch_is_development_store_reads_partner_development_flag() -> None:
    import asyncio
    import json as _json

    import httpx
    import pytest as _pytest

    from services.shopify_client import fetch_is_development_store

    answers = iter(
        [
            {"data": {"shop": {"plan": {"partnerDevelopment": True}}}},
            {"data": {"shop": {"plan": {"partnerDevelopment": False}}}},
            {"data": {"shop": {"plan": {}}}},
        ]
    )
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        queries.append(_json.loads(request.content)["query"])
        assert request.headers["X-Shopify-Access-Token"] == "shpat_x"
        return httpx.Response(200, json=next(answers))

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            assert await fetch_is_development_store("dev.myshopify.com", "shpat_x", client=mock_client) is True
            assert await fetch_is_development_store("real.myshopify.com", "shpat_x", client=mock_client) is False
            with _pytest.raises(RuntimeError, match="plan"):
                await fetch_is_development_store("odd.myshopify.com", "shpat_x", client=mock_client)
        assert "partnerDevelopment" in queries[0]

    asyncio.run(_run())
