"""Regression tests: reflected XSS via ?shop= and reading another store's data via ?shop=."""

from __future__ import annotations

import hashlib
import hmac
import time
from pathlib import Path
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

import api.shopify_app as shopify_app
from api.main import app
from utils.shop_store import upsert_shop

client = TestClient(app)

SECRET = "shpss_test_security_secret"
SHOP = "victim-store.myshopify.com"


def _signed_launch_params(shop: str, secret: str, ts: int | None = None) -> dict[str, str]:
    """Build query params the way Shopify signs an embedded app launch URL."""
    params = {
        "embedded": "1",
        "host": "YWRtaW4uc2hvcGlmeS5jb20vc3RvcmUvdmljdGlt",
        "shop": shop,
        "timestamp": str(ts if ts is not None else int(time.time())),
    }
    message = urlencode(sorted(params.items()))
    params["hmac"] = hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()
    return params


@pytest.fixture
def installed_shop(monkeypatch, tmp_path: Path):
    """An installed shop whose live sync is faked, so we can see when it gets called."""
    db_file = tmp_path / "shops.db"
    monkeypatch.setenv("SHOPIFY_API_SECRET", SECRET)
    monkeypatch.setenv("SHOPIFY_API_KEY", "test_client_id")
    monkeypatch.setenv("SHOPIFY_DB_PATH", str(db_file))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    upsert_shop(SHOP, "shpat_secret_token", "read_products,read_orders", db_path=db_file)
    shopify_app._FORECAST_CACHE.clear()

    calls: list[str] = []

    async def fake_fetch(shop_domain, access_token, days=180):
        calls.append(shop_domain)
        raise RuntimeError("live sync reached")  # makes the dashboard fall back to demo

    async def fake_plan(shop_domain, access_token):
        return {"plan": "free"}

    monkeypatch.setattr(shopify_app, "fetch_shop_inventory_and_orders", fake_fetch)
    monkeypatch.setattr(shopify_app, "fetch_active_subscription_plan", fake_plan)
    yield calls
    shopify_app._FORECAST_CACHE.clear()


def test_shop_param_cannot_break_out_of_inline_script() -> None:
    payload = "</script><b id=xsstest>x</b>"
    resp = client.get("/shopify/app", params={"shop": payload})
    assert resp.status_code == 200
    assert "</script><b id=xsstest>" not in resp.text


def test_js_string_escapes_html_breakout_characters() -> None:
    out = shopify_app._js_string("</script>&\u2028")
    assert "<" not in out and ">" not in out and "&" not in out
    assert "\u2028" not in out


def test_unsigned_request_does_not_read_installed_store(installed_shop) -> None:
    dash = client.get("/shopify/app", params={"shop": SHOP})
    po = client.get("/shopify/app/po.csv", params={"shop": SHOP})
    ask = client.post("/shopify/app/ask", json={"shop": SHOP, "question": "What should I reorder?"})
    assert dash.status_code == 200 and po.status_code == 200 and ask.status_code == 200
    assert installed_shop == []  # never touched the store's Shopify data
    assert "open StockWise AI from your Shopify admin" in dash.text


def test_forged_or_stale_signature_is_rejected(installed_shop) -> None:
    forged = _signed_launch_params(SHOP, "wrong_secret")
    stale = _signed_launch_params(SHOP, SECRET, ts=int(time.time()) - 2 * 3600)
    client.get("/shopify/app", params=forged)
    client.get("/shopify/app", params=stale)
    assert installed_shop == []


def test_shopify_signed_launch_reads_store_and_issues_session(installed_shop) -> None:
    resp = client.get("/shopify/app", params=_signed_launch_params(SHOP, SECRET))
    assert resp.status_code == 200
    assert installed_shop == [SHOP]
    assert shopify_app.SESSION_QUERY_PARAM in resp.text  # PO link carries the session


def test_session_token_authorizes_follow_up_calls_for_same_shop_only(installed_shop) -> None:
    token = shopify_app._mint_session_token(SHOP, SECRET)
    po = client.get(
        "/shopify/app/po.csv", params={"shop": SHOP, shopify_app.SESSION_QUERY_PARAM: token}
    )
    assert po.status_code == 200
    assert installed_shop == [SHOP]

    other = shopify_app._mint_session_token("other-store.myshopify.com", SECRET)
    shopify_app._FORECAST_CACHE.clear()
    client.get("/shopify/app/po.csv", params={"shop": SHOP, shopify_app.SESSION_QUERY_PARAM: other})
    assert installed_shop == [SHOP]  # token for another shop did not unlock this one


def test_expired_session_token_is_rejected(monkeypatch) -> None:
    token = shopify_app._mint_session_token(SHOP, SECRET)
    later = time.time() + 2 * 3600
    monkeypatch.setattr(shopify_app.time, "time", lambda: later)
    assert not shopify_app._verify_session_token(token, SHOP, SECRET)


def test_billing_upgrade_requires_shopify_session(installed_shop) -> None:
    resp = client.post("/shopify/billing/upgrade", json={"shop": SHOP})
    assert resp.status_code == 401
