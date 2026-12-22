"""Regression tests: reflected XSS via ?shop= and reading another store's data via ?shop=."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import pytest
from fastapi.testclient import TestClient

import api.shopify_app as shopify_app
from api.main import app
from utils.shop_store import upsert_shop

client = TestClient(app)

SECRET = "shpss_test_security_secret"
API_KEY = "test_client_id"
SHOP = "victim-store.myshopify.com"
OTHER_SHOP = "other-store.myshopify.com"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def make_id_token(
    shop: str = SHOP,
    secret: str = SECRET,
    aud: str = API_KEY,
    alg: str = "HS256",
    exp_in: int = 60,
    nbf_in: int = -1,
    iss: str | None = None,
    dest: str | None = None,
) -> str:
    """Build a Shopify-style ID token (App Bridge session token)."""
    now = int(time.time())
    header = _b64url(json.dumps({"alg": alg, "typ": "JWT"}).encode())
    payload = _b64url(
        json.dumps(
            {
                "iss": iss if iss is not None else f"https://{shop}/admin",
                "dest": dest if dest is not None else f"https://{shop}",
                "aud": aud,
                "sub": "42",
                "exp": now + exp_in,
                "nbf": now + nbf_in,
                "iat": now + nbf_in,
                "jti": "f8912129-1af6-4cad-9ca3-76b0f7621087",
                "sid": "aaea182f2732d44c23057c0fea584021a4485b2bd25d3eb7fd349313ad24c685",
            }
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode()
    sig = _b64url(hmac.new(secret.encode(), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _signed_launch_params(
    shop: str, secret: str, ts: int | None = None, extra: dict[str, str] | None = None
) -> dict[str, str]:
    """Build query params the way Shopify signs an embedded app launch URL."""
    params = {
        "embedded": "1",
        "host": "YWRtaW4uc2hvcGlmeS5jb20vc3RvcmUvdmljdGlt",
        "shop": shop,
        "timestamp": str(ts if ts is not None else int(time.time())),
        **(extra or {}),
    }
    message = urlencode(sorted(params.items()))
    params["hmac"] = hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()
    return params


@pytest.fixture
def installed_shop(monkeypatch, tmp_path: Path):
    """An installed shop whose live sync is faked, so we can see when it gets called."""
    db_file = tmp_path / "shops.db"
    monkeypatch.setenv("SHOPIFY_API_SECRET", SECRET)
    monkeypatch.setenv("SHOPIFY_API_KEY", API_KEY)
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


def test_shopify_signed_launch_reads_store_and_loads_app_bridge(installed_shop) -> None:
    resp = client.get("/shopify/app", params=_signed_launch_params(SHOP, SECRET))
    assert resp.status_code == 200
    assert installed_shop == [SHOP]
    page = resp.text
    # App Bridge: api-key meta tag, then the CDN script as the first script in <head>.
    head = page.split("</head>")[0]
    assert f'<meta name="shopify-api-key" content="{API_KEY}" />' in head
    assert head.index('name="shopify-api-key"') < head.index("app-bridge.js") < head.index("<title>")
    assert head.count("<script") == 1
    csp = resp.headers["Content-Security-Policy"]
    assert "script-src 'nonce-" in csp and "https://cdn.shopify.com" in csp
    # No login token in any link or script on the page.
    assert "sw_session" not in page and "dl=" not in page
    assert "window.shopify.idToken()" in page


def test_demo_page_does_not_load_app_bridge() -> None:
    resp = client.get("/shopify/app", params={"demo": "true"})
    assert "app-bridge.js" not in resp.text
    assert "https://cdn.shopify.com" not in resp.headers["Content-Security-Policy"]


# --- Shopify ID tokens -----------------------------------------------------


def test_valid_id_token_names_its_shop() -> None:
    assert shopify_app.verify_id_token(make_id_token(), API_KEY, SECRET) == SHOP


@pytest.mark.parametrize(
    "token_kwargs",
    [
        {"secret": "attacker_guess"},  # forged signature
        {"exp_in": -30},  # expired
        {"nbf_in": 60},  # not valid yet
        {"aud": "some_other_app"},  # minted for a different app
        {"alg": "HS512"},  # only HS256 is accepted
        {"iss": "https://evil.myshopify.com/admin"},  # issuer and destination disagree
        {"iss": f"https://{SHOP}"},  # issuer must end in /admin
        {"dest": "https://evil.com", "iss": "https://evil.com/admin"},  # not a Shopify store
        {"dest": f"http://{SHOP}", "iss": f"http://{SHOP}/admin"},  # must be https
    ],
)
def test_bad_id_tokens_are_rejected(token_kwargs) -> None:
    assert shopify_app.verify_id_token(make_id_token(**token_kwargs), API_KEY, SECRET) is None


def test_unsigned_and_malformed_id_tokens_are_rejected() -> None:
    good = make_id_token()
    header, payload, sig = good.split(".")
    none_header = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    tampered_payload = _b64url(
        json.dumps({**json.loads(base64.urlsafe_b64decode(payload + "==")), "dest": f"https://{OTHER_SHOP}",
                    "iss": f"https://{OTHER_SHOP}/admin"}).encode()
    )
    for token in (
        f"{none_header}.{payload}.",  # "alg: none" with no signature
        f"{none_header}.{payload}.{sig}",
        f"{header}.{tampered_payload}.{sig}",  # payload changed after signing
        f"{header}.{payload}",  # two parts
        f"{header}.{payload}.{sig}=",  # padding is not allowed
        "",
        "not-a-token",
    ):
        assert shopify_app.verify_id_token(token, API_KEY, SECRET) is None


def test_id_token_rejected_when_app_credentials_missing() -> None:
    token = make_id_token()
    assert shopify_app.verify_id_token(token, "", SECRET) is None
    assert shopify_app.verify_id_token(token, API_KEY, "") is None


def test_id_token_unlocks_only_its_own_store(installed_shop) -> None:
    ask = client.post(
        "/shopify/app/ask",
        json={"shop": SHOP, "question": "What should I reorder?"},
        headers=bearer(make_id_token()),
    )
    assert ask.status_code == 200
    assert installed_shop == [SHOP]

    shopify_app._FORECAST_CACHE.clear()
    other = bearer(make_id_token(shop=OTHER_SHOP))
    client.post("/shopify/app/ask", json={"shop": SHOP, "question": "Reorder?"}, headers=other)
    assert installed_shop == [SHOP]  # another store's token didn't unlock this one
    assert client.post("/shopify/app/po-link", json={"shop": SHOP}, headers=other).status_code == 401


def test_bad_bearer_does_not_fall_back_to_signed_url(installed_shop) -> None:
    resp = client.get(
        "/shopify/app",
        params=_signed_launch_params(SHOP, SECRET),
        headers=bearer(make_id_token(shop=OTHER_SHOP)),
    )
    assert resp.status_code == 200
    assert installed_shop == []


def test_old_session_parameter_no_longer_works(installed_shop) -> None:
    client.get("/shopify/app/po.csv", params={"shop": SHOP, "sw_session": "9999999999.deadbeef"})
    client.post(
        "/shopify/app/ask",
        json={"shop": SHOP, "question": "Reorder?"},
        headers={"X-StockWise-Session": "9999999999.deadbeef"},
    )
    assert installed_shop == []


# --- One-time CSV download links -------------------------------------------


def _po_link(token: str | None = None) -> str:
    resp = client.post(
        "/shopify/app/po-link", json={"shop": SHOP}, headers=bearer(token or make_id_token())
    )
    assert resp.status_code == 200
    return resp.json()["url"]


def test_po_link_requires_shopify_id_token(installed_shop) -> None:
    assert client.post("/shopify/app/po-link", json={"shop": SHOP}).status_code == 401
    assert installed_shop == []


def test_po_download_link_works_once(installed_shop) -> None:
    url = _po_link()
    assert url.startswith("/shopify/app/po.csv?")
    first = client.get(url)
    assert first.status_code == 200
    assert first.headers["Content-Disposition"].startswith("attachment;")
    assert installed_shop == [SHOP]

    shopify_app._FORECAST_CACHE.clear()
    client.get(url)  # replayed link only gets the demo
    assert installed_shop == [SHOP]


def test_po_download_link_expires(installed_shop, monkeypatch) -> None:
    url = _po_link()
    later = time.time() + shopify_app.DOWNLOAD_TICKET_TTL_SECONDS + 5
    monkeypatch.setattr(shopify_app.time, "time", lambda: later)
    client.get(url)
    assert installed_shop == []


def test_po_download_link_is_tied_to_its_shop(installed_shop) -> None:
    ticket = parse_qs(urlparse(_po_link()).query)[shopify_app.DOWNLOAD_TICKET_PARAM][0]
    assert not shopify_app._redeem_download_ticket(ticket, OTHER_SHOP, SECRET)
    forged = ticket.rsplit(".", 1)[0] + "." + "0" * 64
    assert not shopify_app._redeem_download_ticket(forged, SHOP, SECRET)


# --- OAuth callback and Shopify-managed install ------------------------------


def test_oauth_callback_returns_to_admin_without_token_in_url(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SHOPIFY_API_SECRET", SECRET)
    monkeypatch.setenv("SHOPIFY_API_KEY", API_KEY)
    monkeypatch.setenv("SHOPIFY_DB_PATH", str(tmp_path / "shops.db"))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    async def fake_exchange(**_kwargs):
        return {"access_token": "shpat_new", "scope": "read_products", "refresh_token": "r", "expires_in": 3600}

    monkeypatch.setattr(shopify_app, "exchange_code_for_expiring_token", fake_exchange)
    params = {"code": "abc", "shop": SHOP, "state": shopify_app._sign_state(SHOP, SECRET),
              "timestamp": str(int(time.time()))}
    params["hmac"] = hmac.new(SECRET.encode(), urlencode(sorted(params.items())).encode(),
                              hashlib.sha256).hexdigest()
    resp = client.get("/shopify/callback", params=params, follow_redirects=False)
    assert resp.status_code == 302
    assert resp.headers["location"] == f"https://{SHOP}/admin/apps/{API_KEY}"


@pytest.fixture
def new_shop(monkeypatch, tmp_path: Path):
    """App credentials set, but no access token stored yet for SHOP."""
    db_file = tmp_path / "shops.db"
    monkeypatch.setenv("SHOPIFY_API_SECRET", SECRET)
    monkeypatch.setenv("SHOPIFY_API_KEY", API_KEY)
    monkeypatch.setenv("SHOPIFY_DB_PATH", str(db_file))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    exchanged: list[tuple[str, str]] = []

    async def fake_token_exchange(shop_domain, id_token, api_key, api_secret, client=None):
        exchanged.append((shop_domain, id_token))
        return {"access_token": "shpat_from_exchange", "scope": "read_products,read_orders",
                "refresh_token": "shprt_x", "expires_in": 3600.0}

    async def fake_fetch(shop_domain, access_token, days=180):
        raise RuntimeError("live sync reached")

    async def fake_plan(shop_domain, access_token):
        return {"plan": "free"}

    monkeypatch.setattr(shopify_app, "exchange_id_token_for_offline_token", fake_token_exchange)
    monkeypatch.setattr(shopify_app, "fetch_shop_inventory_and_orders", fake_fetch)
    monkeypatch.setattr(shopify_app, "fetch_active_subscription_plan", fake_plan)
    shopify_app._FORECAST_CACHE.clear()
    yield exchanged
    shopify_app._FORECAST_CACHE.clear()


def test_first_open_with_id_token_in_url_connects_store(new_shop) -> None:
    params = _signed_launch_params(SHOP, SECRET, extra={"id_token": make_id_token()})
    resp = client.get("/shopify/app", params=params)
    assert resp.status_code == 200
    assert new_shop == [(SHOP, params["id_token"])]
    assert shopify_app.get_shop(SHOP)["access_token"] == "shpat_from_exchange"
    assert "upgrade-btn" in resp.text  # the installed dashboard, not the demo


def test_first_open_without_id_token_shows_connect_page(new_shop) -> None:
    resp = client.get("/shopify/app", params=_signed_launch_params(SHOP, SECRET))
    assert "Connecting StockWise AI to your store" in resp.text
    assert "app-bridge.js" in resp.text and "/shopify/session/exchange" in resp.text
    assert new_shop == []


def test_id_token_for_another_store_in_url_is_ignored(new_shop) -> None:
    params = _signed_launch_params(SHOP, SECRET, extra={"id_token": make_id_token(shop=OTHER_SHOP)})
    client.get("/shopify/app", params=params)
    assert new_shop == []


def test_session_exchange_connects_store(new_shop) -> None:
    token = make_id_token()
    resp = client.post("/shopify/session/exchange", headers=bearer(token))
    assert resp.status_code == 200 and resp.json() == {"connected": True, "shop": SHOP}
    assert new_shop == [(SHOP, token)]
    # Already connected: no second exchange.
    client.post("/shopify/session/exchange", headers=bearer(make_id_token()))
    assert len(new_shop) == 1


def test_session_exchange_rejects_bad_tokens(new_shop) -> None:
    assert client.post("/shopify/session/exchange").status_code == 401
    forged = make_id_token(secret="attacker_guess")
    assert client.post("/shopify/session/exchange", headers=bearer(forged)).status_code == 401
    assert new_shop == []


def test_session_exchange_reports_shopify_failure(new_shop, monkeypatch) -> None:
    async def failing(*_args, **_kwargs):
        raise RuntimeError("Shopify token exchange failed (HTTP 400).")

    monkeypatch.setattr(shopify_app, "exchange_id_token_for_offline_token", failing)
    resp = client.post("/shopify/session/exchange", headers=bearer(make_id_token()))
    assert resp.status_code == 502
    assert shopify_app.get_shop(SHOP) is None


# --- Billing -----------------------------------------------------------------


def test_billing_upgrade_requires_shopify_session(installed_shop) -> None:
    resp = client.post("/shopify/billing/upgrade", json={"shop": SHOP})
    assert resp.status_code == 401


@pytest.fixture
def billing(installed_shop, monkeypatch):
    created: list[dict] = []
    state = {"dev_store": False, "fail_lookup": False}

    async def fake_is_dev(shop_domain, access_token):
        if state["fail_lookup"]:
            raise RuntimeError("Shopify GraphQL HTTP 503")
        return state["dev_store"]

    async def fake_create(shop_domain, access_token, return_url, test_mode=True, client=None):
        created.append({"shop": shop_domain, "return_url": return_url, "test": test_mode})
        return "https://admin.shopify.com/charges/confirm"

    monkeypatch.setattr(shopify_app, "fetch_is_development_store", fake_is_dev)
    monkeypatch.setattr(shopify_app, "create_pro_subscription", fake_create)
    monkeypatch.delenv("SHOPIFY_BILLING_TEST_MODE", raising=False)
    return created, state


def _upgrade():
    return client.post("/shopify/billing/upgrade", json={"shop": SHOP}, headers=bearer(make_id_token()))


def test_real_store_gets_a_real_charge(billing) -> None:
    created, _ = billing
    resp = _upgrade()
    assert resp.status_code == 200
    assert created == [{"shop": SHOP, "return_url": f"https://{SHOP}/admin/apps/{API_KEY}", "test": False}]


def test_development_store_gets_a_test_charge(billing) -> None:
    created, state = billing
    state["dev_store"] = True
    assert _upgrade().status_code == 200
    assert created[0]["test"] is True


def test_no_charge_created_if_store_plan_unknown(billing) -> None:
    created, state = billing
    state["fail_lookup"] = True
    assert _upgrade().status_code == 502
    assert created == []


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False), ("auto", False)])
def test_billing_mode_override(billing, monkeypatch, value, expected) -> None:
    created, _ = billing
    monkeypatch.setenv("SHOPIFY_BILLING_TEST_MODE", value)
    assert _upgrade().status_code == 200
    assert created[0]["test"] is expected
