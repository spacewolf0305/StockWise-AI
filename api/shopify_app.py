"""Shopify App Router: OAuth install/callback, merchant UI, billing, GDPR webhooks, and legal pages."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import time
from io import BytesIO
from typing import Any
from urllib.parse import urlencode

import httpx
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from api.security import AI_USAGE, is_production
from models.baseline_forecaster import train_and_evaluate_baselines
from services.genai_assistant import StockWiseAssistant
from services.inventory_engine import (
    InventoryRecommendation,
    build_inventory_report,
    build_supplier_purchase_orders,
)
from services.shopify_client import (
    build_panel_from_shopify_admin_payload,
    create_pro_subscription,
    exchange_code_for_expiring_token,
    exchange_id_token_for_offline_token,
    fetch_active_subscription_plan,
    fetch_is_development_store,
    fetch_shop_inventory_and_orders,
    is_valid_shop_domain,
    refresh_shop_access_token,
    verify_id_token,
    verify_oauth_hmac,
    verify_webhook_hmac,
)
from utils.shop_store import delete_shop, get_shop, update_shop_billing_plan, upsert_shop
from utils.shopify_merger import build_demo_shopify_exports, merge_shopify_exports

router = APIRouter(prefix="/shopify", tags=["Shopify App"])
logger = logging.getLogger(__name__)

SHOPIFY_SCOPES = "read_products,read_orders,read_inventory"
MIN_FORECAST_DAYS = 60
STATE_TTL_SECONDS = 600  # 10 minutes
LAUNCH_HMAC_MAX_AGE_SECONDS = 3600  # reject replayed Shopify launch URLs older than this
# A download link for the PO CSV works once, for one shop, for this many seconds.
DOWNLOAD_TICKET_TTL_SECONDS = 60
DOWNLOAD_TICKET_PARAM = "dl"
APP_BRIDGE_SRC = "https://cdn.shopify.com/shopifycloud/app-bridge.js"
CACHE_TTL_SECONDS = 300  # 5 minutes
MAX_CACHE_ENTRIES = 32

_ForecastCacheEntry = tuple[
    float,
    list[InventoryRecommendation],
    pd.DataFrame,
    str,
    str | None,
]
_FORECAST_CACHE: dict[str, _ForecastCacheEntry] = {}


def _get_cached_forecast(
    cache_key: str,
) -> tuple[list[InventoryRecommendation], pd.DataFrame, str, str | None] | None:
    """Return cached forecast entry if present and within TTL."""
    entry = _FORECAST_CACHE.get(cache_key)
    if entry is None:
        return None
    stored_at, recs, po_df, mode_label, notice = entry
    if (time.monotonic() - stored_at) > CACHE_TTL_SECONDS:
        _FORECAST_CACHE.pop(cache_key, None)
        return None
    return recs, po_df, mode_label, notice


def _set_cached_forecast(
    cache_key: str,
    recs: list[InventoryRecommendation],
    po_df: pd.DataFrame,
    mode_label: str,
    notice: str | None,
) -> None:
    """Store forecast results with bounded size eviction."""
    if cache_key not in _FORECAST_CACHE and len(_FORECAST_CACHE) >= MAX_CACHE_ENTRIES:
        oldest_key = min(_FORECAST_CACHE, key=lambda k: _FORECAST_CACHE[k][0])
        _FORECAST_CACHE.pop(oldest_key, None)
    _FORECAST_CACHE[cache_key] = (time.monotonic(), recs, po_df, mode_label, notice)


def _evict_shop_cache(shop_domain: str) -> None:
    """Remove any cached forecast results belonging to a shop domain."""
    normalized = shop_domain.strip().lower()
    if normalized:
        _FORECAST_CACHE.pop(f"shop:{normalized}", None)


def _get_shopify_config() -> tuple[str, str, str, str]:
    """Read Shopify App credentials & runtime configuration from environment.

    The last value is the billing mode:
    - "auto" (default): test charges for Partner development stores, real
      charges for every other store.
    - "test": always test charges (SHOPIFY_BILLING_TEST_MODE=true).
    - "live": always real charges (SHOPIFY_BILLING_TEST_MODE=false).
    """
    api_key = os.getenv("SHOPIFY_API_KEY", "").strip()
    api_secret = os.getenv("SHOPIFY_API_SECRET", "").strip()
    app_url = os.getenv("SHOPIFY_APP_URL", "https://stockwise-ai-api.onrender.com").rstrip("/")
    raw_mode = os.getenv("SHOPIFY_BILLING_TEST_MODE", "auto").strip().lower()
    if raw_mode in {"true", "1", "yes", "test"}:
        billing_mode = "test"
    elif raw_mode in {"false", "0", "no", "live"}:
        billing_mode = "live"
    else:
        billing_mode = "auto"
    return api_key, api_secret, app_url, billing_mode


def _embedded_app_url(shop: str, api_key: str) -> str:
    """Where the merchant opens StockWise inside their Shopify admin."""
    return f"https://{shop}/admin/apps/{api_key}"


def _sign_state(shop: str, api_secret: str) -> str:
    """Create a stateless HMAC-signed CSRF state token bound to shop & timestamp."""
    ts = str(int(time.time()))
    nonce = secrets.token_hex(8)
    payload = f"{ts}.{nonce}.{shop.lower()}"
    sig = hmac.new(api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{ts}.{nonce}.{sig}"


def _verify_state(state: str, shop: str, api_secret: str) -> bool:
    """Verify HMAC signature and freshness of the OAuth CSRF state token."""
    parts = state.split(".")
    if len(parts) != 3 or not api_secret:
        return False
    ts_str, nonce, provided_sig = parts
    try:
        ts = int(ts_str)
    except ValueError:
        return False
    if abs(int(time.time()) - ts) > STATE_TTL_SECONDS:
        return False
    payload = f"{ts_str}.{nonce}.{shop.lower()}"
    expected_sig = hmac.new(
        api_secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_sig, provided_sig)


_USED_DOWNLOAD_TICKETS: dict[str, float] = {}


def _mint_download_ticket(shop: str, api_secret: str) -> str:
    """A one-time, 60-second ticket that lets a plain link download this shop's PO CSV.

    Browsers can't attach the session token to a normal link, and building the
    file in the page (blob downloads) fails inside the Shopify admin on some
    browsers. The ticket only unlocks this one file, once, for one minute.
    """
    exp = str(int(time.time()) + DOWNLOAD_TICKET_TTL_SECONDS)
    nonce = secrets.token_urlsafe(12)
    payload = f"po-download.{exp}.{nonce}.{shop.lower()}"
    sig = hmac.new(api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{exp}.{nonce}.{sig}"


def _redeem_download_ticket(ticket: str | None, shop: str, api_secret: str) -> bool:
    if not ticket or not api_secret:
        return False
    parts = ticket.split(".")
    if len(parts) != 3:
        return False
    exp_str, nonce, provided_sig = parts
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    now = time.time()
    if exp < now:
        return False
    payload = f"po-download.{exp_str}.{nonce}.{shop.lower()}"
    expected_sig = hmac.new(
        api_secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_sig, provided_sig):
        return False
    for used, used_exp in list(_USED_DOWNLOAD_TICKETS.items()):
        if used_exp < now:
            del _USED_DOWNLOAD_TICKETS[used]
    if nonce in _USED_DOWNLOAD_TICKETS:
        return False
    _USED_DOWNLOAD_TICKETS[nonce] = float(exp)
    return True


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return None
    return value.strip()


def _shop_from_id_token(token: str | None) -> str | None:
    """Verify a Shopify ID token against our app credentials; return its shop."""
    api_key, api_secret, _, _ = _get_shopify_config()
    return verify_id_token(token, api_key, api_secret)


def _is_fresh_shopify_launch(params: dict[str, str], shop: str, api_secret: str) -> bool:
    """True when Shopify itself signed this app-load URL (hmac + recent timestamp)."""
    if params.get("shop", "").strip().lower() != shop:
        return False
    try:
        ts = int(params.get("timestamp", ""))
    except ValueError:
        return False
    if abs(int(time.time()) - ts) > LAUNCH_HMAC_MAX_AGE_SECONDS:
        return False
    return verify_oauth_hmac(params, api_secret)


def _request_is_authorized_for_shop(request: Request, shop: str) -> bool:
    """Only Shopify itself can unlock a store's live data.

    Accepted proof: a Shopify ID token (App Bridge session token) in the
    Authorization header, or the Shopify-signed URL the admin uses to open the
    app. Without this, anyone who knows a merchant's *.myshopify.com domain
    could pass ?shop=... and read that store's products and purchase orders.
    """
    if not shop or not is_valid_shop_domain(shop):
        return False
    _, api_secret, _, _ = _get_shopify_config()
    if not api_secret:
        return False
    bearer = _bearer_token(request)
    if bearer is not None:
        # A token for another store never falls back to the URL check.
        return _shop_from_id_token(bearer) == shop
    return _is_fresh_shopify_launch(dict(request.query_params), shop, api_secret)


def _clean_shop(shop: str | None) -> str:
    """Lower-case the shop and drop anything that is not a real *.myshopify.com domain."""
    candidate = (shop or "").strip().lower()
    return candidate if is_valid_shop_domain(candidate) else ""


def _js_string(value: str) -> str:
    """JSON-encode for an inline <script> without letting `</script>` break out."""
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _run_fast_forecast(
    sales_df: pd.DataFrame,
) -> tuple[list[InventoryRecommendation], pd.DataFrame, list[str]]:
    """Run StockWise Fast-Mode ML forecasting and return recommendations + PO DataFrame."""
    forecast_map: dict[str, tuple[pd.DataFrame, str, float]] = {}
    skipped: list[str] = []

    for product_id, group_df in sales_df.groupby("product_id", sort=True):
        pid = str(product_id)
        ordered = group_df.sort_values("date").reset_index(drop=True)
        if len(ordered) < MIN_FORECAST_DAYS:
            skipped.append(pid)
            continue
        effective_test = min(60, max(7, len(ordered) // 5))
        res = train_and_evaluate_baselines(ordered, test_days=effective_test, random_state=42)
        forecast_map[pid] = (res.forecast_30d_df, res.best_model_name, res.best_metrics.mae)

    if not forecast_map:
        return [], pd.DataFrame(), skipped

    recs = build_inventory_report(
        sales_df,
        forecast_map,
        service_level=0.95,
        target_coverage_days=30,
        overstock_days_threshold=45.0,
    )
    po_df = build_supplier_purchase_orders(recs)
    return recs, po_df, skipped


def _load_demo_panel() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build built-in Shopify demo dataset so reviewers & new stores see forecasts immediately."""
    orders_bytes, products_bytes = build_demo_shopify_exports(days=120, seed=42)
    cleaned_df, _, merge_report = merge_shopify_exports(
        orders_source=BytesIO(orders_bytes),
        products_source=BytesIO(products_bytes),
        orders_filename="demo_orders.csv",
        products_filename="demo_products.csv",
        exclude_cancelled=True,
        default_lead_time_days=7,
        default_moq=12,
        default_case_pack_size=6,
    )
    info = {
        "matched_skus": merge_report.matched_skus,
        "untracked_skus_skipped": merge_report.untracked_skus_skipped,
        "cancelled_orders_excluded": merge_report.cancelled_rows_excluded,
        "total_daily_rows": len(cleaned_df),
    }
    return cleaned_df, info


def _compute_demo_forecast() -> tuple[list[InventoryRecommendation], pd.DataFrame]:
    """Run demo panel build + ML forecasting synchronously (for threadpool execution)."""
    demo_df, _ = _load_demo_panel()
    recs, po_df, _ = _run_fast_forecast(demo_df)
    return recs, po_df


def _compute_live_panel_and_forecast(
    products: list[dict[str, Any]],
    orders: list[dict[str, Any]],
) -> tuple[list[InventoryRecommendation], pd.DataFrame]:
    """Build Shopify Admin panel + run ML forecasting synchronously (for threadpool execution)."""
    panel_df, _ = build_panel_from_shopify_admin_payload(products, orders)
    if panel_df.empty:
        return [], pd.DataFrame()
    recs, po_df, _ = _run_fast_forecast(panel_df)
    return recs, po_df


async def _get_valid_access_token(shop_domain: str) -> str | None:
    """Return a valid offline access token, proactively rotating expiring tokens."""
    record = get_shop(shop_domain)
    if record is None:
        return None

    access_token = str(record.get("access_token") or "")
    refresh_token = record.get("refresh_token")
    expires_at = record.get("expires_at")

    if refresh_token and expires_at is not None and time.time() >= float(expires_at) - 120:
        api_key, api_secret, _, _ = _get_shopify_config()
        if api_key and api_secret:
            refreshed = await refresh_shop_access_token(
                shop_domain=shop_domain,
                refresh_token=str(refresh_token),
                api_key=api_key,
                api_secret=api_secret,
            )
            new_expires_at = (
                time.time() + float(refreshed["expires_in"])
                if refreshed.get("expires_in") is not None
                else None
            )
            upsert_shop(
                shop_domain=shop_domain,
                access_token=refreshed["access_token"],
                scopes=refreshed.get("scope") or record.get("scopes") or SHOPIFY_SCOPES,
                billing_plan=record.get("billing_plan") or "free",
                refresh_token=refreshed.get("refresh_token") or str(refresh_token),
                expires_at=new_expires_at,
            )
            return str(refreshed["access_token"])

    return access_token


async def _load_shop_or_demo_data(
    shop: str | None,
    demo: bool,
    authorized: bool = False,
) -> tuple[list[InventoryRecommendation], pd.DataFrame, str, str | None, str]:
    """Load forecasts for an installed Shopify store or built-in demo mode.

    Live store data is only loaded when `authorized` is True (a Shopify-signed
    launch or a valid StockWise session token); otherwise the demo is shown.

    Uses a 5-minute TTL cache and asyncio.to_thread so CPU-bound ML never blocks
    the asyncio event loop or causes health-check timeouts.

    Returns: (recommendations, po_df, mode_label, notice_message, active_shop)
    """
    active_shop = _clean_shop(shop)
    is_live_candidate = bool(not demo and active_shop and authorized)

    if is_live_candidate:
        record = get_shop(active_shop)
        if record is not None:
            cache_key = f"shop:{active_shop}"
            cached = _get_cached_forecast(cache_key)
            if cached is not None:
                recs, po_df, mode_label, notice = cached
                return recs, po_df, mode_label, notice, active_shop

            try:
                access_token = await _get_valid_access_token(active_shop)
                products, orders = await fetch_shop_inventory_and_orders(
                    active_shop,
                    access_token or "",
                    days=180,
                )
                recs, po_df = await asyncio.to_thread(
                    _compute_live_panel_and_forecast,
                    products,
                    orders,
                )
                if recs:
                    _set_cached_forecast(cache_key, recs, po_df, "Live Store Data", None)
                    return recs, po_df, "Live Store Data", None, active_shop

                notice = (
                    f"Connected to {active_shop}, but fewer than {MIN_FORECAST_DAYS} daily order "
                    "records are available for tracked SKUs yet. Showing built-in Shopify demo "
                    "forecasts so you can preview the full workflow."
                )
                cached_demo = _get_cached_forecast("demo")
                if cached_demo is not None:
                    recs, po_df, _, _ = cached_demo
                else:
                    recs, po_df = await asyncio.to_thread(_compute_demo_forecast)
                    _set_cached_forecast("demo", recs, po_df, "Shopify Demo Preview", None)
                _set_cached_forecast(cache_key, recs, po_df, "Demo Preview (New Store)", notice)
                return recs, po_df, "Demo Preview (New Store)", notice, active_shop
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                logger.warning("Shopify live sync failed for %s: %s", active_shop, exc)
                notice = (
                    f"Unable to sync live orders from {active_shop} ({exc}). "
                    "Showing built-in demo preview instead."
                )
                cached_demo = _get_cached_forecast("demo")
                if cached_demo is not None:
                    recs, po_df, _, _ = cached_demo
                else:
                    recs, po_df = await asyncio.to_thread(_compute_demo_forecast)
                    _set_cached_forecast("demo", recs, po_df, "Shopify Demo Preview", None)
                return recs, po_df, "Demo Preview (Sync Error)", notice, active_shop

    cached_demo = _get_cached_forecast("demo")
    if cached_demo is not None:
        recs, po_df, _, _ = cached_demo
    else:
        recs, po_df = await asyncio.to_thread(_compute_demo_forecast)
        _set_cached_forecast("demo", recs, po_df, "Shopify Demo Preview", None)

    notice = None
    if not active_shop:
        notice = (
            "Previewing with built-in Shopify sample store data. "
            "Install the app on a Shopify store to sync live products and orders."
        )
    elif not demo:
        # Same message whether or not the shop is installed, so this page can't be
        # used to discover which stores use the app.
        notice = (
            f"To see live data for '{active_shop}', open StockWise AI from your Shopify admin "
            f"(or install it via /shopify/install?shop={active_shop}). Showing demo preview below."
        )
    return recs, po_df, "Shopify Demo Preview", notice, active_shop


AI_LIMIT_NOTE = (
    "Today's AI answer limit has been reached, so this is the built-in summary "
    "from your forecast numbers. Full AI answers are back tomorrow."
)


def assistant_with_daily_cap(pool: str) -> tuple[StockWiseAssistant, str | None]:
    """Return the assistant to use, plus a note if today's AI pool is used up.

    Once the pool is empty we hand back an assistant with no Gemini key, which
    answers from the deterministic summary instead of making a paid call.
    """
    assistant = StockWiseAssistant()
    if assistant.is_configured and not AI_USAGE.try_use(pool):
        return StockWiseAssistant(api_key=""), AI_LIMIT_NOTE
    return assistant, None


def _build_shopify_csp_header(
    shop_domain: str,
    script_nonce: str | None = None,
    embedded: bool = False,
) -> str:
    """Content-Security-Policy for the embedded dashboard.

    frame-ancestors is what Shopify requires for embedded apps. The rest locks
    the page down: scripts only run if they carry this response's nonce, and
    the page can only talk to our own server.
    """
    if shop_domain and is_valid_shop_domain(shop_domain):
        frame_ancestors = f"frame-ancestors https://{shop_domain} https://admin.shopify.com;"
    else:
        frame_ancestors = "frame-ancestors 'self' https://admin.shopify.com;"
    if script_nonce is None:
        return frame_ancestors
    # Inside the Shopify admin the page also loads App Bridge from Shopify's CDN.
    script_hosts = " https://cdn.shopify.com" if embedded else ""
    return (
        "default-src 'self'; "
        f"script-src 'nonce-{script_nonce}'{script_hosts}; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "form-action 'self'; "
        f"{frame_ancestors}"
    )


def _app_bridge_head(api_key: str, script_nonce: str) -> str:
    """App Bridge must be the first script in <head>, after the shopify-api-key meta tag."""
    return (
        f'<meta name="shopify-api-key" content="{html.escape(api_key, quote=True)}" />\n'
        f'<script src="{APP_BRIDGE_SRC}" nonce="{script_nonce}"></script>\n'
    )


async def _connect_shop_with_id_token(shop: str, id_token: str) -> None:
    """Token exchange: store an expiring offline token for a newly installed shop."""
    api_key, api_secret, _, _ = _get_shopify_config()
    token_data = await exchange_id_token_for_offline_token(
        shop_domain=shop,
        id_token=id_token,
        api_key=api_key,
        api_secret=api_secret,
    )
    expires_at = (
        time.time() + float(token_data["expires_in"])
        if token_data.get("expires_in") is not None
        else None
    )
    upsert_shop(
        shop_domain=shop,
        access_token=token_data["access_token"],
        scopes=token_data.get("scope") or SHOPIFY_SCOPES,
        billing_plan="free",
        refresh_token=token_data.get("refresh_token"),
        expires_at=expires_at,
    )
    _evict_shop_cache(shop)


def _render_connect_html(api_key: str, script_nonce: str) -> str:
    """First open after a Shopify-managed install: swap the ID token for store access, then reload."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
{_app_bridge_head(api_key, script_nonce)}<title>StockWise AI — Connecting your store</title>
<style>
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0e1117; color: #e6edf3; display: grid; place-items: center; min-height: 100vh; }}
  .box {{ text-align: center; max-width: 420px; padding: 24px; }}
  .muted {{ color: #8b949e; }}
</style>
</head>
<body>
<div class="box">
  <h2>Connecting StockWise AI to your store…</h2>
  <p id="status" class="muted">This only happens the first time you open the app.</p>
</div>
<script nonce="{script_nonce}">
(async () => {{
  const status = document.getElementById('status');
  try {{
    const token = await window.shopify.idToken();
    const res = await fetch('/shopify/session/exchange', {{
      method: 'POST',
      headers: {{ 'Authorization': 'Bearer ' + token }}
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Connection failed.');
    window.location.reload();
  }} catch (err) {{
    status.textContent = 'Could not connect to your store (' + ((err && err.message) || 'unknown error') +
      '). Please reload this page.';
  }}
}})();
</script>
</body>
</html>"""


def _render_dashboard_html(
    recs: list[InventoryRecommendation],
    mode_label: str,
    notice: str | None,
    active_shop: str,
    is_installed: bool,
    billing_plan: str = "free",
    script_nonce: str = "",
    api_key: str = "",
) -> str:
    """Render a clean, modern dark-theme merchant dashboard HTML page."""
    critical = sum(1 for r in recs if r.risk_level == "CRITICAL")
    overstock = sum(1 for r in recs if r.risk_level == "OVERSTOCK")
    reorder_units = sum(int(r.suggested_reorder_qty) for r in recs)

    risk_colors = {
        "CRITICAL": "#ff4d4f",
        "HIGH": "#faad14",
        "OVERSTOCK": "#52c41a",
        "HEALTHY": "#38bdf8",
    }

    rows_html = []
    for r in recs:
        color = risk_colors.get(r.risk_level, "#94a3b8")
        dos = f"{r.days_of_supply:.1f}d" if r.days_of_supply is not None else "∞"
        search_key = html.escape(f"{r.product_id} {r.product_name}".lower())
        risk_attr = html.escape(r.risk_level)
        rows_html.append(
            f"<tr data-risk='{risk_attr}' data-search='{search_key}'>"
            f"<td><strong>{html.escape(str(r.product_id))}</strong><br>"
            f"<span class='muted'>{html.escape(str(r.product_name))}</span></td>"
            f"<td><span class='badge' style='border-color:{color};color:{color};'>"
            f"{risk_attr}</span></td>"
            f"<td class='num'>{int(r.current_stock):,}</td>"
            f"<td class='num'>{r.forecast_7d_units:.1f}</td>"
            f"<td class='num'>{r.forecast_30d_units:.1f}</td>"
            f"<td class='num'>{dos}</td>"
            f"<td class='num'><strong>{int(r.suggested_reorder_qty):,}</strong></td>"
            f"<td class='muted'>{html.escape(str(r.forecast_model_used))} "
            f"(MAE {r.model_mae:.2f})</td>"
            "</tr>"
        )

    # Installed stores run inside the Shopify admin with App Bridge; the demo doesn't.
    embedded = bool(is_installed and api_key)
    if embedded:
        po_button = "<button id='po-download' type='button' class='btn'>Download Supplier PO CSV</button>"
    else:
        po_button = "<a class='btn' href='/shopify/app/po.csv?demo=true'>Download Supplier PO CSV</a>"
    notice_html = (
        f"<div class='notice'>{html.escape(notice)}</div>" if notice else ""
    )
    if is_installed and billing_plan == "pro":
        plan_pill = "<span class='pill pill-pro'>Pro Plan Active</span>"
        upgrade_btn = "<span class='btn btn-active'>Pro Active ($19/mo)</span>"
    elif is_installed:
        plan_pill = "<span class='pill'>Free Plan · Up to 15 SKUs</span>"
        upgrade_btn = (
            "<button id='upgrade-btn' type='button' class='btn btn-primary'>"
            "Upgrade to Pro ($19/mo · 14-day free trial)</button>"
        )
    else:
        plan_pill = ""
        upgrade_btn = "<a class='btn btn-primary' href='/shopify/app?demo=true'>Refresh Demo</a>"
    docs_link = "" if is_production() else ' · <a href="/docs">API Docs</a>'
    shop_js = _js_string(active_shop)
    demo_js = "false" if is_installed else "true"
    app_bridge_tags = _app_bridge_head(api_key, script_nonce) if embedded else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
{app_bridge_tags}<title>StockWise AI — Shopify Inventory Intelligence</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0e1117;
    --panel: #161b26;
    --border: #262f40;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #6366f1;
    --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 8px 0; font-size: 1.08rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .pill {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem;
    background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35); color: var(--accent);
    margin-left: 8px; vertical-align: middle;
  }}
  .pill-pro {{
    background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.45); color: var(--ok);
  }}
  .actions {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .btn {{
    display: inline-flex; align-items: center; padding: 9px 15px; border-radius: 8px;
    font-weight: 600; font-size: 0.88rem; text-decoration: none; cursor: pointer;
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
  }}
  .btn-primary {{
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    border: none; color: #fff;
  }}
  .btn-active {{
    background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.45); color: var(--ok);
    cursor: default;
  }}
  .notice {{
    background: rgba(250, 173, 20, 0.10); border: 1px solid rgba(250, 173, 20, 0.35);
    color: #fde68a; padding: 12px 16px; border-radius: 10px; margin-bottom: 18px; font-size: 0.9rem;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .card-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card-val {{ font-size: 1.75rem; font-weight: 700; margin-top: 6px; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px;
  }}
  .input, .select {{
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 9px 12px; border-radius: 8px; font-size: 0.88rem;
  }}
  .input {{ flex: 1 1 240px; }}
  .table-wrap {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    overflow-x: auto; margin-bottom: 22px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 12px 14px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    border: 1px solid; font-size: 0.74rem; font-weight: 700;
  }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 12px 0; }}
  .chip {{
    background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.28);
    color: var(--accent); padding: 5px 10px; border-radius: 999px;
    font-size: 0.8rem; cursor: pointer;
  }}
  .ask-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .ai-output {{
    margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border);
    font-size: 0.9rem; display: none;
  }}
  .ai-output ul {{ margin: 6px 0 10px 0; padding-left: 20px; }}
  footer {{
    margin-top: 22px; color: var(--muted); font-size: 0.82rem;
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px;
  }}
  footer a {{ color: var(--accent); text-decoration: none; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>StockWise AI <span class="pill">{html.escape(mode_label)}</span>{plan_pill}</h1>
      <div class="subtitle">Honest 7-day &amp; 30-day ML demand forecasts · Privacy-first · Zero customer PII stored</div>
    </div>
    <div class="actions">
      {po_button}
      {upgrade_btn}
    </div>
  </header>

  {notice_html}
  <div id="billing-status" class="notice" style="display:none;"></div>

  <section class="kpis">
    <div class="card">
      <div class="card-label">Tracked SKUs</div>
      <div class="card-val">{len(recs)}</div>
    </div>
    <div class="card">
      <div class="card-label">Critical Stockout Risk</div>
      <div class="card-val" style="color:#ff4d4f;">{critical}</div>
    </div>
    <div class="card">
      <div class="card-label">Overstock SKUs</div>
      <div class="card-val" style="color:#52c41a;">{overstock}</div>
    </div>
    <div class="card">
      <div class="card-label">Suggested Reorder Units</div>
      <div class="card-val" style="color:#38bdf8;">{reorder_units:,}</div>
    </div>
  </section>

  <section class="toolbar">
    <input id="sku-search" class="input" type="search" placeholder="Search by SKU or product name..." />
    <select id="risk-filter" class="select">
      <option value="ALL">All Risk Tiers</option>
      <option value="CRITICAL">CRITICAL</option>
      <option value="HIGH">HIGH</option>
      <option value="OVERSTOCK">OVERSTOCK</option>
      <option value="HEALTHY">HEALTHY</option>
    </select>
    <span id="visible-count" class="muted">{len(recs)} shown</span>
  </section>

  <section class="table-wrap">
    <table id="sku-table">
      <thead>
        <tr>
          <th>SKU / Product</th>
          <th>Risk</th>
          <th class="num">Stock</th>
          <th class="num">7d Forecast</th>
          <th class="num">30d Forecast</th>
          <th class="num">Days Supply</th>
          <th class="num">Reorder Qty</th>
          <th>Selected Model</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>AI Inventory Advisor</h2>
    <div class="muted">Ask a question grounded strictly in your current forecasts and stock levels (never invents figures).</div>
    <div class="chips">
      <button type="button" class="chip" data-question="Which SKUs risk stockout first?">Which SKUs risk stockout first?</button>
      <button type="button" class="chip" data-question="Summarize my top reorder priorities">Summarize my top reorder priorities</button>
      <button type="button" class="chip" data-question="Which products are overstocked?">Which products are overstocked?</button>
    </div>
    <form id="ask-form" class="ask-row">
      <input id="ai-question" class="input" type="text" maxlength="400" placeholder="e.g., How many units should I reorder this week?" required />
      <button id="ai-submit" class="btn btn-primary" type="submit">Ask Advisor</button>
    </form>
    <div id="ai-output" class="ai-output"></div>
  </section>

  <footer>
    <div>Forecasts are evaluated on a chronological holdout window (not guaranteed). Read-only access to products, inventory &amp; order quantities.</div>
    <div><a href="/shopify/privacy" target="_blank" rel="noopener">Privacy Policy</a> · <a href="/shopify/support" target="_blank" rel="noopener">Support</a>{docs_link}</div>
  </footer>
</div>
<script nonce="{script_nonce}">
// Inside the Shopify admin, every request to our server carries a fresh
// Shopify ID token from App Bridge. They last one minute, so never reuse one.
async function authHeaders() {{
  const headers = {{ 'Content-Type': 'application/json' }};
  if (window.shopify && typeof window.shopify.idToken === 'function') {{
    headers['Authorization'] = 'Bearer ' + await window.shopify.idToken();
  }}
  return headers;
}}

function filterRows() {{
  const q = (document.getElementById('sku-search').value || '').trim().toLowerCase();
  const risk = document.getElementById('risk-filter').value;
  const rows = document.querySelectorAll('#sku-table tbody tr');
  let shown = 0;
  rows.forEach((tr) => {{
    const matchRisk = risk === 'ALL' || tr.dataset.risk === risk;
    const matchText = !q || (tr.dataset.search || '').includes(q);
    const ok = matchRisk && matchText;
    tr.style.display = ok ? '' : 'none';
    if (ok) shown += 1;
  }});
  document.getElementById('visible-count').textContent = shown + ' shown';
}}

function quickAsk(text) {{
  document.getElementById('ai-question').value = text;
  askAdvisor(new Event('submit'));
}}

function escapeHtml(str) {{
  return String(str).replace(/[&<>"']/g, (c) => ({{
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }}[c]));
}}

async function askAdvisor(ev) {{
  if (ev && ev.preventDefault) ev.preventDefault();
  const qEl = document.getElementById('ai-question');
  const out = document.getElementById('ai-output');
  const btn = document.getElementById('ai-submit');
  const question = (qEl.value || '').trim();
  if (question.length < 3) return;
  btn.disabled = true;
  out.style.display = 'block';
  out.innerHTML = '<div class="muted">Analyzing your forecast table...</div>';
  try {{
    const res = await fetch('/shopify/app/ask', {{
      method: 'POST',
      headers: await authHeaders(),
      body: JSON.stringify({{ shop: {shop_js} || null, demo: {demo_js}, question }})
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Advisor request failed');
    const findings = (data.key_findings || []).map((x) => '<li>' + escapeHtml(x) + '</li>').join('');
    const actions = (data.recommended_actions || []).map((x) => '<li>' + escapeHtml(x) + '</li>').join('');
    const risks = (data.risks_and_limitations || []).map((x) => '<li>' + escapeHtml(x) + '</li>').join('');
    out.innerHTML =
      '<div><strong>' + escapeHtml(data.headline || '') + '</strong></div>' +
      (findings ? '<div class="muted" style="margin-top:8px;">Key Findings</div><ul>' + findings + '</ul>' : '') +
      (actions ? '<div class="muted">Recommended Actions</div><ul>' + actions + '</ul>' : '') +
      (risks ? '<div class="muted">Risks &amp; Limitations</div><ul>' + risks + '</ul>' : '') +
      '<div class="muted">' + escapeHtml(data.status_note || '') + '</div>';
  }} catch (err) {{
    out.innerHTML = '<div class="notice">' + escapeHtml(err.message || 'Unable to answer right now.') + '</div>';
  }} finally {{
    btn.disabled = false;
  }}
}}

async function upgradePro() {{
  const statusEl = document.getElementById('billing-status');
  if (statusEl) {{
    statusEl.style.display = 'block';
    statusEl.textContent = 'Starting Shopify Pro checkout (14-day free trial)...';
  }}
  try {{
    const res = await fetch('/shopify/billing/upgrade', {{
      method: 'POST',
      headers: await authHeaders(),
      body: JSON.stringify({{ shop: {shop_js} }})
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Billing request failed');
    // Shopify's approval page has to open in the whole window, not inside the
    // app's frame. App Bridge handles open(..., '_top') for embedded apps.
    window.open(data.confirmation_url, '_top');
  }} catch (err) {{
    const msg = (err && err.message) ? err.message : 'Unable to start subscription upgrade.';
    if (statusEl) {{
      statusEl.style.display = 'block';
      statusEl.textContent = 'Upgrade error: ' + msg;
    }}
  }}
}}

// Wired up here instead of inline handler attributes, so the page's
// Content-Security-Policy can block every script that lacks our nonce.
document.getElementById('sku-search').addEventListener('input', filterRows);
document.getElementById('risk-filter').addEventListener('change', filterRows);
document.getElementById('ask-form').addEventListener('submit', askAdvisor);
document.querySelectorAll('.chip[data-question]').forEach((chip) => {{
  chip.addEventListener('click', () => quickAsk(chip.dataset.question));
}});
const upgradeBtn = document.getElementById('upgrade-btn');
if (upgradeBtn) upgradeBtn.addEventListener('click', upgradePro);
const poBtn = document.getElementById('po-download');
if (poBtn) poBtn.addEventListener('click', downloadPurchaseOrders);

async function downloadPurchaseOrders() {{
  const statusEl = document.getElementById('billing-status');
  poBtn.disabled = true;
  try {{
    const res = await fetch('/shopify/app/po-link', {{
      method: 'POST',
      headers: await authHeaders(),
      body: JSON.stringify({{ shop: {shop_js} }})
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Download failed');
    // A normal same-site link with a one-time ticket downloads reliably inside the admin.
    const link = document.createElement('a');
    link.href = data.url;
    link.download = 'stockwise_purchase_orders.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
  }} catch (err) {{
    statusEl.style.display = 'block';
    statusEl.textContent = 'Download error: ' + ((err && err.message) || 'please try again.');
  }} finally {{
    poBtn.disabled = false;
  }}
}}
</script>
</body>
</html>"""


@router.get("/install")
def shopify_install(shop: str = Query(..., description="Merchant *.myshopify.com domain")) -> RedirectResponse:
    """Start Shopify OAuth installation flow with CSRF state signing."""
    clean_shop = shop.strip().lower()
    if not is_valid_shop_domain(clean_shop):
        raise HTTPException(
            status_code=400,
            detail="Invalid shop domain. Expected a valid *.myshopify.com hostname.",
        )

    api_key, api_secret, app_url, _ = _get_shopify_config()
    if not api_key or not api_secret:
        raise HTTPException(
            status_code=503,
            detail="Shopify App credentials (SHOPIFY_API_KEY / SHOPIFY_API_SECRET) are not configured yet.",
        )

    state = _sign_state(clean_shop, api_secret)
    params = urlencode(
        {
            "client_id": api_key,
            "scope": SHOPIFY_SCOPES,
            "redirect_uri": f"{app_url}/shopify/callback",
            "state": state,
        }
    )
    return RedirectResponse(url=f"https://{clean_shop}/admin/oauth/authorize?{params}", status_code=302)


@router.get("/callback")
async def shopify_callback(request: Request) -> RedirectResponse:
    """Validate OAuth HMAC + state, exchange auth code for offline token, and persist."""
    api_key, api_secret, _, _ = _get_shopify_config()
    if not api_key or not api_secret:
        raise HTTPException(
            status_code=503,
            detail="Shopify App credentials are not configured on the server.",
        )

    params = dict(request.query_params)
    shop = params.get("shop", "").strip().lower()
    code = params.get("code", "").strip()
    state = params.get("state", "").strip()

    if not is_valid_shop_domain(shop):
        raise HTTPException(status_code=400, detail="Invalid Shopify shop domain.")
    if not code or not state:
        raise HTTPException(status_code=400, detail="Missing OAuth code or state parameter.")
    if not _verify_state(state, shop, api_secret):
        raise HTTPException(status_code=401, detail="Invalid or expired OAuth state token.")
    if not verify_oauth_hmac(params, api_secret):
        raise HTTPException(status_code=401, detail="Invalid Shopify OAuth HMAC signature.")

    try:
        token_data = await exchange_code_for_expiring_token(
            shop_domain=shop,
            code=code,
            api_key=api_key,
            api_secret=api_secret,
        )
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        logger.warning("Shopify token exchange failed for %s: %s", shop, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    expires_at = (
        time.time() + float(token_data["expires_in"])
        if token_data.get("expires_in") is not None
        else None
    )
    upsert_shop(
        shop_domain=shop,
        access_token=token_data["access_token"],
        scopes=token_data.get("scope") or SHOPIFY_SCOPES,
        billing_plan="free",
        refresh_token=token_data.get("refresh_token"),
        expires_at=expires_at,
    )
    _evict_shop_cache(shop)
    # Back into the Shopify admin, which reopens the app with a fresh signed launch.
    return RedirectResponse(url=_embedded_app_url(shop, api_key), status_code=302)


@router.post("/session/exchange")
async def shopify_session_exchange(request: Request) -> dict[str, Any]:
    """Connect a store installed through Shopify-managed installation.

    The page sends the App Bridge ID token as a Bearer token; we verify it and
    trade it for an expiring offline access token (token exchange).
    """
    bearer = _bearer_token(request)
    shop = _shop_from_id_token(bearer)
    if shop is None or bearer is None:
        raise HTTPException(status_code=401, detail="Open StockWise AI from your Shopify admin.")
    if get_shop(shop) is None:
        try:
            await _connect_shop_with_id_token(shop, bearer)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.warning("Shopify token exchange failed for %s: %s", shop, exc)
            raise HTTPException(status_code=502, detail="Shopify didn't confirm access. Please try again.") from exc
    if get_shop(shop) is None:
        raise HTTPException(status_code=500, detail="Store connection could not be saved.")
    return {"connected": True, "shop": shop}


@router.get("/app", response_class=HTMLResponse)
async def shopify_app_dashboard(
    request: Request,
    shop: str | None = Query(default=None),
    demo: bool = Query(default=False),
) -> HTMLResponse:
    """Render embedded-friendly Shopify merchant demand forecasting dashboard."""
    clean_shop = _clean_shop(shop)
    authorized = bool(not demo and clean_shop and _request_is_authorized_for_shop(request, clean_shop))
    api_key, _, _, _ = _get_shopify_config()
    script_nonce = secrets.token_urlsafe(16)

    if authorized and api_key and get_shop(clean_shop) is None:
        # Opened from the admin by a store we have no access token for yet
        # (Shopify-managed install). Shopify puts a fresh ID token in the URL;
        # trade it now, or let the page fetch one through App Bridge.
        id_token = request.query_params.get("id_token")
        if id_token and _shop_from_id_token(id_token) == clean_shop:
            try:
                await _connect_shop_with_id_token(clean_shop, id_token)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                logger.warning("Token exchange on launch failed for %s: %s", clean_shop, exc)
        if get_shop(clean_shop) is None:
            return HTMLResponse(
                content=_render_connect_html(api_key, script_nonce),
                status_code=200,
                headers={
                    "Content-Security-Policy": _build_shopify_csp_header(
                        clean_shop, script_nonce, embedded=True
                    )
                },
            )

    recs, _, mode_label, notice, active_shop = await _load_shop_or_demo_data(
        shop=clean_shop, demo=demo, authorized=authorized
    )
    shop_record = get_shop(active_shop) if authorized else None
    is_installed = shop_record is not None
    billing_plan = str((shop_record or {}).get("billing_plan") or "free")

    if is_installed:
        try:
            access_token = await _get_valid_access_token(active_shop)
            if access_token:
                sub_info = await fetch_active_subscription_plan(active_shop, access_token)
                billing_plan = str(sub_info.get("plan") or "free")
                if billing_plan != str((shop_record or {}).get("billing_plan") or "free"):
                    update_shop_billing_plan(active_shop, billing_plan)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.warning("Unable to check Shopify subscription for %s: %s", active_shop, exc)

    html_body = _render_dashboard_html(
        recs=recs,
        mode_label=mode_label,
        notice=notice,
        active_shop=active_shop,
        is_installed=is_installed,
        billing_plan=billing_plan,
        script_nonce=script_nonce,
        api_key=api_key,
    )
    embedded = bool(is_installed and api_key)
    return HTMLResponse(
        content=html_body,
        status_code=200,
        headers={
            "Content-Security-Policy": _build_shopify_csp_header(
                active_shop, script_nonce, embedded=embedded
            )
        },
    )


class ShopifyAskRequest(BaseModel):
    """Request body for the embedded AI Inventory Advisor Q&A endpoint."""

    shop: str | None = None
    demo: bool = False
    question: str = Field(..., min_length=3, max_length=1000)


@router.post("/app/ask")
async def shopify_app_ask(payload: ShopifyAskRequest, request: Request) -> dict[str, Any]:
    """Answer an inventory question strictly grounded in the store's current forecasts."""
    clean_shop = _clean_shop(payload.shop)
    authorized = bool(clean_shop and _request_is_authorized_for_shop(request, clean_shop))
    recs, _, _, _, _ = await _load_shop_or_demo_data(
        shop=clean_shop, demo=payload.demo, authorized=authorized
    )
    summary = {
        "num_products": len(recs),
        "critical_count": sum(1 for r in recs if r.risk_level == "CRITICAL"),
        "overstock_count": sum(1 for r in recs if r.risk_level == "OVERSTOCK"),
        "total_forecast_30d_units": round(sum(r.forecast_30d_units for r in recs), 1),
        "total_suggested_reorder_units": sum(int(r.suggested_reorder_qty) for r in recs),
    }

    assistant, limit_note = assistant_with_daily_cap(clean_shop if authorized else "demo")

    def _run_assistant() -> dict[str, Any]:
        response = assistant.answer_inventory_question(
            question=payload.question,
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
        return await asyncio.to_thread(_run_assistant)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/app/po.csv")
async def shopify_download_po_csv(
    request: Request,
    shop: str | None = Query(default=None),
    demo: bool = Query(default=False),
) -> Response:
    """Download actionable Supplier Purchase Orders CSV for a shop or demo preview."""
    clean_shop = _clean_shop(shop)
    authorized = False
    if not demo and clean_shop:
        ticket = request.query_params.get(DOWNLOAD_TICKET_PARAM)
        if ticket is not None:
            _, api_secret, _, _ = _get_shopify_config()
            authorized = _redeem_download_ticket(ticket, clean_shop, api_secret)
        else:
            authorized = _request_is_authorized_for_shop(request, clean_shop)
    _, po_df, _, _, _ = await _load_shop_or_demo_data(
        shop=clean_shop, demo=demo, authorized=authorized
    )
    csv_bytes = po_df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="stockwise_purchase_orders.csv"'},
    )


class ShopRequest(BaseModel):
    """Request body naming the store a signed-in merchant is acting on."""

    shop: str


@router.post("/app/po-link")
async def shopify_po_download_link(payload: ShopRequest, request: Request) -> dict[str, str]:
    """Hand the signed-in merchant a one-time, 60-second link to their PO CSV."""
    clean_shop = _clean_shop(payload.shop)
    if not clean_shop:
        raise HTTPException(status_code=400, detail="Invalid Shopify shop domain.")
    if not _request_is_authorized_for_shop(request, clean_shop):
        raise HTTPException(status_code=401, detail="Open StockWise AI from your Shopify admin first.")
    _, api_secret, _, _ = _get_shopify_config()
    ticket = _mint_download_ticket(clean_shop, api_secret)
    query = urlencode({"shop": clean_shop, DOWNLOAD_TICKET_PARAM: ticket})
    return {"url": f"/shopify/app/po.csv?{query}"}


class BillingUpgradeRequest(BaseModel):
    """Request body for starting a Shopify Pro recurring subscription."""

    shop: str


@router.post("/billing/upgrade")
async def shopify_billing_upgrade(
    payload: BillingUpgradeRequest, request: Request
) -> dict[str, str]:
    """Create a $19/month StockWise AI Pro subscription with a 14-day free trial."""
    clean_shop = payload.shop.strip().lower()
    if not is_valid_shop_domain(clean_shop):
        raise HTTPException(status_code=400, detail="Invalid Shopify shop domain.")
    if not _request_is_authorized_for_shop(request, clean_shop):
        raise HTTPException(status_code=401, detail="Open StockWise AI from your Shopify admin first.")

    record = get_shop(clean_shop)
    if record is None:
        raise HTTPException(status_code=404, detail="Shop is not installed yet.")

    api_key, _, _, billing_mode = _get_shopify_config()
    try:
        access_token = await _get_valid_access_token(clean_shop)
        if billing_mode == "auto":
            # Development stores can only approve test charges; everyone else pays.
            test_charge = await fetch_is_development_store(clean_shop, access_token or "")
        else:
            test_charge = billing_mode == "test"
        confirmation_url = await create_pro_subscription(
            shop_domain=clean_shop,
            access_token=access_token or "",
            # After approving, Shopify sends the merchant back into the app in their admin.
            return_url=_embedded_app_url(clean_shop, api_key),
            test_mode=test_charge,
        )
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        logger.warning("Shopify billing upgrade failed for %s: %s", clean_shop, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {"confirmation_url": confirmation_url}


async def _validate_webhook(request: Request) -> tuple[bytes, dict[str, Any]]:
    """Read raw body, verify X-Shopify-Hmac-Sha256 signature, and parse JSON."""
    _, api_secret, _, _ = _get_shopify_config()
    raw_body = await request.body()
    hmac_header = request.headers.get("x-shopify-hmac-sha256")
    if not verify_webhook_hmac(raw_body, hmac_header, api_secret):
        raise HTTPException(status_code=401, detail="Invalid webhook HMAC signature.")
    try:
        data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        data = {}
    return raw_body, data if isinstance(data, dict) else {}


@router.post("/webhooks/app-uninstalled")
async def webhook_app_uninstalled(request: Request) -> dict[str, Any]:
    """Delete shop credentials immediately when a merchant uninstalls StockWise AI."""
    _, data = await _validate_webhook(request)
    shop = str(request.headers.get("x-shopify-shop-domain") or data.get("domain") or "").strip().lower()
    _evict_shop_cache(shop)
    deleted = delete_shop(shop) if shop else False
    return {"status": "ok", "topic": "app/uninstalled", "deleted": deleted}


@router.post("/webhooks/customers-data-request")
async def webhook_customers_data_request(request: Request) -> dict[str, str]:
    """Mandatory GDPR webhook: StockWise AI stores zero customer PII."""
    await _validate_webhook(request)
    return {
        "status": "ok",
        "topic": "customers/data_request",
        "note": "No customer personal data is stored by StockWise AI.",
    }


@router.post("/webhooks/customers-redact")
async def webhook_customers_redact(request: Request) -> dict[str, str]:
    """Mandatory GDPR webhook: acknowledge redaction (zero customer PII stored)."""
    await _validate_webhook(request)
    return {
        "status": "ok",
        "topic": "customers/redact",
        "note": "No customer personal data is stored by StockWise AI.",
    }


@router.post("/webhooks/shop-redact")
async def webhook_shop_redact(request: Request) -> dict[str, Any]:
    """Mandatory GDPR webhook: erase all shop tokens/records on shop redaction."""
    _, data = await _validate_webhook(request)
    shop = str(request.headers.get("x-shopify-shop-domain") or data.get("shop_domain") or "").strip().lower()
    _evict_shop_cache(shop)
    deleted = delete_shop(shop) if shop else False
    return {"status": "ok", "topic": "shop/redact", "deleted": deleted}


@router.get("/privacy", response_class=HTMLResponse)
def shopify_privacy_policy() -> HTMLResponse:
    """Public privacy policy required by the Shopify App Store."""
    page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>StockWise AI — Privacy Policy</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0e1117; color: #e2e8f0; max-width: 780px; margin: 40px auto;
         padding: 0 20px; line-height: 1.65; }
  h1, h2 { color: #38bdf8; }
  a { color: #38bdf8; }
  ul { padding-left: 20px; }
</style>
</head>
<body>
  <h1>StockWise AI — Privacy Policy</h1>
  <p><strong>Effective Date:</strong> December 20, 2026</p>
  <p>StockWise AI is a privacy-first inventory intelligence and demand forecasting app for Shopify merchants.</p>
  <h2>1. Data We Access (Read-Only)</h2>
  <ul>
    <li>Product catalog &amp; SKU inventory levels (<code>read_products</code>, <code>read_inventory</code>).</li>
    <li>Historical order line-item dates, SKUs, and quantities (<code>read_orders</code>) for demand forecasting.</li>
    <li>Your Shopify shop domain and offline OAuth access token to keep the app connected.</li>
  </ul>
  <h2>2. Zero Customer PII Stored</h2>
  <p>We do <strong>not</strong> store customer names, email addresses, shipping addresses, phone numbers, or payment details. All forecasts are computed strictly on aggregated daily SKU sales quantities in memory.</p>
  <h2>3. Data Retention &amp; Deletion</h2>
  <p>Upon app uninstall (<code>app/uninstalled</code>) or a Shopify <code>shop/redact</code> request, your shop domain and access token are deleted immediately from our database. We also comply with Shopify's <code>customers/data_request</code> and <code>customers/redact</code> webhooks.</p>
  <h2>4. Contact</h2>
  <p>For privacy inquiries, visit our <a href="/shopify/support">Support page</a>.</p>
</body>
</html>"""
    return HTMLResponse(content=page, status_code=200)


@router.get("/support", response_class=HTMLResponse)
def shopify_support_page() -> HTMLResponse:
    """Public merchant support and FAQ page for the Shopify App Store."""
    page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>StockWise AI — Merchant Support</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0e1117; color: #e2e8f0; max-width: 780px; margin: 40px auto;
         padding: 0 20px; line-height: 1.65; }
  h1, h2 { color: #38bdf8; }
  a { color: #38bdf8; }
</style>
</head>
<body>
  <h1>StockWise AI — Support &amp; FAQ</h1>
  <h2>Why does my new store show Demo Preview?</h2>
  <p>Honest ML forecasting needs at least 60 days of daily order history per tracked SKU. New stores automatically display a built-in Shopify demo preview so you can explore reorder math and Supplier PO exports right away.</p>
  <h2>Are demand forecasts guaranteed?</h2>
  <p>No. Every SKU is benchmarked chronologically on a holdout window so you can see the historical error (MAE) alongside transparent safety-stock assumptions.</p>
  <h2>Billing &amp; Free Trial</h2>
  <p>StockWise AI Pro is $19/month with a 14-day free trial handled securely through Shopify Billing. Uninstalling the app cancels recurring billing automatically.</p>
  <p><a href="/shopify/app?demo=true">Open Demo Dashboard</a> · <a href="/shopify/privacy">Privacy Policy</a></p>
</body>
</html>"""
    return HTMLResponse(content=page, status_code=200)
