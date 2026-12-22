"""Shopify Admin API sync, HMAC security helpers, and Billing GraphQL client.

Security design:
- Strict regex validation on *.myshopify.com domains prevents SSRF / open redirects.
- Constant-time HMAC verification (hmac.compare_digest) for OAuth and webhooks.
- Zero customer PII is extracted or retained from orders (only date, SKU, quantity).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
import pandas as pd

from utils.data_loader import clean_sales_data

SHOPIFY_API_VERSION = "2026-10"
SHOP_DOMAIN_REGEX = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9-]*\.myshopify\.com$")

# ID tokens (a.k.a. session tokens) are compact JWS: three base64url segments, no padding.
_JWT_SEGMENT_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
# Seconds of clock difference tolerated between Shopify and this server on exp/nbf.
ID_TOKEN_LEEWAY_SECONDS = 5
TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange"
ID_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:id_token"
OFFLINE_TOKEN_TYPE = "urn:shopify:params:oauth:token-type:offline-access-token"


def is_valid_shop_domain(shop: str) -> bool:
    """Return True only for canonical *.myshopify.com hostnames (prevents SSRF)."""
    if not isinstance(shop, str):
        return False
    return bool(SHOP_DOMAIN_REGEX.fullmatch(shop.strip()))


def _b64url_decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def verify_id_token(
    token: str | None,
    api_key: str,
    api_secret: str,
    now: float | None = None,
) -> str | None:
    """Check a Shopify ID token (App Bridge session token) and return its shop.

    Follows Shopify's rules: HS256 signed with the app's client secret; exp in
    the future; nbf in the past; aud is our client ID; dest is the store's
    https origin and iss is that origin plus /admin. Returns the
    *.myshopify.com domain, or None if anything is off.
    """
    if not token or not api_key or not api_secret:
        return None
    parts = token.split(".")
    if len(parts) != 3 or not all(_JWT_SEGMENT_REGEX.fullmatch(p) for p in parts):
        return None
    header_b64, payload_b64, signature_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64))
        payload = json.loads(_b64url_decode(payload_b64))
        signature = _b64url_decode(signature_b64)
    except (ValueError, binascii.Error, UnicodeDecodeError):
        return None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        return None
    # Only HS256. Rejecting everything else blocks "alg: none" and key-confusion tricks.
    if header.get("alg") != "HS256":
        return None
    expected = hmac.new(
        api_secret.encode("utf-8"),
        f"{header_b64}.{payload_b64}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(expected, signature):
        return None

    current = time.time() if now is None else now
    try:
        exp = float(payload["exp"])
        nbf = float(payload["nbf"])
    except (KeyError, TypeError, ValueError):
        return None
    if exp <= current - ID_TOKEN_LEEWAY_SECONDS or nbf > current + ID_TOKEN_LEEWAY_SECONDS:
        return None

    aud = payload.get("aud")
    if not (aud == api_key or (isinstance(aud, list) and api_key in aud)):
        return None

    dest = str(payload.get("dest") or "")
    if not dest.startswith("https://"):
        return None
    shop = dest[len("https://"):].lower()
    if not is_valid_shop_domain(shop) or dest.lower() != f"https://{shop}":
        return None
    if str(payload.get("iss") or "").lower() != f"https://{shop}/admin":
        return None
    return shop


def verify_oauth_hmac(query_params: Mapping[str, str], api_secret: str) -> bool:
    """Verify Shopify OAuth callback HMAC-SHA256 hex digest using constant-time comparison."""
    if not api_secret:
        return False
    provided_hmac = str(query_params.get("hmac", "")).strip()
    if not provided_hmac:
        return False

    filtered_pairs = sorted(
        (str(k), str(v))
        for k, v in query_params.items()
        if k not in {"hmac", "signature"}
    )
    message = urlencode(filtered_pairs, doseq=True)
    digest = hmac.new(
        api_secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(digest, provided_hmac)


def verify_webhook_hmac(
    raw_body: bytes,
    hmac_header: str | None,
    api_secret: str,
) -> bool:
    """Verify Shopify X-Shopify-Hmac-Sha256 Base64 signature in constant time."""
    if not api_secret or not hmac_header:
        return False
    digest = base64.b64encode(
        hmac.new(
            api_secret.encode("utf-8"),
            raw_body,
            hashlib.sha256,
        ).digest()
    ).decode("utf-8")
    return hmac.compare_digest(digest, hmac_header.strip())


def build_panel_from_shopify_admin_payload(
    products_json: list[dict[str, Any]],
    orders_json: list[dict[str, Any]],
    default_lead_time_days: int = 7,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert Shopify Admin REST /products.json + /orders.json into a clean daily SKU panel.

    - Skips digital / untracked variants (inventory_management is None or empty).
    - Excludes cancelled orders (cancelled_at is truthy).
    - Aggregates daily units_sold per SKU and fills zero-sales calendar days.
    - Retains zero customer PII (no names, emails, addresses, or phone numbers).
    """
    product_map: dict[str, dict[str, Any]] = {}
    untracked_skipped = 0

    for product in products_json:
        title = str(product.get("title") or "").strip()
        category = str(product.get("product_type") or "Shopify").strip() or "Shopify"
        vendor = str(product.get("vendor") or "Default Supplier").strip() or "Default Supplier"

        for variant in product.get("variants") or []:
            sku = str(variant.get("sku") or "").strip()
            if not sku:
                continue
            inv_mgmt = variant.get("inventory_management")
            if not inv_mgmt or str(inv_mgmt).strip().lower() == "none":
                untracked_skipped += 1
                continue

            variant_title = str(variant.get("title") or "").strip()
            full_name = (
                f"{title} - {variant_title}"
                if variant_title and variant_title.lower() != "default title"
                else (title or sku)
            )
            try:
                current_stock = max(0, int(variant.get("inventory_quantity") or 0))
            except (TypeError, ValueError):
                current_stock = 0
            try:
                unit_price = max(0.0, float(variant.get("price") or 0.0))
            except (TypeError, ValueError):
                unit_price = 0.0

            product_map[sku] = {
                "product_name": full_name,
                "category": category,
                "supplier_name": vendor,
                "current_stock": current_stock,
                "unit_price": unit_price,
                "unit_cost": 0.0,
                "lead_time_days": int(default_lead_time_days),
                "moq": 1,
                "case_pack_size": 1,
            }

    order_rows: list[dict[str, Any]] = []
    cancelled_excluded = 0
    unmatched_skus: set[str] = set()

    for order in orders_json:
        if order.get("cancelled_at"):
            cancelled_excluded += 1
            continue
        created_at = order.get("created_at")
        parsed_dt = pd.to_datetime(created_at, errors="coerce", utc=True)
        if pd.isna(parsed_dt):
            continue
        day_ts = parsed_dt.tz_convert(None).normalize()

        for item in order.get("line_items") or []:
            sku = str(item.get("sku") or "").strip()
            if not sku:
                continue
            if sku not in product_map:
                unmatched_skus.add(sku)
                continue
            try:
                qty = max(0, int(item.get("quantity") or 0))
            except (TypeError, ValueError):
                qty = 0
            order_rows.append({"sku": sku, "date": day_ts, "units_sold": qty})

    meta_report: dict[str, Any] = {
        "tracked_skus": len(product_map),
        "untracked_skus_skipped": untracked_skipped,
        "cancelled_orders_excluded": cancelled_excluded,
        "matched_skus": 0,
        "unmatched_order_skus": sorted(unmatched_skus),
        "total_daily_rows": 0,
    }

    if not product_map or not order_rows:
        return pd.DataFrame(), meta_report

    orders_df = pd.DataFrame(order_rows)
    daily_df = (
        orders_df.groupby(["sku", "date"], as_index=False)["units_sold"].sum()
    )

    min_date = daily_df["date"].min()
    max_date = daily_df["date"].max()
    full_calendar = pd.date_range(min_date, max_date, freq="D")

    matched_skus = sorted(daily_df["sku"].unique())
    frames: list[pd.DataFrame] = []
    for sku in matched_skus:
        info = product_map[sku]
        sku_series = (
            daily_df.loc[daily_df["sku"] == sku, ["date", "units_sold"]]
            .set_index("date")
            .reindex(full_calendar, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )
        sku_series["product_id"] = sku
        for col, val in info.items():
            sku_series[col] = val
        frames.append(sku_series)

    panel_df = pd.concat(frames, ignore_index=True)
    cleaned_df, _ = clean_sales_data(panel_df, aggregate_order_rows=False)

    meta_report["matched_skus"] = len(matched_skus)
    meta_report["total_daily_rows"] = int(len(cleaned_df))
    return cleaned_df, meta_report


def _parse_token_response(payload: dict[str, Any], default_scopes: str = "") -> dict[str, Any]:
    """Normalize Shopify OAuth access_token response payload."""
    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Shopify OAuth response did not include an access_token.")
    refresh_raw = payload.get("refresh_token")
    refresh_token = str(refresh_raw).strip() if refresh_raw else None
    expires_raw = payload.get("expires_in")
    try:
        expires_in = float(expires_raw) if expires_raw is not None else None
    except (TypeError, ValueError):
        expires_in = None
    scopes = str(payload.get("scope") or default_scopes)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_in": expires_in,
        "scope": scopes,
    }


async def exchange_code_for_expiring_token(
    shop_domain: str,
    code: str,
    api_key: str,
    api_secret: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Exchange OAuth authorization code for a Shopify expiring offline token (expiring=1)."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/oauth/access_token"
    form_data = {
        "client_id": api_key,
        "client_secret": api_secret,
        "code": code,
        "expiring": "1",
    }

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        resp = await active_client.post(endpoint, data=form_data)
    finally:
        if owns_client:
            await active_client.aclose()

    if resp.status_code != 200:
        raise RuntimeError(
            f"Shopify token exchange failed (HTTP {resp.status_code})."
        )
    return _parse_token_response(resp.json())


async def exchange_id_token_for_offline_token(
    shop_domain: str,
    id_token: str,
    api_key: str,
    api_secret: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Token exchange: trade an App Bridge ID token for an expiring offline token.

    This is how an app installed through Shopify-managed installation gets its
    access token, with no OAuth redirect.
    """
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/oauth/access_token"
    form_data = {
        "client_id": api_key,
        "client_secret": api_secret,
        "grant_type": TOKEN_EXCHANGE_GRANT,
        "subject_token": id_token,
        "subject_token_type": ID_TOKEN_TYPE,
        "requested_token_type": OFFLINE_TOKEN_TYPE,
        "expiring": "1",
    }

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        resp = await active_client.post(endpoint, data=form_data)
    finally:
        if owns_client:
            await active_client.aclose()

    if resp.status_code != 200:
        raise RuntimeError(f"Shopify token exchange failed (HTTP {resp.status_code}).")
    return _parse_token_response(resp.json())


async def refresh_shop_access_token(
    shop_domain: str,
    refresh_token: str,
    api_key: str,
    api_secret: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Rotate a Shopify expiring offline access token using its refresh_token."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/oauth/access_token"
    form_data = {
        "client_id": api_key,
        "client_secret": api_secret,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        resp = await active_client.post(endpoint, data=form_data)
    finally:
        if owns_client:
            await active_client.aclose()

    if resp.status_code != 200:
        raise RuntimeError(
            f"Shopify token refresh failed (HTTP {resp.status_code})."
        )
    return _parse_token_response(resp.json())


async def _post_graphql(
    active_client: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    query: str,
    variables: dict[str, Any],
) -> dict[str, Any]:
    """Execute a Shopify GraphQL Admin API call and raise clear errors."""
    resp = await active_client.post(
        endpoint,
        headers=headers,
        json={"query": query, "variables": variables},
    )
    if resp.status_code >= 400:
        snippet = resp.text.strip()[:300]
        raise RuntimeError(
            f"Shopify GraphQL HTTP {resp.status_code}: {snippet or resp.reason_phrase}"
        )
    payload = resp.json()
    top_errors = payload.get("errors") or []
    if top_errors:
        messages = "; ".join(
            str(e.get("message") if isinstance(e, dict) else e) for e in top_errors
        )
        raise RuntimeError(f"Shopify GraphQL error: {messages}")
    return payload.get("data") or {}


async def fetch_shop_inventory_and_orders(
    shop_domain: str,
    access_token: str,
    days: int = 180,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch paginated products and recent orders via Shopify GraphQL Admin API (2026-10).

    Retains zero customer PII (fetches only order timestamps, cancellation flag, SKU, and qty).
    """
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/api/{SHOPIFY_API_VERSION}/graphql.json"
    headers = {
        "X-Shopify-Access-Token": access_token,
        "Content-Type": "application/json",
    }
    created_min_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")

    products_query = """
    query StockWiseProducts($cursor: String) {
      products(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          title
          productType
          vendor
          variants(first: 100) {
            nodes {
              title
              sku
              price
              inventoryQuantity
              inventoryItem { tracked }
            }
          }
        }
      }
    }
    """

    orders_query = """
    query StockWiseOrders($cursor: String, $query: String!) {
      orders(first: 100, after: $cursor, query: $query) {
        pageInfo { hasNextPage endCursor }
        nodes {
          createdAt
          cancelledAt
          lineItems(first: 100) {
            nodes {
              sku
              quantity
            }
          }
        }
      }
    }
    """

    products: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=20.0)
    try:
        cursor: str | None = None
        for _ in range(10):
            data = await _post_graphql(
                active_client,
                endpoint,
                headers,
                products_query,
                {"cursor": cursor},
            )
            conn = data.get("products") or {}
            for node in conn.get("nodes") or []:
                variants_out: list[dict[str, Any]] = []
                for v in ((node.get("variants") or {}).get("nodes") or []):
                    tracked = bool((v.get("inventoryItem") or {}).get("tracked"))
                    variants_out.append(
                        {
                            "title": v.get("title"),
                            "sku": v.get("sku"),
                            "price": v.get("price"),
                            "inventory_quantity": v.get("inventoryQuantity"),
                            "inventory_management": "shopify" if tracked else None,
                        }
                    )
                products.append(
                    {
                        "title": node.get("title"),
                        "product_type": node.get("productType"),
                        "vendor": node.get("vendor"),
                        "variants": variants_out,
                    }
                )
            page_info = conn.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            if not cursor:
                break

        cursor = None
        order_filter = f"created_at:>='{created_min_date}'"
        for _ in range(20):
            data = await _post_graphql(
                active_client,
                endpoint,
                headers,
                orders_query,
                {"cursor": cursor, "query": order_filter},
            )
            conn = data.get("orders") or {}
            for node in conn.get("nodes") or []:
                line_items = ((node.get("lineItems") or {}).get("nodes") or [])
                orders.append(
                    {
                        "created_at": node.get("createdAt"),
                        "cancelled_at": node.get("cancelledAt"),
                        "line_items": [
                            {"sku": li.get("sku"), "quantity": li.get("quantity")}
                            for li in line_items
                        ],
                    }
                )
            page_info = conn.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            if not cursor:
                break
    finally:
        if owns_client:
            await active_client.aclose()

    return products, orders


async def create_pro_subscription(
    shop_domain: str,
    access_token: str,
    return_url: str,
    test_mode: bool = True,
    client: httpx.AsyncClient | None = None,
) -> str:
    """Create a $19/mo Shopify App subscription (14-day free trial) via GraphQL."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/api/{SHOPIFY_API_VERSION}/graphql.json"
    mutation = """
    mutation AppSubscriptionCreate(
      $name: String!,
      $lineItems: [AppSubscriptionLineItemInput!]!,
      $returnUrl: URL!,
      $trialDays: Int,
      $test: Boolean
    ) {
      appSubscriptionCreate(
        name: $name,
        returnUrl: $returnUrl,
        trialDays: $trialDays,
        test: $test,
        lineItems: $lineItems
      ) {
        confirmationUrl
        userErrors {
          field
          message
        }
      }
    }
    """
    variables = {
        "name": "StockWise AI Pro",
        "returnUrl": return_url,
        "trialDays": 14,
        "test": bool(test_mode),
        "lineItems": [
            {
                "plan": {
                    "appRecurringPricingDetails": {
                        "price": {"amount": 19.0, "currencyCode": "USD"},
                        "interval": "EVERY_30_DAYS",
                    }
                }
            }
        ],
    }
    headers = {
        "X-Shopify-Access-Token": access_token,
        "Content-Type": "application/json",
    }

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=20.0)
    try:
        resp = await active_client.post(
            endpoint,
            headers=headers,
            json={"query": mutation, "variables": variables},
        )
        if resp.status_code >= 400:
            snippet = resp.text.strip()[:300]
            raise RuntimeError(
                f"Shopify billing HTTP {resp.status_code}: {snippet or resp.reason_phrase}"
            )
        payload = resp.json()
    finally:
        if owns_client:
            await active_client.aclose()

    top_errors = payload.get("errors") or []
    if top_errors:
        messages = "; ".join(
            str(e.get("message") if isinstance(e, dict) else e) for e in top_errors
        )
        raise RuntimeError(f"Shopify GraphQL error: {messages}")

    result = (payload.get("data") or {}).get("appSubscriptionCreate") or {}
    errors = result.get("userErrors") or []
    if errors:
        messages = "; ".join(str(e.get("message") or e) for e in errors)
        raise RuntimeError(f"Shopify billing error: {messages}")

    confirmation_url = result.get("confirmationUrl")
    if not confirmation_url:
        raise RuntimeError("Shopify billing API did not return a confirmationUrl.")
    return str(confirmation_url)


async def fetch_is_development_store(
    shop_domain: str,
    access_token: str,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """True for Partner development stores, which can only approve test charges."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/api/{SHOPIFY_API_VERSION}/graphql.json"
    headers = {
        "X-Shopify-Access-Token": access_token,
        "Content-Type": "application/json",
    }
    query = """
    query StockWiseShopPlan {
      shop {
        plan {
          partnerDevelopment
        }
      }
    }
    """
    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        data = await _post_graphql(active_client, endpoint, headers, query, {})
    finally:
        if owns_client:
            await active_client.aclose()

    plan = ((data.get("shop") or {}).get("plan")) or {}
    if "partnerDevelopment" not in plan:
        raise RuntimeError("Shopify did not return the store's plan.")
    return bool(plan["partnerDevelopment"])


async def fetch_active_subscription_plan(
    shop_domain: str,
    access_token: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query Shopify GraphQL Admin API for active recurring app subscriptions."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    endpoint = f"https://{shop_domain}/admin/api/{SHOPIFY_API_VERSION}/graphql.json"
    headers = {
        "X-Shopify-Access-Token": access_token,
        "Content-Type": "application/json",
    }
    query = """
    query StockWiseActiveSubscriptions {
      currentAppInstallation {
        activeSubscriptions {
          id
          name
          status
          test
          trialDays
          currentPeriodEnd
        }
      }
    }
    """

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        data = await _post_graphql(active_client, endpoint, headers, query, {})
    finally:
        if owns_client:
            await active_client.aclose()

    installation = data.get("currentAppInstallation") or {}
    subscriptions = installation.get("activeSubscriptions") or []
    for sub in subscriptions:
        if str(sub.get("status") or "").upper() == "ACTIVE":
            return {
                "plan": "pro",
                "subscription_name": sub.get("name"),
                "status": "ACTIVE",
                "test": bool(sub.get("test")),
                "trial_days": int(sub.get("trialDays") or 0),
            }

    return {
        "plan": "free",
        "subscription_name": None,
        "status": None,
        "test": False,
        "trial_days": 0,
    }
