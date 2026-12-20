"""Shopify Admin API sync, HMAC security helpers, and Billing GraphQL client.

Security design:
- Strict regex validation on *.myshopify.com domains prevents SSRF / open redirects.
- Constant-time HMAC verification (hmac.compare_digest) for OAuth and webhooks.
- Zero customer PII is extracted or retained from orders (only date, SKU, quantity).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
import pandas as pd

from utils.data_loader import clean_sales_data

SHOPIFY_API_VERSION = "2026-10"
SHOP_DOMAIN_REGEX = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9-]*\.myshopify\.com$")


def is_valid_shop_domain(shop: str) -> bool:
    """Return True only for canonical *.myshopify.com hostnames (prevents SSRF)."""
    if not isinstance(shop, str):
        return False
    return bool(SHOP_DOMAIN_REGEX.fullmatch(shop.strip()))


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


def _extract_next_link(link_header: str | None) -> str | None:
    """Extract Shopify REST cursor pagination URL from the Link header."""
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            start = part.find("<")
            end = part.find(">")
            if start != -1 and end > start:
                return part[start + 1 : end]
    return None


async def fetch_shop_inventory_and_orders(
    shop_domain: str,
    access_token: str,
    days: int = 180,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch paginated products and recent orders from Shopify Admin REST API."""
    if not is_valid_shop_domain(shop_domain):
        raise ValueError(f"Invalid Shopify shop domain: {shop_domain!r}")

    headers = {
        "X-Shopify-Access-Token": access_token,
        "Accept": "application/json",
    }
    base = f"https://{shop_domain}/admin/api/{SHOPIFY_API_VERSION}"
    created_min = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

    products: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=20.0)
    try:
        next_url: str | None = f"{base}/products.json?limit=250"
        pages = 0
        while next_url and pages < 10:
            resp = await active_client.get(next_url, headers=headers)
            resp.raise_for_status()
            products.extend(resp.json().get("products") or [])
            next_url = _extract_next_link(resp.headers.get("link"))
            pages += 1

        next_url = (
            f"{base}/orders.json?status=any&limit=250"
            f"&created_at_min={created_min}"
            "&fields=id,created_at,cancelled_at,line_items"
        )
        pages = 0
        while next_url and pages < 20:
            resp = await active_client.get(next_url, headers=headers)
            resp.raise_for_status()
            orders.extend(resp.json().get("orders") or [])
            next_url = _extract_next_link(resp.headers.get("link"))
            pages += 1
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
