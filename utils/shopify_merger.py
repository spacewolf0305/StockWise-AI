"""1-click Shopify Orders + Products CSV/Excel merger for StockWise AI.

Real Shopify merchants export two separate files:
1. Products CSV (modern `URL handle`/`SKU`/`Inventory quantity` OR classic
   `Handle`/`Variant SKU`/`Variant Inventory Qty`) — holds current stock,
   wholesale cost, vendor, and retail price, with blank variant metadata rows.
2. Orders CSV (`Created at`, `Lineitem sku`, `Lineitem quantity`, optional
   `Cancelled at`) — holds historical transaction timestamps and quantities.

This module merges both exports cleanly into a single StockWise-ready daily
panel with variant inheritance, digital/untracked SKU skipping, cancelled order
exclusion, continuous zero-sales calendar reindexing, and a full audit report.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd

from utils.data_loader import (
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_SUPPLIER_NAME,
    CleaningReport,
    DataValidationError,
    FileSource,
    _normalize_header,
    clean_sales_data,
    load_tabular_file,
)


@dataclass(frozen=True)
class ShopifyMergeReport:
    """Audit summary describing what happened while merging Orders + Products exports."""

    products_rows_read: int
    tracked_skus_found: int
    untracked_skus_skipped: int
    order_rows_read: int
    cancelled_rows_excluded: int
    matched_skus: int
    unmatched_order_skus: tuple[str, ...]
    date_start: str
    date_end: str
    final_daily_rows: int
    # Extra line items whose order date / cancellation was filled in from their order.
    order_level_fields_filled: int = 0
    # Order lines whose SKU only matched after ignoring case and stray spaces.
    order_lines_sku_normalized: int = 0
    # Tracked SKUs with no cost price; their PO lines show a blank cost.
    skus_missing_cost: tuple[str, ...] = ()


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the first DataFrame column matching any candidate alias (normalized)."""
    norm_to_orig = {_normalize_header(col): col for col in df.columns}
    for cand in candidates:
        key = _normalize_header(cand)
        if key in norm_to_orig:
            return norm_to_orig[key]
    return None


def _compose_variant_name(base_title: str, option_values: list[str]) -> str:
    """Build a readable product display name incorporating non-default variant options."""
    cleaned_opts = [
        opt for opt in option_values if opt and opt.lower() != "default title"
    ]
    if not cleaned_opts:
        return base_title
    return f"{base_title} ({' / '.join(cleaned_opts)})"


def parse_shopify_products_csv(
    source: FileSource,
    filename: str | None = None,
    skip_untracked: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse modern or classic Shopify Products exports into a clean SKU catalog.

    Automatically forward-fills blank Title, Vendor, and Category/Type rows
    within each product handle group, builds readable variant names from
    Option1/2/3 values, and optionally skips digital/untracked SKUs.
    """
    raw_df = load_tabular_file(source, filename=filename)
    products_rows_read = len(raw_df)

    handle_col = _find_column(raw_df, ("URL handle", "Handle"))
    sku_col = _find_column(raw_df, ("SKU", "Variant SKU"))
    inv_col = _find_column(
        raw_df,
        ("Inventory quantity", "Variant Inventory Qty", "On hand", "Available"),
    )

    if sku_col is None or inv_col is None:
        raise DataValidationError(
            "Products export is missing required Shopify columns. "
            "Expected SKU ('SKU' or 'Variant SKU') and Inventory ('Inventory quantity' or 'Variant Inventory Qty')."
        )

    title_col = _find_column(raw_df, ("Title", "Product title"))
    vendor_col = _find_column(raw_df, ("Vendor", "Supplier"))
    type_col = _find_column(raw_df, ("Type", "Product category", "Category"))
    price_col = _find_column(raw_df, ("Price", "Variant Price"))
    cost_col = _find_column(raw_df, ("Cost per item", "Unit cost", "Cost"))
    opt_cols = [
        col
        for col in (
            _find_column(raw_df, ("Option1 value", "Option1 Value")),
            _find_column(raw_df, ("Option2 value", "Option2 Value")),
            _find_column(raw_df, ("Option3 value", "Option3 Value")),
        )
        if col is not None
    ]

    work = pd.DataFrame(index=raw_df.index)
    work["handle"] = (
        raw_df[handle_col].astype("string").str.strip().replace("", pd.NA)
        if handle_col is not None
        else pd.Series(pd.NA, index=raw_df.index, dtype="string")
    )
    work["title"] = (
        raw_df[title_col].astype("string").str.strip().replace("", pd.NA)
        if title_col is not None
        else pd.Series(pd.NA, index=raw_df.index, dtype="string")
    )
    work["vendor"] = (
        raw_df[vendor_col].astype("string").str.strip().replace("", pd.NA)
        if vendor_col is not None
        else pd.Series(pd.NA, index=raw_df.index, dtype="string")
    )
    work["category"] = (
        raw_df[type_col].astype("string").str.strip().replace("", pd.NA)
        if type_col is not None
        else pd.Series(pd.NA, index=raw_df.index, dtype="string")
    )
    work["sku"] = raw_df[sku_col].astype("string").str.strip().replace("", pd.NA)
    work["unit_price"] = (
        pd.to_numeric(raw_df[price_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        if price_col is not None
        else 0.0
    )
    raw_cost = (
        pd.to_numeric(raw_df[cost_col], errors="coerce")
        if cost_col is not None
        else pd.Series(float("nan"), index=raw_df.index)
    )
    work["cost_missing"] = raw_cost.isna() | (raw_cost <= 0)
    work["unit_cost"] = raw_cost.fillna(0.0).clip(lower=0.0)
    work["raw_stock"] = pd.to_numeric(raw_df[inv_col], errors="coerce")

    for i, opt_col in enumerate(opt_cols, start=1):
        work[f"opt_{i}"] = raw_df[opt_col].astype("string").str.strip().fillna("")

    # Forward-fill parent handle metadata onto blank Shopify variant rows
    if handle_col is not None:
        work["handle"] = work["handle"].ffill()
        for meta_col in ("title", "vendor", "category"):
            work[meta_col] = work.groupby("handle", dropna=False)[meta_col].ffill()
    else:
        for meta_col in ("title", "vendor", "category"):
            work[meta_col] = work[meta_col].ffill()

    # Keep only rows that have a non-empty SKU
    work = work.loc[work["sku"].notna()].copy()
    if work.empty:
        raise DataValidationError("Products export contains zero rows with a valid SKU.")

    # Skip digital / untracked rows whose Inventory quantity is blank (NaN)
    untracked_mask = work["raw_stock"].isna()
    untracked_skus_skipped = 0
    if skip_untracked:
        untracked_skus_skipped = int(untracked_mask.sum())
        work = work.loc[~untracked_mask].copy()
        if work.empty:
            raise DataValidationError(
                "No inventory-tracked physical SKUs remained in the Products export."
            )
    else:
        work["raw_stock"] = work["raw_stock"].fillna(0.0)

    display_names: list[str] = []
    opt_names = [f"opt_{i}" for i in range(1, len(opt_cols) + 1)]
    for _, row in work.iterrows():
        base_title = str(row["title"]) if pd.notna(row["title"]) else str(row["sku"])
        opts = [str(row[c]) for c in opt_names]
        display_names.append(_compose_variant_name(base_title, opts))

    catalog = pd.DataFrame(
        {
            "product_id": work["sku"].astype(str),
            "product_name": display_names,
            "category": work["category"].fillna("Uncategorized").astype(str),
            "supplier_name": work["vendor"].fillna(DEFAULT_SUPPLIER_NAME).astype(str),
            "unit_price": work["unit_price"].astype(float),
            "unit_cost": work["unit_cost"].astype(float),
            "current_stock": work["raw_stock"].clip(lower=0.0).round().astype(int),
        }
    )

    catalog = catalog.drop_duplicates(subset=["product_id"], keep="last").reset_index(drop=True)
    missing_cost = work.drop_duplicates(subset=["sku"], keep="last")
    skus_missing_cost = tuple(sorted(missing_cost.loc[missing_cost["cost_missing"], "sku"].astype(str)))
    stats = {
        "skus_missing_cost": skus_missing_cost,
        "products_rows_read": products_rows_read,
        "tracked_skus_found": len(catalog),
        "untracked_skus_skipped": untracked_skus_skipped,
    }
    return catalog, stats


def parse_shopify_orders_csv(
    source: FileSource,
    filename: str | None = None,
    exclude_cancelled: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse a Shopify Orders export into daily aggregated (product_id, date, units_sold)."""
    raw_df = load_tabular_file(source, filename=filename)
    order_rows_read = len(raw_df)

    date_col = _find_column(raw_df, ("Created at", "Paid at", "Order Date", "Date"))
    sku_col = _find_column(raw_df, ("Lineitem sku", "SKU", "Variant SKU", "Product ID"))
    qty_col = _find_column(raw_df, ("Lineitem quantity", "Quantity", "Qty", "Units sold"))
    cancelled_col = _find_column(raw_df, ("Cancelled at",))

    if date_col is None or sku_col is None or qty_col is None:
        raise DataValidationError(
            "Orders export is missing required Shopify columns. "
            "Expected Date ('Created at'), SKU ('Lineitem sku'), and Quantity ('Lineitem quantity')."
        )

    work = raw_df.copy()

    # Shopify writes one row per line item, but leaves order-level fields (like
    # "Created at" and "Cancelled at") blank on an order's extra rows. Copy them
    # down from the order's own first row, matched by the order number ("Name").
    order_col = _find_column(raw_df, ("Name", "Order", "Order name", "Order number"))
    order_level_fields_filled = 0
    if order_col is not None:
        order_ids = work[order_col].astype("string").str.strip().replace("", pd.NA)
        if order_ids.notna().any() and order_ids.dropna().str.startswith("#").mean() >= 0.5:
            for col in (date_col, cancelled_col):
                if col is None:
                    continue
                values = work[col].astype("string").str.strip().replace("", pd.NA)
                from_order = values.groupby(order_ids).transform("first")
                fillable = values.isna() & from_order.notna() & order_ids.notna()
                if col == date_col:
                    order_level_fields_filled = int(fillable.sum())
                work[col] = values.where(~fillable, from_order)

    cancelled_rows_excluded = 0
    if exclude_cancelled and cancelled_col is not None:
        cancelled_vals = work[cancelled_col].astype("string").str.strip().replace("", pd.NA)
        cancelled_mask = cancelled_vals.notna()
        cancelled_rows_excluded = int(cancelled_mask.sum())
        work = work.loc[~cancelled_mask].copy()

    # Shopify timestamps are in the store's own time zone ("2026-08-01 00:52 +1100").
    # Keep that local calendar day; converting to UTC would move late-night and
    # early-morning sales onto the wrong day.
    raw_dates = work[date_col].astype("string").str.strip()
    local_day = pd.to_datetime(
        raw_dates.str.extract(r"^(\d{4}-\d{2}-\d{2})", expand=False),
        format="%Y-%m-%d",
        errors="coerce",
    )
    fallback = pd.to_datetime(raw_dates, errors="coerce", utc=True)
    if isinstance(fallback.dtype, pd.DatetimeTZDtype):
        fallback = fallback.dt.tz_convert(None)
    work["_date"] = local_day.fillna(fallback).dt.normalize()
    work["_sku"] = work[sku_col].astype("string").str.strip().replace("", pd.NA)
    work["_qty"] = pd.to_numeric(work[qty_col], errors="coerce")

    valid_mask = work["_date"].notna() & work["_sku"].notna() & work["_qty"].notna() & (work["_qty"] >= 0)
    work = work.loc[valid_mask].copy()

    if work.empty:
        raise DataValidationError("No valid non-cancelled order rows remained in the Orders export.")

    daily_orders = (
        work.groupby(["_sku", "_date"], as_index=False)["_qty"]
        .sum()
        .rename(columns={"_sku": "product_id", "_date": "date", "_qty": "units_sold"})
    )
    daily_orders["product_id"] = daily_orders["product_id"].astype(str)
    daily_orders["units_sold"] = daily_orders["units_sold"].round().astype(int)

    stats = {
        "order_rows_read": order_rows_read,
        "cancelled_rows_excluded": cancelled_rows_excluded,
        "order_level_fields_filled": order_level_fields_filled,
    }
    return daily_orders, stats


def merge_shopify_exports(
    orders_source: FileSource,
    products_source: FileSource,
    orders_filename: str | None = None,
    products_filename: str | None = None,
    exclude_cancelled: bool = True,
    skip_untracked: bool = True,
    fill_zero_sales_days: bool = True,
    default_lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    default_moq: int = 1,
    default_case_pack_size: int = 1,
) -> tuple[pd.DataFrame, CleaningReport, ShopifyMergeReport]:
    """Merge Shopify Orders + Products exports into a clean StockWise daily DataFrame."""
    catalog_df, prod_stats = parse_shopify_products_csv(
        products_source,
        filename=products_filename,
        skip_untracked=skip_untracked,
    )
    orders_df, order_stats = parse_shopify_orders_csv(
        orders_source,
        filename=orders_filename,
        exclude_cancelled=exclude_cancelled,
    )

    catalog_skus = set(catalog_df["product_id"])

    # Match order SKUs that differ from the catalog only by letter case or
    # stray spaces ("cbl-jmp-nvy-m " -> "CBL-JMP-NVY-M"). Skipped when two
    # catalog SKUs would collide, so distinct products are never merged.
    folded: dict[str, list[str]] = {}
    for sku in catalog_skus:
        folded.setdefault(sku.strip().casefold(), []).append(sku)
    def _canonical(sku: str) -> str:
        if sku in catalog_skus:
            return sku
        candidates = folded.get(sku.strip().casefold(), [])
        return candidates[0] if len(candidates) == 1 else sku
    canonical = orders_df["product_id"].map(_canonical)
    order_lines_sku_normalized = int((canonical != orders_df["product_id"]).sum())
    if order_lines_sku_normalized:
        orders_df = (
            orders_df.assign(product_id=canonical)
            .groupby(["product_id", "date"], as_index=False)["units_sold"]
            .sum()
        )
    order_skus = set(orders_df["product_id"])
    matched_sku_list = sorted(catalog_skus & order_skus)
    unmatched_order_skus = tuple(sorted(order_skus - catalog_skus))

    if not matched_sku_list:
        raise DataValidationError(
            "Zero SKUs matched between the Orders export and the Products export. "
            "Confirm 'Lineitem sku' matches 'SKU' / 'Variant SKU'."
        )

    matched_orders = orders_df[orders_df["product_id"].isin(matched_sku_list)].copy()
    min_date = matched_orders["date"].min()
    max_date = matched_orders["date"].max()
    date_index = pd.date_range(start=min_date, end=max_date, freq="D")

    catalog_lookup = catalog_df.set_index("product_id")
    frames: list[pd.DataFrame] = []

    for sku in matched_sku_list:
        sku_sales = matched_orders[matched_orders["product_id"] == sku].set_index("date")["units_sold"]
        if fill_zero_sales_days:
            series = sku_sales.reindex(date_index, fill_value=0).astype(int)
            dates = date_index
        else:
            ordered = sku_sales.sort_index()
            dates = pd.DatetimeIndex(ordered.index)
            series = ordered.astype(int)

        sold_arr = series.to_numpy(dtype=int)
        latest_stock = int(catalog_lookup.loc[sku, "current_stock"])

        # Reconstruct simple monotonic ending inventory ending EXACTLY at Shopify's current stock
        stock_arr = np.zeros(len(dates), dtype=int)
        stock_arr[-1] = latest_stock
        for i in range(len(dates) - 2, -1, -1):
            stock_arr[i] = stock_arr[i + 1] + int(sold_arr[i + 1])

        meta = catalog_lookup.loc[sku]
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "product_id": sku,
                    "product_name": str(meta["product_name"]),
                    "category": str(meta["category"]),
                    "units_sold": sold_arr,
                    "unit_price": float(meta["unit_price"]),
                    "unit_cost": float(meta["unit_cost"]),
                    "current_stock": stock_arr,
                    "lead_time_days": max(1, int(default_lead_time_days)),
                    "supplier_name": str(meta["supplier_name"]),
                    "moq": max(1, int(default_moq)),
                    "case_pack_size": max(1, int(default_case_pack_size)),
                }
            )
        )

    merged_df = pd.concat(frames, ignore_index=True)
    cleaned_df, cleaning_report = clean_sales_data(merged_df, aggregate_order_rows=False)

    merge_report = ShopifyMergeReport(
        products_rows_read=prod_stats["products_rows_read"],
        tracked_skus_found=prod_stats["tracked_skus_found"],
        untracked_skus_skipped=prod_stats["untracked_skus_skipped"],
        order_rows_read=order_stats["order_rows_read"],
        cancelled_rows_excluded=order_stats["cancelled_rows_excluded"],
        matched_skus=len(matched_sku_list),
        unmatched_order_skus=unmatched_order_skus,
        date_start=min_date.strftime("%Y-%m-%d"),
        date_end=max_date.strftime("%Y-%m-%d"),
        final_daily_rows=len(cleaned_df),
        order_level_fields_filled=order_stats["order_level_fields_filled"],
        order_lines_sku_normalized=order_lines_sku_normalized,
        skus_missing_cost=tuple(
            sku for sku in prod_stats["skus_missing_cost"] if sku in set(matched_sku_list)
        ),
    )
    return cleaned_df, cleaning_report, merge_report


def build_demo_shopify_exports(days: int = 120, seed: int = 42) -> tuple[bytes, bytes]:
    """Build a realistic demo pair of (orders_csv_bytes, products_csv_bytes).

    Modeled on a modern Shopify Products export (with blank variant rows + a
    digital untracked eBook) paired with a multi-order Shopify Orders CSV
    (including cancelled orders) so users can test the merger in one click.
    """
    products_rows = [
        {
            "Title": "The Band Graphic T-Shirt",
            "URL handle": "the-band-t-shirt",
            "Vendor": "Harmony Threads",
            "Type": "Graphic shirt",
            "SKU": "TheBandTShirt-SG",
            "Option1 value": "Small",
            "Option2 value": "green",
            "Price": 19.99,
            "Cost per item": 11.00,
            "Inventory quantity": 28,
        },
        {
            "Title": "",
            "URL handle": "the-band-t-shirt",
            "Vendor": "",
            "Type": "",
            "SKU": "TheBandTShirt-MG",
            "Option1 value": "Medium",
            "Option2 value": "green",
            "Price": 19.99,
            "Cost per item": 11.00,
            "Inventory quantity": 18,
        },
        {
            "Title": "",
            "URL handle": "the-band-t-shirt",
            "Vendor": "",
            "Type": "",
            "SKU": "TheBandTShirt-LG",
            "Option1 value": "Large",
            "Option2 value": "green",
            "Price": 19.99,
            "Cost per item": 11.00,
            "Inventory quantity": 95,
        },
        {
            "Title": "",
            "URL handle": "the-band-t-shirt",
            "Vendor": "",
            "Type": "",
            "SKU": "TheBandTShirt-MR",
            "Option1 value": "Medium",
            "Option2 value": "red",
            "Price": 19.99,
            "Cost per item": 11.00,
            "Inventory quantity": 40,
        },
        {
            "Title": "Example Perfume",
            "URL handle": "example-perfume",
            "Vendor": "Acme Fragrance",
            "Type": "Perfume",
            "SKU": "EX-PERF-MEN",
            "Option1 value": "Premium",
            "Option2 value": "",
            "Price": 74.99,
            "Cost per item": 31.00,
            "Inventory quantity": 140,
        },
        {
            "Title": "The History of Rock Music eBook",
            "URL handle": "rock-music-ebook",
            "Vendor": "Harmony Publishing",
            "Type": "Digital book",
            "SKU": "HRM-EBK-PDF",
            "Option1 value": "PDF",
            "Option2 value": "",
            "Price": 14.99,
            "Cost per item": 4.00,
            "Inventory quantity": "",  # Untracked digital item -> skipped cleanly
        },
    ]

    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2025-12-31", periods=days, freq="D")
    base_rates = {
        "TheBandTShirt-SG": 8.0,
        "TheBandTShirt-MG": 14.0,
        "TheBandTShirt-LG": 6.0,
        "TheBandTShirt-MR": 10.0,
        "EX-PERF-MEN": 2.2,
    }

    order_rows: list[dict[str, object]] = []
    order_num = 1000
    for day in dates:
        dow_mult = 1.35 if day.day_of_week >= 4 else 0.95
        for sku, base in base_rates.items():
            daily_qty = int(rng.poisson(lam=base * dow_mult))
            if daily_qty <= 0:
                continue
            # Split across 1-2 order lines to mimic real Shopify Orders exports
            if daily_qty >= 4:
                split_a = daily_qty // 2
                split_b = daily_qty - split_a
                order_num += 1
                order_rows.append(
                    {
                        "Name": f"#{order_num}",
                        "Created at": f"{day.strftime('%Y-%m-%d')} 10:15:00 +0000",
                        "Lineitem sku": sku,
                        "Lineitem quantity": split_a,
                        "Cancelled at": "",
                    }
                )
                order_num += 1
                order_rows.append(
                    {
                        "Name": f"#{order_num}",
                        "Created at": f"{day.strftime('%Y-%m-%d')} 17:45:00 +0000",
                        "Lineitem sku": sku,
                        "Lineitem quantity": split_b,
                        "Cancelled at": "",
                    }
                )
            else:
                order_num += 1
                order_rows.append(
                    {
                        "Name": f"#{order_num}",
                        "Created at": f"{day.strftime('%Y-%m-%d')} 13:20:00 +0000",
                        "Lineitem sku": sku,
                        "Lineitem quantity": daily_qty,
                        "Cancelled at": "",
                    }
                )

    # Inject 2 cancelled orders + 1 digital order so audit report shows filtering clearly
    order_rows.append(
        {
            "Name": "#9991",
            "Created at": "2025-12-10 11:00:00 +0000",
            "Lineitem sku": "TheBandTShirt-MG",
            "Lineitem quantity": 50,
            "Cancelled at": "2025-12-10 12:30:00 +0000",
        }
    )
    order_rows.append(
        {
            "Name": "#9992",
            "Created at": "2025-12-20 09:30:00 +0000",
            "Lineitem sku": "EX-PERF-MEN",
            "Lineitem quantity": 15,
            "Cancelled at": "2025-12-20 10:00:00 +0000",
        }
    )
    order_rows.append(
        {
            "Name": "#9993",
            "Created at": "2025-12-22 15:00:00 +0000",
            "Lineitem sku": "HRM-EBK-PDF",
            "Lineitem quantity": 4,
            "Cancelled at": "",
        }
    )

    orders_buf = BytesIO()
    products_buf = BytesIO()
    pd.DataFrame(order_rows).to_csv(orders_buf, index=False)
    pd.DataFrame(products_rows).to_csv(products_buf, index=False)
    return orders_buf.getvalue(), products_buf.getvalue()
