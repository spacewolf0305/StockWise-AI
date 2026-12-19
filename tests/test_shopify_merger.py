"""Unit tests for the 1-click Shopify Orders + Products CSV merger."""

from io import BytesIO

import pytest

from utils.data_loader import DataValidationError
from utils.shopify_merger import (
    build_demo_shopify_exports,
    merge_shopify_exports,
    parse_shopify_products_csv,
)


def test_parse_modern_shopify_products_csv_inherits_variants_and_skips_digital() -> None:
    """Modern Shopify Products CSV forward-fills blank variant rows and skips digital SKUs."""
    modern_csv = BytesIO(
        (
            "Title,URL handle,Vendor,Type,SKU,Option1 value,Option2 value,Price,Cost per item,Inventory quantity\n"
            "The Band T-Shirt,the-band-t-shirt,Harmony Threads,Graphic shirt,TheBandTShirt-SG,Small,green,19.99,11.00,47\n"
            ",the-band-t-shirt,,,TheBandTShirt-SA,Small,gray,19.99,11.00,42\n"
            "History of Rock eBook,rock-ebook,Harmony Publishing,Digital book,HRM-EBK-PDF,PDF,,14.99,4.00,\n"
        ).encode("utf-8")
    )

    catalog, stats = parse_shopify_products_csv(modern_csv, filename="products.csv")

    assert stats["products_rows_read"] == 3
    assert stats["tracked_skus_found"] == 2
    assert stats["untracked_skus_skipped"] == 1

    by_sku = catalog.set_index("product_id")
    assert by_sku.loc["TheBandTShirt-SG", "product_name"] == "The Band T-Shirt (Small / green)"
    assert by_sku.loc["TheBandTShirt-SA", "product_name"] == "The Band T-Shirt (Small / gray)"
    assert by_sku.loc["TheBandTShirt-SA", "supplier_name"] == "Harmony Threads"
    assert by_sku.loc["TheBandTShirt-SA", "category"] == "Graphic shirt"
    assert float(by_sku.loc["TheBandTShirt-SG", "unit_cost"]) == pytest.approx(11.0)
    assert int(by_sku.loc["TheBandTShirt-SG", "current_stock"]) == 47


def test_parse_classic_shopify_products_csv() -> None:
    """Classic Shopify headers (Handle, Variant SKU, Variant Price, Variant Inventory Qty) parse cleanly."""
    classic_csv = BytesIO(
        (
            "Handle,Title,Vendor,Type,Variant SKU,Option1 Value,Variant Price,Cost per item,Variant Inventory Qty\n"
            "coffee-mug,Ceramic Mug,CraftCo,Home,MUG-BLK,Black,14.50,5.25,60\n"
            "coffee-mug,,,,MUG-WHT,White,14.50,5.25,25\n"
        ).encode("utf-8")
    )

    catalog, stats = parse_shopify_products_csv(classic_csv, filename="classic.csv")
    assert stats["tracked_skus_found"] == 2
    by_sku = catalog.set_index("product_id")
    assert by_sku.loc["MUG-WHT", "supplier_name"] == "CraftCo"
    assert int(by_sku.loc["MUG-WHT", "current_stock"]) == 25
    assert float(by_sku.loc["MUG-BLK", "unit_price"]) == pytest.approx(14.5)


def test_merge_shopify_exports_excludes_cancelled_and_fills_zero_sales_days() -> None:
    """Orders aggregate daily, cancelled rows are excluded, and zero-sale days are filled."""
    products_csv = BytesIO(
        (
            "Title,URL handle,Vendor,Type,SKU,Option1 value,Price,Cost per item,Inventory quantity\n"
            "Band Tee,band-tee,Harmony Threads,Shirt,TEE-S,Small,20.00,10.00,30\n"
            "Digital Guide,guide,Harmony Pub,Ebook,DIG-1,PDF,9.99,1.00,\n"
        ).encode("utf-8")
    )
    orders_csv = BytesIO(
        (
            "Name,Created at,Lineitem sku,Lineitem quantity,Cancelled at\n"
            "#101,2025-12-01 09:00:00 +0000,TEE-S,2,\n"
            "#102,2025-12-01 16:30:00 +0000,TEE-S,3,\n"
            "#103,2025-12-02 12:00:00 +0000,TEE-S,10,2025-12-02 13:00:00 +0000\n"
            "#104,2025-12-03 11:00:00 +0000,TEE-S,4,\n"
            "#105,2025-12-03 12:00:00 +0000,DIG-1,1,\n"
        ).encode("utf-8")
    )

    cleaned, _, merge_report = merge_shopify_exports(
        orders_csv,
        products_csv,
        orders_filename="orders.csv",
        products_filename="products.csv",
        default_lead_time_days=5,
        default_moq=12,
        default_case_pack_size=6,
    )

    assert merge_report.untracked_skus_skipped == 1
    assert merge_report.cancelled_rows_excluded == 1
    assert merge_report.matched_skus == 1
    assert merge_report.unmatched_order_skus == ("DIG-1",)
    assert len(cleaned) == 3  # Dec 1, Dec 2 (filled with 0), Dec 3
    assert list(cleaned["units_sold"]) == [5, 0, 4]
    assert int(cleaned.iloc[-1]["current_stock"]) == 30
    assert int(cleaned.iloc[-1]["lead_time_days"]) == 5
    assert int(cleaned.iloc[-1]["moq"]) == 12
    assert int(cleaned.iloc[-1]["case_pack_size"]) == 6


def test_demo_shopify_pair_merges_and_zero_matching_raises() -> None:
    """Built-in demo pair merges cleanly into >= 60 daily rows per SKU ready to forecast."""
    orders_bytes, products_bytes = build_demo_shopify_exports(days=120, seed=42)
    cleaned, _, report = merge_shopify_exports(
        BytesIO(orders_bytes),
        BytesIO(products_bytes),
        orders_filename="demo_orders.csv",
        products_filename="demo_products.csv",
    )

    assert report.matched_skus == 5
    assert report.untracked_skus_skipped == 1
    assert report.cancelled_rows_excluded == 2
    assert "HRM-EBK-PDF" in report.unmatched_order_skus
    assert cleaned["units_sold"].isna().sum() == 0
    assert cleaned.groupby("product_id")["date"].count().min() >= 100

    # Zero-match guard raises clear DataValidationError
    bad_products = BytesIO(
        b"Title,URL handle,SKU,Inventory quantity\nOther,other,UNKNOWN-999,10\n"
    )
    with pytest.raises(DataValidationError, match="Zero SKUs matched"):
        merge_shopify_exports(
            BytesIO(orders_bytes),
            bad_products,
            orders_filename="demo_orders.csv",
            products_filename="bad_products.csv",
        )
