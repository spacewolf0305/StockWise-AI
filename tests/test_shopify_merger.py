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


# --- Real-world Shopify export quirks ------------------------------------------

def _orders_csv(rows: list[dict]) -> bytes:
    import pandas as _pd

    cols = ["Name", "Created at", "Cancelled at", "Lineitem sku", "Lineitem quantity"]
    return _pd.DataFrame(rows, columns=cols).to_csv(index=False).encode()


def _products_csv(rows: list[dict]) -> bytes:
    import pandas as _pd

    cols = ["Handle", "Title", "Variant SKU", "Variant Inventory Qty", "Cost per item"]
    return _pd.DataFrame(rows, columns=cols).to_csv(index=False).encode()


def _quirk_orders() -> list[dict]:
    rows = []
    for day in range(1, 31):
        stamp = f"2026-08-{day:02d} 09:00:00 +1100"
        rows.append({"Name": f"#{day}", "Created at": stamp, "Cancelled at": "",
                     "Lineitem sku": "TEE-M", "Lineitem quantity": 1})
        # Second item in the same order: Shopify leaves order-level fields blank
        rows.append({"Name": f"#{day}", "Created at": "", "Cancelled at": "",
                     "Lineitem sku": "CAP-OS", "Lineitem quantity": 2})
    # Cancelled two-item order: only the first row says it was cancelled
    rows.append({"Name": "#99", "Created at": "2026-08-15 10:00:00 +1100",
                 "Cancelled at": "2026-08-15 11:00:00 +1100", "Lineitem sku": "TEE-M", "Lineitem quantity": 5})
    rows.append({"Name": "#99", "Created at": "", "Cancelled at": "",
                 "Lineitem sku": "CAP-OS", "Lineitem quantity": 7})
    return rows


def _quirk_products() -> list[dict]:
    return [
        {"Handle": "tee", "Title": "Tee", "Variant SKU": "TEE-M", "Variant Inventory Qty": 4, "Cost per item": 6},
        {"Handle": "cap", "Title": "Cap", "Variant SKU": "CAP-OS", "Variant Inventory Qty": 9, "Cost per item": ""},
    ]


def test_extra_line_items_keep_their_orders_date_and_cancellation() -> None:
    from io import BytesIO

    df, _, report = merge_shopify_exports(
        BytesIO(_orders_csv(_quirk_orders())), BytesIO(_products_csv(_quirk_products())),
        orders_filename="o.csv", products_filename="p.csv",
    )
    totals = df.groupby("product_id")["units_sold"].sum().to_dict()
    assert totals == {"CAP-OS": 60, "TEE-M": 30}  # cancelled #99 excluded on both lines
    assert report.order_level_fields_filled == 31
    assert report.cancelled_rows_excluded == 2


def test_order_dates_stay_on_the_shops_local_day() -> None:
    from io import BytesIO

    rows = [{"Name": f"#{d}", "Created at": f"2026-08-{d:02d} 00:30:00 +1100", "Cancelled at": "",
             "Lineitem sku": "TEE-M", "Lineitem quantity": 1} for d in range(1, 11)]
    df, _, report = merge_shopify_exports(
        BytesIO(_orders_csv(rows)), BytesIO(_products_csv(_quirk_products())),
        orders_filename="o.csv", products_filename="p.csv",
    )
    # 00:30 in Sydney is the previous day in UTC; the merchant's day must win.
    assert report.date_start == "2026-08-01" and report.date_end == "2026-08-10"


def test_order_skus_match_despite_case_and_stray_spaces() -> None:
    from io import BytesIO

    rows = _quirk_orders()
    rows[0]["Lineitem sku"] = "tee-m "
    df, _, report = merge_shopify_exports(
        BytesIO(_orders_csv(rows)), BytesIO(_products_csv(_quirk_products())),
        orders_filename="o.csv", products_filename="p.csv",
    )
    assert report.unmatched_order_skus == ()
    assert report.order_lines_sku_normalized == 1
    assert df.groupby("product_id")["units_sold"].sum()["TEE-M"] == 30


def test_case_insensitive_match_never_merges_two_real_skus() -> None:
    from io import BytesIO

    products = _quirk_products() + [
        {"Handle": "tee2", "Title": "Tee lower", "Variant SKU": "tee-m", "Variant Inventory Qty": 1, "Cost per item": 6}
    ]
    rows = _quirk_orders()
    rows[0]["Lineitem sku"] = "Tee-M"  # could be either product: leave it unmatched
    _, _, report = merge_shopify_exports(
        BytesIO(_orders_csv(rows)), BytesIO(_products_csv(products)),
        orders_filename="o.csv", products_filename="p.csv",
    )
    assert report.unmatched_order_skus == ("Tee-M",)
    assert report.order_lines_sku_normalized == 0


def test_missing_cost_is_reported_and_left_blank_on_purchase_order() -> None:
    from io import BytesIO

    from api.main import _forecast_and_recommend

    rows = []
    for day in range(1, 91):
        stamp = f"2026-{7 + (day - 1) // 31:02d}-{(day - 1) % 31 + 1:02d} 09:00:00 +1100"
        rows.append({"Name": f"#{day}", "Created at": stamp, "Cancelled at": "",
                     "Lineitem sku": "CAP-OS", "Lineitem quantity": 3})
    df, _, report = merge_shopify_exports(
        BytesIO(_orders_csv(rows)), BytesIO(_products_csv(_quirk_products())),
        orders_filename="o.csv", products_filename="p.csv",
    )
    assert report.skus_missing_cost == ("CAP-OS",)
    _, po, _ = _forecast_and_recommend(df, 0.95, 30, 45.0, 60)
    line = po[po["product_id"] == "CAP-OS"].iloc[0]
    assert line["order_units"] > 0
    assert line["unit_cost"] is None or line["unit_cost"] != line["unit_cost"]  # blank, not $0
