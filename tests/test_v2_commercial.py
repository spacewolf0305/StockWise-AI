"""Unit tests for StockWise AI v2 commercial features (Excel, Shopify mapping, MOQ/PO, migration)."""

import math
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from services.inventory_engine import (
    assess_sku_inventory,
    build_supplier_purchase_orders,
)
from utils.data_loader import (
    apply_column_mapping,
    clean_sales_data,
    load_tabular_file,
    suggest_column_mapping,
)
from utils.database import init_db, load_sales_data, save_sales_data


def test_load_excel_xlsx_workbook(tmp_path: Path) -> None:
    """load_tabular_file reads real .xlsx Excel files via openpyxl."""
    xlsx_path = tmp_path / "sales_export.xlsx"
    sample = pd.DataFrame(
        {
            "Order Date": ["2025-10-01", "2025-10-02"],
            "SKU": ["SH-01", "SH-01"],
            "Qty Sold": [12, 15],
            "On Hand": [80, 65],
            "Vendor": ["Acme Supply", "Acme Supply"],
            "Cost per Item": [3.5, 3.5],
        }
    )
    sample.to_excel(xlsx_path, index=False, engine="openpyxl")

    loaded = load_tabular_file(xlsx_path)
    assert len(loaded) == 2
    assert list(loaded.columns) == list(sample.columns)


def test_shopify_column_mapping_and_order_aggregation() -> None:
    """Shopify-style multi-order rows map cleanly and aggregate daily demand."""
    raw_shopify = pd.DataFrame(
        {
            "Created at": [
                "2025-11-01 09:15:00 +0000",
                "2025-11-01 14:40:00 +0000",
                "2025-11-02 11:00:00 +0000",
            ],
            "Lineitem sku": ["CB-250", "CB-250", "CB-250"],
            "Lineitem quantity": [3, 5, 4],
            "Lineitem name": ["Cold Brew 250ml"] * 3,
            "Lineitem price": [6.0, 6.0, 6.0],
            "Inventory": [40, 35, 31],
            "Vendor": ["RoastCo"] * 3,
            "Cost per item": [2.4, 2.4, 2.4],
        }
    )

    suggested = suggest_column_mapping(list(raw_shopify.columns))
    assert suggested["date"] == "Created at"
    assert suggested["product_id"] == "Lineitem sku"
    assert suggested["units_sold"] == "Lineitem quantity"
    assert suggested["current_stock"] == "Inventory"
    assert suggested["supplier_name"] == "Vendor"
    assert suggested["unit_cost"] == "Cost per item"

    mapped = apply_column_mapping(raw_shopify, suggested)
    cleaned, report = clean_sales_data(mapped, aggregate_order_rows=True)

    assert report.initial_rows == 3
    assert report.final_rows == 2
    assert report.duplicates_removed == 1
    assert list(cleaned["units_sold"]) == [8, 4]
    assert list(cleaned["current_stock"]) == [35, 31]
    assert list(cleaned["supplier_name"]) == ["RoastCo", "RoastCo"]
    assert list(cleaned["unit_cost"]) == [2.4, 2.4]


def test_moq_case_pack_rounding_and_supplier_purchase_orders() -> None:
    """Reorder quantity respects MOQ, rounds up to case packs, and builds PO CSV table."""
    fcst = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=30, freq="D"),
            "product_id": "SKU-PACK",
            "predicted_units": [5.0] * 30,
            "record_type": "forecast",
        }
    )
    # 30d demand = 150, std = 2.0, lead_time = 4 -> SS = ceil(1.645 * 2 * 2) = 7
    # target = 157, stock = 10 -> raw_reorder = 147
    # MOQ = 200 -> max(147, 200) = 200; case_pack = 12 -> ceil(200/12)*12 = 17*12 = 204
    rec = assess_sku_inventory(
        product_id="SKU-PACK",
        product_name="Matcha Tin",
        category="Beverages",
        current_stock=10,
        lead_time_days=4,
        unit_price=20.0,
        historical_daily_std=2.0,
        forecast_30d_df=fcst,
        unit_cost=8.0,
        supplier_name="Kyoto Direct",
        moq=200,
        case_pack_size=12,
    )

    assert rec.risk_level == "CRITICAL"
    assert rec.suggested_reorder_qty == math.ceil(200 / 12) * 12  # 204
    assert rec.cases_to_order == 17
    assert rec.estimated_po_cost == pytest.approx(204 * 8.0)
    assert rec.gross_margin_pct == pytest.approx(60.0)
    assert any("MOQ" in a for a in rec.assumptions)

    po_df = build_supplier_purchase_orders([rec])
    assert len(po_df) == 1
    assert po_df.iloc[0]["supplier_name"] == "Kyoto Direct"
    assert int(po_df.iloc[0]["order_units"]) == 204
    assert int(po_df.iloc[0]["cases_to_order"]) == 17
    assert float(po_df.iloc[0]["estimated_po_cost"]) == pytest.approx(1632.0)


def test_sqlite_auto_migrates_legacy_8_column_database(tmp_path: Path) -> None:
    """Opening an old v1 8-column SQLite DB automatically adds v2 purchasing columns."""
    legacy_db = tmp_path / "legacy_v1.db"
    with closing(sqlite3.connect(legacy_db)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE sales_records (
                    product_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
                    unit_price REAL NOT NULL CHECK (unit_price >= 0),
                    current_stock INTEGER NOT NULL CHECK (current_stock >= 0),
                    lead_time_days INTEGER NOT NULL CHECK (lead_time_days >= 1),
                    PRIMARY KEY (product_id, date)
                );
                """
            )
            conn.execute(
                """
                INSERT INTO sales_records VALUES
                ('SKU-OLD', '2025-12-01', 'Legacy Item', 'General', 5, 10.0, 20, 4);
                """
            )

    init_db(legacy_db)
    loaded = load_sales_data(legacy_db)
    assert len(loaded) == 1
    assert float(loaded.iloc[0]["unit_cost"]) == 0.0
    assert loaded.iloc[0]["supplier_name"] == "Default Supplier"
    assert int(loaded.iloc[0]["moq"]) == 1
    assert int(loaded.iloc[0]["case_pack_size"]) == 1

    # Confirm writing a v2 DataFrame with purchasing fields persists cleanly
    v2_df = loaded.copy()
    v2_df["unit_cost"] = 4.5
    v2_df["supplier_name"] = "New Vendor"
    v2_df["moq"] = 24
    v2_df["case_pack_size"] = 6
    save_sales_data(v2_df, db_path=legacy_db, replace_existing=True)

    reloaded = load_sales_data(legacy_db)
    assert float(reloaded.iloc[0]["unit_cost"]) == 4.5
    assert reloaded.iloc[0]["supplier_name"] == "New Vendor"
    assert int(reloaded.iloc[0]["moq"]) == 24
    assert int(reloaded.iloc[0]["case_pack_size"]) == 6


def test_app_uploads_stay_isolated_in_session_state() -> None:
    """User uploads in app.py stay in st.session_state and never overwrite shared SQLite."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    source = app_path.read_text(encoding="utf-8")

    assert 'st.session_state["session_sales_df"]' in source
    assert "Private session:" in source
    # save_sales_data() should appear ONLY once (seeding the public sample dataset)
    assert source.count("save_sales_data(") == 1

