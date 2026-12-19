"""Unit tests for the SQLite persistence layer (utils/database.py)."""

from pathlib import Path

import pandas as pd

from utils.data_loader import clean_sales_data
from utils.database import list_products, load_sales_data, save_sales_data


def _sample_clean_df() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"],
            "product_id": ["SKU-1", "SKU-1", "SKU-2", "SKU-2"],
            "product_name": ["Green Tea", "Green Tea", "Cold Brew", "Cold Brew"],
            "category": ["Beverages"] * 4,
            "units_sold": [10, 14, 20, 25],
            "unit_price": [8.99, 8.99, 5.49, 5.49],
            "current_stock": [100, 86, 60, 35],
            "lead_time_days": [5, 5, 6, 6],
        }
    )
    cleaned, _ = clean_sales_data(raw)
    return cleaned


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Cleaned DataFrame survives SQLite write and reload with identical values."""
    db_file = tmp_path / "stockwise_test.db"
    original = _sample_clean_df()

    written = save_sales_data(original, db_path=db_file, replace_existing=True)
    reloaded = load_sales_data(db_path=db_file)

    assert written == 4
    assert len(reloaded) == 4
    assert pd.api.types.is_datetime64_any_dtype(reloaded["date"])
    assert list(reloaded["units_sold"]) == [10, 14, 20, 25]
    assert list(reloaded["current_stock"]) == [100, 86, 60, 35]


def test_parameterized_filters_by_product_and_date(tmp_path: Path) -> None:
    """Filtering by product_id and date range returns only matching rows."""
    db_file = tmp_path / "filter_test.db"
    save_sales_data(_sample_clean_df(), db_path=db_file)

    filtered = load_sales_data(
        db_path=db_file,
        product_id="SKU-2",
        start_date="2025-01-02",
        end_date="2025-01-02",
    )

    assert len(filtered) == 1
    assert filtered.iloc[0]["product_id"] == "SKU-2"
    assert int(filtered.iloc[0]["units_sold"]) == 25


def test_sql_injection_payload_is_neutralized(tmp_path: Path) -> None:
    """Parameterized queries treat SQL injection strings as literal data."""
    db_file = tmp_path / "security_test.db"
    save_sales_data(_sample_clean_df(), db_path=db_file)

    injected = load_sales_data(db_path=db_file, product_id="' OR '1'='1")
    all_rows = load_sales_data(db_path=db_file)

    assert injected.empty
    assert len(all_rows) == 4


def test_upsert_and_replace_modes(tmp_path: Path) -> None:
    """Upsert updates matching (product_id, date) keys without duplicating rows."""
    db_file = tmp_path / "upsert_test.db"
    save_sales_data(_sample_clean_df(), db_path=db_file, replace_existing=True)

    update_df, _ = clean_sales_data(
        pd.DataFrame(
            {
                "date": ["2025-01-02"],
                "product_id": ["SKU-1"],
                "product_name": ["Green Tea"],
                "category": ["Beverages"],
                "units_sold": [99],
                "unit_price": [8.99],
                "current_stock": [50],
                "lead_time_days": [5],
            }
        )
    )
    save_sales_data(update_df, db_path=db_file, replace_existing=False)

    reloaded = load_sales_data(db_path=db_file, product_id="SKU-1")
    assert len(reloaded) == 2
    assert int(reloaded.iloc[1]["units_sold"]) == 99

    save_sales_data(update_df, db_path=db_file, replace_existing=True)
    replaced = load_sales_data(db_path=db_file)
    assert len(replaced) == 1


def test_list_products_returns_sorted_metadata(tmp_path: Path) -> None:
    """list_products returns unique SKU metadata sorted by product_id."""
    db_file = tmp_path / "products_test.db"
    save_sales_data(_sample_clean_df(), db_path=db_file)

    products = list_products(db_path=db_file)

    assert len(products) == 2
    assert products[0]["product_id"] == "SKU-1"
    assert products[1]["product_name"] == "Cold Brew"
