"""Unit tests for CSV validation, data cleaning, and sales summary utilities."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from utils.data_generator import generate_sample_dataset
from utils.data_loader import (
    DataValidationError,
    clean_sales_data,
    compute_product_summary,
    compute_sales_summary,
    load_and_clean_sales_csv,
)


def test_load_and_clean_repairs_all_injected_anomalies(tmp_path: Path) -> None:
    """Full pipeline catches and fixes every anomaly from the sample generator."""
    csv_path = tmp_path / "raw_sales.csv"
    generate_sample_dataset(
        output_path=csv_path,
        start_date="2025-01-01",
        end_date="2025-03-31",
        seed=42,
        include_anomalies=True,
    )

    cleaned, report = load_and_clean_sales_csv(csv_path)

    assert report.missing_sales_imputed == 12
    assert report.negative_sales_repaired == 3
    assert report.whitespace_fixed == 4
    assert report.duplicates_removed == 5
    assert report.final_rows == report.initial_rows - 5
    assert cleaned["units_sold"].isna().sum() == 0
    assert (cleaned["units_sold"] >= 0).all()
    assert (cleaned["current_stock"] >= 0).all()
    assert cleaned.duplicated(subset=["product_id", "date"]).sum() == 0
    assert (cleaned["product_id"] == cleaned["product_id"].str.strip()).all()


def test_missing_required_column_raises_validation_error() -> None:
    """Missing any required column raises DataValidationError."""
    bad_df = pd.DataFrame(
        {
            "date": ["2025-01-01"],
            "product_id": ["SKU-1"],
            "current_stock": [10],
            # missing units_sold
        }
    )

    with pytest.raises(DataValidationError, match="Missing required column"):
        clean_sales_data(bad_df)


def test_empty_csv_raises_validation_error(tmp_path: Path) -> None:
    """An empty file raises DataValidationError instead of crashing."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(DataValidationError, match="empty"):
        load_and_clean_sales_csv(empty_csv)


def test_minimal_four_column_csv_populates_optional_defaults() -> None:
    """A minimal 4-column CSV succeeds and populates optional columns safely."""
    minimal_csv = BytesIO(
        b"Date,Product_ID,Units_Sold,Current_Stock\n"
        b"2025-01-01,SKU-A,10,50\n"
        b"2025-01-02,SKU-A,15,35\n"
    )

    cleaned, report = load_and_clean_sales_csv(minimal_csv)

    assert report.final_rows == 2
    assert list(cleaned["product_name"]) == ["SKU-A", "SKU-A"]
    assert list(cleaned["category"]) == ["Uncategorized", "Uncategorized"]
    assert (cleaned["unit_price"] == 0.0).all()
    assert (cleaned["lead_time_days"] == 7).all()


def test_invalid_dates_and_negative_stock_handled_safely() -> None:
    """Invalid date rows are dropped and negative stock values are clipped to 0."""
    messy_df = pd.DataFrame(
        {
            "date": ["2025-01-01", "not-a-date", "2025-01-02"],
            "product_id": ["SKU-1", "SKU-1", "SKU-1"],
            "units_sold": [10, 5, 12],
            "current_stock": [20, 15, -4],
        }
    )

    cleaned, report = clean_sales_data(messy_df)

    assert report.invalid_dates_dropped == 1
    assert report.negative_stock_clipped == 1
    assert report.final_rows == 2
    assert (cleaned["current_stock"] >= 0).all()


def test_file_size_guard_rejects_oversized_upload() -> None:
    """Oversized CSV uploads are rejected before parsing."""
    large_buffer = BytesIO(b"a" * 2048)

    with pytest.raises(DataValidationError, match="maximum allowed size"):
        load_and_clean_sales_csv(large_buffer, max_file_size_mb=0.001)


def test_sales_and_product_summaries() -> None:
    """Overall and per-product summary metrics match exact expected values."""
    df = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"],
            "product_id": ["SKU-1", "SKU-1", "SKU-2", "SKU-2"],
            "product_name": ["Tea", "Tea", "Coffee", "Coffee"],
            "category": ["Beverages"] * 4,
            "units_sold": [10, 20, 5, 15],
            "unit_price": [2.0, 2.0, 4.0, 4.0],
            "current_stock": [100, 80, 50, 35],
            "lead_time_days": [5, 5, 3, 3],
        }
    )

    cleaned, _ = clean_sales_data(df)
    overall = compute_sales_summary(cleaned)
    per_sku = compute_product_summary(cleaned).set_index("product_id")

    assert overall["total_rows"] == 4
    assert overall["num_products"] == 2
    assert overall["total_units_sold"] == 50
    assert overall["total_revenue"] == 140.0
    assert per_sku.loc["SKU-1", "avg_daily_sales"] == 15.0
    assert per_sku.loc["SKU-1", "latest_stock"] == 80
    assert per_sku.loc["SKU-2", "total_revenue"] == 80.0
