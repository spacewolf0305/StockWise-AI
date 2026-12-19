"""Unit tests for the StockWise AI synthetic sales dataset generator."""

from pathlib import Path

import pandas as pd
import pytest

from utils.data_generator import DEFAULT_PRODUCTS, generate_sample_dataset

EXPECTED_COLUMNS = [
    "date",
    "product_id",
    "product_name",
    "category",
    "units_sold",
    "unit_price",
    "current_stock",
    "lead_time_days",
]


def test_clean_dataset_schema_and_values(tmp_path: Path) -> None:
    """Clean generation produces valid non-negative sales, stock, and exact schema."""
    output_csv = tmp_path / "clean_sales.csv"
    df = generate_sample_dataset(
        output_path=output_csv,
        start_date="2025-01-01",
        end_date="2025-01-31",
        seed=42,
        include_anomalies=False,
    )

    assert output_csv.exists()
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 31 * len(DEFAULT_PRODUCTS)
    assert df["units_sold"].isna().sum() == 0
    assert (df["units_sold"] >= 0).all()
    assert (df["current_stock"] >= 0).all()
    assert df.duplicated().sum() == 0


def test_deterministic_reproducibility(tmp_path: Path) -> None:
    """Running with the same seed produces byte-for-byte identical DataFrames."""
    df_first = generate_sample_dataset(
        output_path=tmp_path / "run1.csv",
        start_date="2025-01-01",
        end_date="2025-03-31",
        seed=123,
        include_anomalies=True,
    )
    df_second = generate_sample_dataset(
        output_path=tmp_path / "run2.csv",
        start_date="2025-01-01",
        end_date="2025-03-31",
        seed=123,
        include_anomalies=True,
    )

    pd.testing.assert_frame_equal(df_first, df_second)


def test_anomalies_injected_as_expected(tmp_path: Path) -> None:
    """Anomaly mode introduces missing, negative, whitespace, and duplicate rows."""
    df = generate_sample_dataset(
        output_path=tmp_path / "raw_sales.csv",
        start_date="2025-01-01",
        end_date="2025-03-31",
        seed=42,
        include_anomalies=True,
    )

    assert df["units_sold"].isna().sum() == 12
    assert (df["units_sold"] < 0).sum() == 3
    assert (df["product_id"] != df["product_id"].str.strip()).sum() == 4
    assert df.duplicated().sum() == 5


def test_invalid_date_range_raises_value_error(tmp_path: Path) -> None:
    """Reversed start/end dates raise a clear ValueError."""
    with pytest.raises(ValueError, match="Invalid date range"):
        generate_sample_dataset(
            output_path=tmp_path / "bad.csv",
            start_date="2025-12-31",
            end_date="2025-01-01",
        )
