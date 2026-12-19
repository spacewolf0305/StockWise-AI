"""CSV ingestion, schema validation, data cleaning, and sales summary utilities.

Handles both local file paths and uploaded file-like buffers (e.g., Streamlit's
UploadedFile), enforces defensive size/schema checks, repairs raw POS anomalies
without future data leakage, and produces summary statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO, TextIO, Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "product_id",
    "units_sold",
    "current_stock",
)

DEFAULT_MAX_FILE_SIZE_MB = 20.0
DEFAULT_LEAD_TIME_DAYS = 7

FileSource = Union[str, Path, BinaryIO, TextIO, BytesIO, StringIO]


class DataValidationError(ValueError):
    """Raised when an uploaded or local sales CSV fails validation."""


@dataclass(frozen=True)
class CleaningReport:
    """Audit trail summarizing every cleaning action applied to raw sales data."""

    initial_rows: int
    final_rows: int
    whitespace_fixed: int
    invalid_dates_dropped: int
    empty_product_ids_dropped: int
    duplicates_removed: int
    missing_sales_imputed: int
    negative_sales_repaired: int
    negative_stock_clipped: int


def _check_file_size(source: FileSource, max_file_size_mb: float) -> None:
    """Reject oversized CSV inputs early to prevent excessive memory usage."""
    max_bytes = int(max_file_size_mb * 1024 * 1024)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path}")
        if not path.is_file():
            raise DataValidationError(f"Path is not a file: {path}")
        if path.stat().st_size == 0:
            raise DataValidationError("The CSV file is empty.")
        if path.stat().st_size > max_bytes:
            raise DataValidationError(
                f"File exceeds maximum allowed size of {max_file_size_mb:.1f} MB."
            )
    elif hasattr(source, "seek") and hasattr(source, "tell"):
        current_pos = source.tell()
        source.seek(0, 2)  # Seek to end
        size = source.tell()
        source.seek(current_pos)
        if size == 0:
            raise DataValidationError("The uploaded CSV file is empty.")
        if size > max_bytes:
            raise DataValidationError(
                f"Uploaded file exceeds maximum allowed size of {max_file_size_mb:.1f} MB."
            )


def load_raw_csv(
    source: FileSource,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> pd.DataFrame:
    """Safely load a sales CSV from a local path or file-like buffer."""
    _check_file_size(source, max_file_size_mb=max_file_size_mb)

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV file contains no data or headers.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Malformed CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            "Unable to decode CSV file. Please save it using UTF-8 encoding."
        ) from exc

    if df.empty:
        raise DataValidationError("The CSV file has headers but zero data rows.")

    return df


def validate_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers and verify all required columns are present."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataValidationError("Dataset is empty.")

    normalized = df.copy()
    normalized.columns = [str(col).strip().lower() for col in normalized.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in normalized.columns]
    if missing:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    return normalized


def clean_sales_data(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate and clean raw retail sales data without look-ahead leakage.

    Key cleaning rules:
    1. Normalize column names and populate sensible defaults for optional columns.
    2. Strip stray whitespace in product IDs and drop blank IDs.
    3. Parse dates strictly (dropping unparseable dates).
    4. Remove exact and same-(product_id, date) duplicate rows.
    5. Sort chronologically per product before causal imputation.
    6. Treat negative units_sold as corrupted values and impute using causal
       forward-fill (with backward-fill only for leading missing rows).
    7. Clip negative stock values to 0 and enforce clean numeric dtypes.
    """
    cleaned = validate_raw_dataframe(df)
    initial_rows = len(cleaned)

    # 1. Strip whitespace in product_id and detect blank IDs
    raw_pid = cleaned["product_id"].astype("string")
    stripped_pid = raw_pid.str.strip()
    whitespace_fixed = int((raw_pid.notna() & (raw_pid != stripped_pid)).sum())
    cleaned["product_id"] = stripped_pid

    valid_pid_mask = cleaned["product_id"].notna() & (cleaned["product_id"] != "")
    empty_product_ids_dropped = int((~valid_pid_mask).sum())
    cleaned = cleaned.loc[valid_pid_mask].copy()
    cleaned["product_id"] = cleaned["product_id"].astype(str)

    # 2. Populate optional metadata columns if not supplied in a minimal CSV
    if "product_name" not in cleaned.columns:
        cleaned["product_name"] = cleaned["product_id"]
    else:
        cleaned["product_name"] = (
            cleaned["product_name"].astype("string").str.strip().fillna(cleaned["product_id"])
        ).astype(str)

    if "category" not in cleaned.columns:
        cleaned["category"] = "Uncategorized"
    else:
        cleaned["category"] = (
            cleaned["category"].astype("string").str.strip().fillna("Uncategorized")
        ).astype(str)

    if "unit_price" not in cleaned.columns:
        cleaned["unit_price"] = 0.0
    if "lead_time_days" not in cleaned.columns:
        cleaned["lead_time_days"] = DEFAULT_LEAD_TIME_DAYS

    # 3. Parse dates safely and drop unparseable rows
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    invalid_dates_dropped = int(cleaned["date"].isna().sum())
    cleaned = cleaned.loc[cleaned["date"].notna()].copy()

    if cleaned.empty:
        raise DataValidationError("No valid rows remain after parsing dates.")

    # 4. Coerce numeric columns
    for col in ("units_sold", "current_stock", "unit_price", "lead_time_days"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 5. Deduplicate: enforce at most one record per (product_id, date)
    rows_before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["product_id", "date"], keep="first").copy()
    duplicates_removed = rows_before_dedup - len(cleaned)

    # 6. Sort chronologically per SKU before causal imputation
    cleaned = cleaned.sort_values(["product_id", "date"]).reset_index(drop=True)

    # 7. Audit & repair missing and negative units_sold causally (no future leakage)
    missing_sales_imputed = int(cleaned["units_sold"].isna().sum())
    negative_sales_mask = cleaned["units_sold"] < 0
    negative_sales_repaired = int(negative_sales_mask.sum())
    cleaned.loc[negative_sales_mask, "units_sold"] = np.nan

    cleaned["units_sold"] = (
        cleaned.groupby("product_id")["units_sold"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(0.0)
        .clip(lower=0.0)
        .round()
        .astype(int)
    )

    # 8. Clean current_stock, unit_price, and lead_time_days
    negative_stock_clipped = int((cleaned["current_stock"] < 0).sum())
    cleaned["current_stock"] = (
        cleaned.groupby("product_id")["current_stock"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(0.0)
        .clip(lower=0.0)
        .round()
        .astype(int)
    )

    cleaned["unit_price"] = (
        cleaned.groupby("product_id")["unit_price"]
        .transform(lambda s: s.fillna(s.median()))
        .fillna(0.0)
        .clip(lower=0.0)
        .astype(float)
    )

    cleaned["lead_time_days"] = (
        cleaned.groupby("product_id")["lead_time_days"]
        .transform(lambda s: s.fillna(s.median()))
        .fillna(DEFAULT_LEAD_TIME_DAYS)
        .clip(lower=1.0)
        .round()
        .astype(int)
    )

    report = CleaningReport(
        initial_rows=initial_rows,
        final_rows=len(cleaned),
        whitespace_fixed=whitespace_fixed,
        invalid_dates_dropped=invalid_dates_dropped,
        empty_product_ids_dropped=empty_product_ids_dropped,
        duplicates_removed=duplicates_removed,
        missing_sales_imputed=missing_sales_imputed,
        negative_sales_repaired=negative_sales_repaired,
        negative_stock_clipped=negative_stock_clipped,
    )

    return cleaned, report


def load_and_clean_sales_csv(
    source: FileSource,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Convenience helper: load, validate, and clean a CSV in one call."""
    raw_df = load_raw_csv(source, max_file_size_mb=max_file_size_mb)
    return clean_sales_data(raw_df)


def compute_sales_summary(df: pd.DataFrame) -> dict[str, object]:
    """Compute overall high-level KPIs from a cleaned sales DataFrame."""
    revenue = float((df["units_sold"] * df["unit_price"]).sum())
    total_units = int(df["units_sold"].sum())
    num_products = int(df["product_id"].nunique())
    date_min = df["date"].min()
    date_max = df["date"].max()
    total_days = int((date_max - date_min).days) + 1

    return {
        "total_rows": len(df),
        "num_products": num_products,
        "date_start": date_min.strftime("%Y-%m-%d"),
        "date_end": date_max.strftime("%Y-%m-%d"),
        "total_days": total_days,
        "total_units_sold": total_units,
        "total_revenue": round(revenue, 2),
        "avg_daily_units_per_sku": round(float(df["units_sold"].mean()), 2),
    }


def compute_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-SKU sales statistics and latest-day inventory snapshot."""
    ordered = df.sort_values(["product_id", "date"]).copy()
    ordered["revenue"] = ordered["units_sold"] * ordered["unit_price"]

    summary = (
        ordered.groupby("product_id", as_index=False)
        .agg(
            product_name=("product_name", "last"),
            category=("category", "last"),
            days_recorded=("date", "count"),
            total_units_sold=("units_sold", "sum"),
            avg_daily_sales=("units_sold", "mean"),
            std_daily_sales=("units_sold", "std"),
            min_daily_sales=("units_sold", "min"),
            max_daily_sales=("units_sold", "max"),
            latest_stock=("current_stock", "last"),
            lead_time_days=("lead_time_days", "last"),
            unit_price=("unit_price", "last"),
            total_revenue=("revenue", "sum"),
        )
    )

    summary["avg_daily_sales"] = summary["avg_daily_sales"].round(2)
    summary["std_daily_sales"] = summary["std_daily_sales"].fillna(0.0).round(2)
    summary["total_revenue"] = summary["total_revenue"].round(2)
    return summary


def main() -> None:
    """CLI entry point to validate, clean, and summarize data/sample_sales.csv."""
    sample_path = Path("data/sample_sales.csv")
    cleaned_df, report = load_and_clean_sales_csv(sample_path)
    overall = compute_sales_summary(cleaned_df)
    per_product = compute_product_summary(cleaned_df)

    print("=== Cleaning Report ===")
    print(f"Initial rows             : {report.initial_rows}")
    print(f"Final clean rows         : {report.final_rows}")
    print(f"Whitespace IDs fixed     : {report.whitespace_fixed}")
    print(f"Duplicates removed       : {report.duplicates_removed}")
    print(f"Invalid dates dropped    : {report.invalid_dates_dropped}")
    print(f"Missing sales imputed    : {report.missing_sales_imputed}")
    print(f"Negative sales repaired  : {report.negative_sales_repaired}")
    print(f"Negative stock clipped   : {report.negative_stock_clipped}")

    print("\n=== Overall Sales Summary ===")
    for key, value in overall.items():
        print(f"{key:25s}: {value}")

    print("\n=== Per-Product Summary ===")
    display_cols = [
        "product_id",
        "product_name",
        "total_units_sold",
        "avg_daily_sales",
        "std_daily_sales",
        "latest_stock",
        "lead_time_days",
        "total_revenue",
    ]
    print(per_product[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
