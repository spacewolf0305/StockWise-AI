"""CSV/Excel ingestion, smart column mapping, cleaning, and sales summary utilities.

Handles both local file paths and uploaded file-like buffers (e.g., Streamlit's
UploadedFile), supports CSV and Excel (.xlsx) files, provides automatic alias
matching for Shopify / Tally / Vyapar exports, enforces defensive size/schema
checks, repairs raw POS anomalies without future data leakage, and produces
summary statistics.
"""

from __future__ import annotations

import re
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

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "product_name",
    "category",
    "unit_price",
    "unit_cost",
    "lead_time_days",
    "supplier_name",
    "moq",
    "case_pack_size",
)

ALL_CANONICAL_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

DEFAULT_MAX_FILE_SIZE_MB = 20.0
DEFAULT_LEAD_TIME_DAYS = 7
DEFAULT_SUPPLIER_NAME = "Default Supplier"

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": (
        "date",
        "order date",
        "created at",
        "sale date",
        "transaction date",
        "invoice date",
        "bill date",
        "day",
    ),
    "product_id": (
        "product id",
        "sku",
        "lineitem sku",
        "variant sku",
        "item code",
        "item id",
        "product code",
        "barcode",
    ),
    "units_sold": (
        "units sold",
        "qty sold",
        "quantity sold",
        "lineitem quantity",
        "quantity",
        "qty",
        "units",
        "sold",
        "sales qty",
    ),
    "current_stock": (
        "current stock",
        "stock on hand",
        "on hand",
        "available",
        "inventory",
        "inventory qty",
        "variant inventory qty",
        "closing stock",
        "stock",
        "balance qty",
    ),
    "product_name": (
        "product name",
        "lineitem name",
        "title",
        "item name",
        "product",
        "name",
        "description",
    ),
    "category": (
        "category",
        "product type",
        "type",
        "department",
        "group",
        "item group",
    ),
    "unit_price": (
        "unit price",
        "lineitem price",
        "variant price",
        "selling price",
        "retail price",
        "price",
        "mrp",
        "rate",
    ),
    "unit_cost": (
        "unit cost",
        "cost per item",
        "wholesale cost",
        "purchase price",
        "buy price",
        "cogs",
        "cost",
    ),
    "lead_time_days": (
        "lead time days",
        "lead time",
        "supplier lead time",
        "restock days",
        "delivery days",
    ),
    "supplier_name": (
        "supplier name",
        "supplier",
        "vendor",
        "manufacturer",
        "brand",
    ),
    "moq": (
        "moq",
        "minimum order quantity",
        "min order qty",
        "minimum order",
    ),
    "case_pack_size": (
        "case pack size",
        "case pack",
        "pack size",
        "units per case",
        "carton size",
        "lot size",
    ),
}

FileSource = Union[str, Path, BinaryIO, TextIO, BytesIO, StringIO]


class DataValidationError(ValueError):
    """Raised when an uploaded or local sales file fails validation."""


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


def _normalize_header(name: object) -> str:
    """Normalize a column header for case/separator-insensitive matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _check_file_size(source: FileSource, max_file_size_mb: float) -> None:
    """Reject oversized file inputs early to prevent excessive memory usage."""
    max_bytes = int(max_file_size_mb * 1024 * 1024)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path}")
        if not path.is_file():
            raise DataValidationError(f"Path is not a file: {path}")
        if path.stat().st_size == 0:
            raise DataValidationError("The file is empty.")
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
            raise DataValidationError("The uploaded file is empty.")
        if size > max_bytes:
            raise DataValidationError(
                f"Uploaded file exceeds maximum allowed size of {max_file_size_mb:.1f} MB."
            )


def _detect_extension(source: FileSource, filename: str | None) -> str:
    """Detect lowercase file extension from filename, Path, or file-like name attr."""
    if filename:
        return Path(filename).suffix.lower()
    if isinstance(source, (str, Path)):
        return Path(source).suffix.lower()
    name_attr = getattr(source, "name", None)
    if isinstance(name_attr, str):
        return Path(name_attr).suffix.lower()
    return ".csv"


def load_tabular_file(
    source: FileSource,
    filename: str | None = None,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> pd.DataFrame:
    """Safely load a CSV or Excel (.xlsx) sales file from a path or uploaded buffer."""
    _check_file_size(source, max_file_size_mb=max_file_size_mb)
    ext = _detect_extension(source, filename)

    try:
        if ext == ".xlsx":
            df = pd.read_excel(source, engine="openpyxl")
        elif ext == ".xls":
            raise DataValidationError(
                "Legacy .xls files are not supported. Please re-save as .xlsx or .csv."
            )
        else:
            df = pd.read_csv(source)
    except DataValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV file contains no data or headers.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Malformed CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            "Unable to decode CSV file. Please save it using UTF-8 encoding."
        ) from exc
    except Exception as exc:
        raise DataValidationError(f"Unable to read uploaded file: {exc}") from exc

    if df.empty:
        raise DataValidationError("The file has headers but zero data rows.")

    return df


def load_raw_csv(
    source: FileSource,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> pd.DataFrame:
    """Safely load a sales CSV from a local path or file-like buffer."""
    return load_tabular_file(source, max_file_size_mb=max_file_size_mb)


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Suggest best source column for each canonical StockWise field.

    Never reuses the same source column for two different canonical fields.
    """
    normalized_pairs = [(col, _normalize_header(col)) for col in columns]
    used_sources: set[str] = set()
    mapping: dict[str, str | None] = {}

    for canonical in ALL_CANONICAL_COLUMNS:
        aliases = COLUMN_ALIASES.get(canonical, (canonical,))
        match: str | None = None

        # Pass 1: exact normalized match in alias priority order
        for alias in aliases:
            alias_norm = _normalize_header(alias)
            for orig, norm in normalized_pairs:
                if orig in used_sources:
                    continue
                if norm == alias_norm:
                    match = orig
                    break
            if match is not None:
                break

        # Pass 2: gentle substring match for multi-word headers (e.g. "closing stock qty")
        if match is None:
            for alias in aliases:
                alias_norm = _normalize_header(alias)
                if len(alias_norm) < 4:
                    continue
                for orig, norm in normalized_pairs:
                    if orig in used_sources:
                        continue
                    if alias_norm in norm:
                        match = orig
                        break
                if match is not None:
                    break

        mapping[canonical] = match
        if match is not None:
            used_sources.add(match)

    return mapping


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> pd.DataFrame:
    """Rename mapped source columns to canonical StockWise column names."""
    result_cols: dict[str, pd.Series] = {}

    for canonical in ALL_CANONICAL_COLUMNS:
        source_col = mapping.get(canonical)
        if source_col is not None and source_col in df.columns:
            result_cols[canonical] = df[source_col].copy()

    if not result_cols:
        raise DataValidationError("No columns were mapped to StockWise fields.")

    return pd.DataFrame(result_cols)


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


def clean_sales_data(
    df: pd.DataFrame,
    aggregate_order_rows: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate and clean raw retail sales data without look-ahead leakage.

    Key cleaning rules:
    1. Normalize column names and populate sensible defaults for optional columns.
    2. Strip stray whitespace in product IDs and drop blank IDs.
    3. Parse dates strictly (dropping unparseable dates).
    4. Either remove duplicate (product_id, date) rows (default) or aggregate
       multiple order lines per day when aggregate_order_rows=True (Shopify Orders).
    5. Sort chronologically per product before causal imputation.
    6. Treat negative units_sold as corrupted values and impute using causal
       forward-fill (with backward-fill only for leading missing rows).
    7. Clip negative stock/cost values to 0 and enforce clean numeric dtypes.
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

    # 2. Populate optional metadata & purchasing columns if omitted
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

    if "supplier_name" not in cleaned.columns:
        cleaned["supplier_name"] = DEFAULT_SUPPLIER_NAME
    else:
        cleaned["supplier_name"] = (
            cleaned["supplier_name"]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .fillna(DEFAULT_SUPPLIER_NAME)
        ).astype(str)

    if "unit_price" not in cleaned.columns:
        cleaned["unit_price"] = 0.0
    if "unit_cost" not in cleaned.columns:
        cleaned["unit_cost"] = 0.0
    if "lead_time_days" not in cleaned.columns:
        cleaned["lead_time_days"] = DEFAULT_LEAD_TIME_DAYS
    if "moq" not in cleaned.columns:
        cleaned["moq"] = 1
    if "case_pack_size" not in cleaned.columns:
        cleaned["case_pack_size"] = 1

    # 3. Parse dates safely and drop unparseable rows
    parsed_dates = pd.to_datetime(cleaned["date"], errors="coerce")
    # Normalize timezone-aware timestamps (e.g. Shopify "2025-01-01 10:15:00 +0000") to calendar dates
    if isinstance(parsed_dates.dtype, pd.DatetimeTZDtype):
        parsed_dates = parsed_dates.dt.tz_convert(None)
    cleaned["date"] = parsed_dates.dt.normalize()

    invalid_dates_dropped = int(cleaned["date"].isna().sum())
    cleaned = cleaned.loc[cleaned["date"].notna()].copy()

    if cleaned.empty:
        raise DataValidationError("No valid rows remain after parsing dates.")

    # 4. Coerce numeric columns
    numeric_cols = (
        "units_sold",
        "current_stock",
        "unit_price",
        "unit_cost",
        "lead_time_days",
        "moq",
        "case_pack_size",
    )
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 5. Deduplicate OR aggregate multiple transaction rows per (product_id, date)
    rows_before_collapse = len(cleaned)
    if aggregate_order_rows:
        # Preserve negative values count cleanly before summing valid daily demand
        negative_sales_mask_pre = cleaned["units_sold"] < 0
        negative_sales_repaired = int(negative_sales_mask_pre.sum())
        cleaned.loc[negative_sales_mask_pre, "units_sold"] = np.nan

        missing_sales_imputed = int(cleaned["units_sold"].isna().sum())
        cleaned = (
            cleaned.sort_values(["product_id", "date"])
            .groupby(["product_id", "date"], as_index=False)
            .agg(
                product_name=("product_name", "last"),
                category=("category", "last"),
                units_sold=("units_sold", lambda s: s.sum(min_count=1)),
                unit_price=("unit_price", "last"),
                unit_cost=("unit_cost", "last"),
                current_stock=("current_stock", "last"),
                lead_time_days=("lead_time_days", "last"),
                supplier_name=("supplier_name", "last"),
                moq=("moq", "last"),
                case_pack_size=("case_pack_size", "last"),
            )
        )
        duplicates_removed = rows_before_collapse - len(cleaned)
    else:
        cleaned = cleaned.drop_duplicates(subset=["product_id", "date"], keep="first").copy()
        duplicates_removed = rows_before_collapse - len(cleaned)
        missing_sales_imputed = 0
        negative_sales_repaired = 0

    # 6. Sort chronologically per SKU before causal imputation
    cleaned = cleaned.sort_values(["product_id", "date"]).reset_index(drop=True)

    # 7. Audit & repair missing and negative units_sold causally (no future leakage)
    if not aggregate_order_rows:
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

    # 8. Clean current_stock and purchasing columns
    negative_stock_clipped = int((cleaned["current_stock"] < 0).sum())
    cleaned["current_stock"] = (
        cleaned.groupby("product_id")["current_stock"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(0.0)
        .clip(lower=0.0)
        .round()
        .astype(int)
    )

    for price_col in ("unit_price", "unit_cost"):
        cleaned[price_col] = (
            cleaned.groupby("product_id")[price_col]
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

    for int_col in ("moq", "case_pack_size"):
        cleaned[int_col] = (
            cleaned.groupby("product_id")[int_col]
            .transform(lambda s: s.fillna(s.median()))
            .fillna(1.0)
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
    aggregate_order_rows: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Convenience helper: load, validate, and clean a CSV/Excel file in one call."""
    raw_df = load_tabular_file(source, max_file_size_mb=max_file_size_mb)
    return clean_sales_data(raw_df, aggregate_order_rows=aggregate_order_rows)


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
