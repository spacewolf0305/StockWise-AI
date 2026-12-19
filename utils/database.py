"""SQLite persistence layer for cleaned StockWise AI retail sales records.

Uses Python's built-in sqlite3 module with:
- Schema-level constraints (composite PRIMARY KEY and CHECK constraints)
- Parameterized SQL queries (? placeholders) to prevent SQL injection
- Explicit connection closing (safe on Windows) and atomic transactions
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DEFAULT_DB_PATH = Path(os.getenv("DATABASE_PATH", "data/stockwise.db"))

TABLE_COLUMNS: tuple[str, ...] = (
    "date",
    "product_id",
    "product_name",
    "category",
    "units_sold",
    "unit_price",
    "current_stock",
    "lead_time_days",
)

CREATE_SALES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sales_records (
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

CREATE_DATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_sales_records_date
ON sales_records (date);
"""

UPSERT_SALES_SQL = """
INSERT OR REPLACE INTO sales_records (
    product_id,
    date,
    product_name,
    category,
    units_sold,
    unit_price,
    current_stock,
    lead_time_days
) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
"""


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create the SQLite database file and sales_records schema if absent."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(CREATE_SALES_TABLE_SQL)
            conn.execute(CREATE_DATE_INDEX_SQL)

    return path


def save_sales_data(
    df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
    replace_existing: bool = True,
) -> int:
    """Persist a cleaned sales DataFrame to SQLite atomically.

    Args:
        df: Cleaned sales DataFrame containing TABLE_COLUMNS.
        db_path: Target SQLite database file path.
        replace_existing: If True, replaces all existing rows inside the same
            transaction. If False, upserts rows by (product_id, date).

    Returns:
        Number of rows written.
    """
    missing = [col for col in TABLE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot save to SQLite; missing columns: {', '.join(missing)}")

    path = init_db(db_path)

    date_strings = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    records = list(
        zip(
            df["product_id"].astype(str),
            date_strings,
            df["product_name"].astype(str),
            df["category"].astype(str),
            df["units_sold"].astype(int),
            df["unit_price"].astype(float),
            df["current_stock"].astype(int),
            df["lead_time_days"].astype(int),
        )
    )

    with closing(sqlite3.connect(path)) as conn:
        with conn:
            if replace_existing:
                conn.execute("DELETE FROM sales_records;")
            conn.executemany(UPSERT_SALES_SQL, records)

    return len(records)


def load_sales_data(
    db_path: Path | str = DEFAULT_DB_PATH,
    product_id: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load sales records from SQLite using parameterized filters."""
    path = init_db(db_path)

    query = (
        "SELECT date, product_id, product_name, category, "
        "units_sold, unit_price, current_stock, lead_time_days "
        "FROM sales_records"
    )
    conditions: list[str] = []
    params: list[str] = []

    if product_id is not None:
        conditions.append("product_id = ?")
        params.append(product_id)
    if start_date is not None:
        conditions.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        conditions.append("date <= ?")
        params.append(end_date)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY product_id ASC, date ASC;"

    with closing(sqlite3.connect(path)) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        return pd.DataFrame(columns=list(TABLE_COLUMNS))

    df["date"] = pd.to_datetime(df["date"])
    df["units_sold"] = df["units_sold"].astype(int)
    df["unit_price"] = df["unit_price"].astype(float)
    df["current_stock"] = df["current_stock"].astype(int)
    df["lead_time_days"] = df["lead_time_days"].astype(int)
    return df


def list_products(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, str]]:
    """Return distinct product metadata sorted by product_id."""
    path = init_db(db_path)
    query = """
        SELECT product_id, MAX(product_name) AS product_name, MAX(category) AS category
        FROM sales_records
        GROUP BY product_id
        ORDER BY product_id ASC;
    """
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(query).fetchall()

    return [
        {"product_id": row[0], "product_name": row[1], "category": row[2]}
        for row in rows
    ]


def main() -> None:
    """CLI entry point: clean data/sample_sales.csv, store in SQLite, and verify queries."""
    from utils.data_loader import load_and_clean_sales_csv

    cleaned_df, _ = load_and_clean_sales_csv("data/sample_sales.csv")
    rows_saved = save_sales_data(cleaned_df, db_path=DEFAULT_DB_PATH, replace_existing=True)

    reloaded_df = load_sales_data(db_path=DEFAULT_DB_PATH)
    sku_102_df = load_sales_data(
        db_path=DEFAULT_DB_PATH,
        product_id="SKU-102",
        start_date="2025-12-25",
    )
    products = list_products(db_path=DEFAULT_DB_PATH)

    print(f"Database path        : {DEFAULT_DB_PATH}")
    print(f"Rows saved           : {rows_saved}")
    print(f"Rows reloaded        : {len(reloaded_df)}")
    print(f"Distinct SKUs in DB  : {len(products)}")
    print("\nFiltered query check (SKU-102 from 2025-12-25 onward):")
    print(
        sku_102_df[["date", "product_id", "units_sold", "current_stock"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
