"""Realistic synthetic retail sales dataset generator for StockWise AI.

Generates 18 months of daily sales and inventory records across 6 small-retail
SKUs with distinct demand patterns (trend, annual seasonality, day-of-week
effects, and Poisson count variance). Optionally injects a small, deterministic
set of raw POS anomalies (missing values, negative typos, whitespace, and
duplicates) so Phase 2 data validation and cleaning can be tested realistically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT_PATH = Path("data/sample_sales.csv")
DEFAULT_START_DATE = "2024-07-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_SEED = 42


@dataclass(frozen=True)
class ProductProfile:
    """Configuration defining realistic demand and inventory behavior for one SKU."""

    product_id: str
    product_name: str
    category: str
    base_demand: float
    trend_per_year: float
    weekend_multiplier: float
    seasonal_amplitude: float
    seasonal_peak_month: int
    unit_price: float
    lead_time_days: int
    target_ending_stock: int


DEFAULT_PRODUCTS: tuple[ProductProfile, ...] = (
    ProductProfile(
        product_id="SKU-101",
        product_name="Organic Green Tea (50g)",
        category="Beverages",
        base_demand=18.0,
        trend_per_year=0.08,
        weekend_multiplier=1.18,
        seasonal_amplitude=0.10,
        seasonal_peak_month=1,
        unit_price=8.99,
        lead_time_days=5,
        target_ending_stock=145,
    ),
    ProductProfile(
        product_id="SKU-102",
        product_name="Artisan Cold Brew Coffee",
        category="Beverages",
        base_demand=24.0,
        trend_per_year=0.18,
        weekend_multiplier=1.30,
        seasonal_amplitude=0.35,
        seasonal_peak_month=7,
        unit_price=5.49,
        lead_time_days=6,
        target_ending_stock=35,
    ),
    ProductProfile(
        product_id="SKU-103",
        product_name="Sourdough Sandwich Bread",
        category="Bakery",
        base_demand=32.0,
        trend_per_year=0.05,
        weekend_multiplier=1.35,
        seasonal_amplitude=0.05,
        seasonal_peak_month=11,
        unit_price=6.50,
        lead_time_days=2,
        target_ending_stock=50,
    ),
    ProductProfile(
        product_id="SKU-104",
        product_name="Stainless Steel Water Bottle",
        category="Home & Living",
        base_demand=7.0,
        trend_per_year=-0.05,
        weekend_multiplier=1.15,
        seasonal_amplitude=0.28,
        seasonal_peak_month=6,
        unit_price=24.99,
        lead_time_days=10,
        target_ending_stock=280,
    ),
    ProductProfile(
        product_id="SKU-105",
        product_name="Dark Chocolate Almond Bar",
        category="Snacks",
        base_demand=22.0,
        trend_per_year=0.12,
        weekend_multiplier=1.25,
        seasonal_amplitude=0.30,
        seasonal_peak_month=12,
        unit_price=4.25,
        lead_time_days=4,
        target_ending_stock=70,
    ),
    ProductProfile(
        product_id="SKU-106",
        product_name="Vanilla Soy Scented Candle",
        category="Home & Living",
        base_demand=10.0,
        trend_per_year=0.02,
        weekend_multiplier=1.20,
        seasonal_amplitude=0.45,
        seasonal_peak_month=12,
        unit_price=16.00,
        lead_time_days=7,
        target_ending_stock=190,
    ),
)


def simulate_product_sales(
    profile: ProductProfile,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate daily unit sales and realistic end-of-day stock for one product."""
    n_days = len(dates)
    day_index = np.arange(n_days, dtype=float)

    # 1. Linear growth/decline trend over time
    trend_factor = 1.0 + profile.trend_per_year * (day_index / 365.0)

    # 2. Smooth annual seasonality peaking at seasonal_peak_month
    month_radians = 2.0 * np.pi * (dates.month.to_numpy() - profile.seasonal_peak_month) / 12.0
    seasonal_factor = 1.0 + profile.seasonal_amplitude * np.cos(month_radians)

    # 3. Day-of-week effect: higher retail traffic Fri(4)-Sun(6), slight Monday(0) dip
    weekday = dates.day_of_week.to_numpy()
    dow_factor = np.ones(n_days, dtype=float)
    dow_factor[weekday == 0] = 0.90
    dow_factor[weekday >= 4] = profile.weekend_multiplier

    # Expected daily demand rate (clipped above 0.5 to avoid degenerate zeros)
    expected_demand = np.clip(
        profile.base_demand * trend_factor * seasonal_factor * dow_factor,
        a_min=0.5,
        a_max=None,
    )

    # Draw integer unit sales from a Poisson distribution (standard for count data)
    units_sold = rng.poisson(lam=expected_demand).astype(int)

    # Simulate realistic sawtooth inventory history ending at target_ending_stock
    stock = np.zeros(n_days, dtype=int)
    stock[-1] = profile.target_ending_stock
    batch_size = max(int(round(profile.base_demand * 14)), 20)
    max_capacity = max(int(round(batch_size * 1.4)), profile.target_ending_stock + 20)
    min_floor = max(int(round(profile.base_demand * 2)), 10)

    for i in range(n_days - 2, -1, -1):
        prev_stock = stock[i + 1] + int(units_sold[i + 1])
        if prev_stock > max_capacity:
            prev_stock = max(prev_stock - batch_size, min_floor)
        stock[i] = prev_stock

    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "product_id": profile.product_id,
            "product_name": profile.product_name,
            "category": profile.category,
            "units_sold": units_sold,
            "unit_price": profile.unit_price,
            "current_stock": stock,
            "lead_time_days": profile.lead_time_days,
        }
    )


def inject_realistic_anomalies(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Inject a small, controlled set of raw POS data issues for Phase 2 cleaning.

    Anomalies are restricted to dates before the final 14 days so recent ending
    inventory levels remain intact.
    """
    corrupted = df.copy()
    corrupted["units_sold"] = corrupted["units_sold"].astype(float)

    max_date = pd.to_datetime(corrupted["date"]).max()
    cutoff_date = max_date - pd.Timedelta(days=14)
    eligible_indices = corrupted.index[pd.to_datetime(corrupted["date"]) < cutoff_date].to_numpy()

    if len(eligible_indices) < 25:
        return corrupted

    chosen = rng.choice(eligible_indices, size=24, replace=False)
    missing_idx = chosen[:12]
    negative_idx = chosen[12:15]
    whitespace_idx = chosen[15:19]
    duplicate_idx = chosen[19:24]

    # 1. Missing sales entries (NaN)
    corrupted.loc[missing_idx, "units_sold"] = np.nan

    # 2. Invalid negative unit sales (e.g., uncleaned return/typo)
    corrupted.loc[negative_idx, "units_sold"] = -2.0

    # 3. Stray whitespace in product IDs
    corrupted.loc[whitespace_idx, "product_id"] = (
        " " + corrupted.loc[whitespace_idx, "product_id"].astype(str) + " "
    )

    # 4. Duplicate exported POS rows
    duplicates = corrupted.loc[duplicate_idx].copy()
    corrupted = pd.concat([corrupted, duplicates], ignore_index=True)

    return corrupted


def generate_sample_dataset(
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    seed: int = DEFAULT_SEED,
    include_anomalies: bool = True,
) -> pd.DataFrame:
    """Generate the full multi-product sample dataset and save it as a CSV file."""
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    if len(dates) == 0:
        raise ValueError(f"Invalid date range: start_date={start_date} must be <= end_date={end_date}.")

    rng = np.random.default_rng(seed)
    frames = [simulate_product_sales(product, dates, rng) for product in DEFAULT_PRODUCTS]
    dataset = pd.concat(frames, ignore_index=True)

    if include_anomalies:
        dataset = inject_realistic_anomalies(dataset, rng)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_file, index=False)

    return dataset


def main() -> None:
    """CLI entry point to generate data/sample_sales.csv and print a dataset summary."""
    df = generate_sample_dataset()
    missing_count = int(df["units_sold"].isna().sum())
    negative_count = int((df["units_sold"] < 0).sum())
    duplicate_count = int(df.duplicated().sum())
    whitespace_count = int((df["product_id"] != df["product_id"].str.strip()).sum())

    print(f"Saved sample dataset to: {DEFAULT_OUTPUT_PATH}")
    print(f"Total rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique clean product IDs: {df['product_id'].str.strip().nunique()}")
    print("\nIntentional raw POS anomalies (for Phase 2 cleaning):")
    print(f"  - Missing units_sold : {missing_count}")
    print(f"  - Negative units_sold: {negative_count}")
    print(f"  - Whitespace IDs     : {whitespace_count}")
    print(f"  - Duplicate rows     : {duplicate_count}")
    print("\nLatest-day snapshot (ending stock per SKU):")
    latest = df[df["date"] == df["date"].max()][
        ["product_id", "product_name", "units_sold", "current_stock", "lead_time_days"]
    ]
    print(latest.to_string(index=False))


if __name__ == "__main__":
    main()
