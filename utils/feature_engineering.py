"""Leakage-free time-series feature engineering for StockWise AI.

Transforms cleaned daily retail sales history into supervised tabular features
suitable for both Scikit-learn models (Phase 3) and PyTorch neural networks
(Phase 4).

Key engineering guarantees:
- All lag and rolling statistics are computed strictly from past observations
  (shift >= 1), preventing target/future data leakage.
- Batch feature generation and single-step recursive feature generation share
  the exact same definitions to prevent training-serving skew.
- Train/test splitting is strictly chronological (never randomly shuffled).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET_COLUMN = "units_sold"
MIN_HISTORY_DAYS = 29  # 28-day rolling window + at least 1 supervised target row

FEATURE_COLUMNS: tuple[str, ...] = (
    "days_since_start",
    "day_of_week",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly time-ordered train/test split for one SKU's feature table."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    target_column: str = TARGET_COLUMN

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train_df[list(self.feature_columns)]

    @property
    def y_train(self) -> pd.Series:
        return self.train_df[self.target_column]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test_df[list(self.feature_columns)]

    @property
    def y_test(self) -> pd.Series:
        return self.test_df[self.target_column]


def create_product_features(
    product_df: pd.DataFrame,
    origin_date: pd.Timestamp | None = None,
    drop_na: bool = True,
) -> pd.DataFrame:
    """Create leakage-free calendar, cyclical, lag, and rolling features for one SKU.

    Args:
        product_df: Cleaned DataFrame for a single product containing 'date'
            and 'units_sold'.
        origin_date: Reference start date for the trend feature. Defaults to
            the earliest date in product_df.
        drop_na: If True, drops the initial 28 warm-up rows where lag/rolling
            features are undefined.

    Returns:
        DataFrame sorted by date containing original columns plus FEATURE_COLUMNS.
    """
    required = {"date", TARGET_COLUMN}
    missing = required - set(product_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s) for feature engineering: {sorted(missing)}")

    if "product_id" in product_df.columns and product_df["product_id"].nunique() > 1:
        raise ValueError(
            "create_product_features expects a single product_id. "
            "Use create_features_for_all_products for multi-SKU DataFrames."
        )

    ordered = product_df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)

    if len(ordered) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"At least {MIN_HISTORY_DAYS} daily records are required to compute "
            f"28-day rolling features, but got {len(ordered)}."
        )

    base_date = pd.Timestamp(origin_date) if origin_date is not None else ordered["date"].min()

    # 1. Trend feature (linear time index)
    ordered["days_since_start"] = (ordered["date"] - base_date).dt.days.astype(float)

    # 2. Calendar & cyclical day-of-week features (uses Pandas 3/4 safe day_of_week)
    dow = ordered["date"].dt.day_of_week
    ordered["day_of_week"] = dow.astype(float)
    ordered["is_weekend"] = (dow >= 5).astype(float)
    ordered["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    ordered["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # 3. Calendar & cyclical monthly seasonality features
    month = ordered["date"].dt.month
    ordered["month"] = month.astype(float)
    ordered["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    ordered["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)

    # 4. Strictly causal lag & rolling statistics (always shifted by >= 1 day)
    past_sales = ordered[TARGET_COLUMN].astype(float).shift(1)
    ordered["lag_1"] = past_sales
    ordered["lag_7"] = ordered[TARGET_COLUMN].astype(float).shift(7)
    ordered["lag_14"] = ordered[TARGET_COLUMN].astype(float).shift(14)
    ordered["rolling_mean_7"] = past_sales.rolling(window=7, min_periods=7).mean()
    ordered["rolling_std_7"] = past_sales.rolling(window=7, min_periods=7).std(ddof=0)
    ordered["rolling_mean_28"] = past_sales.rolling(window=28, min_periods=28).mean()

    if drop_na:
        ordered = ordered.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)

    return ordered


def create_features_for_all_products(df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free features independently per product_id."""
    if "product_id" not in df.columns:
        raise ValueError("Multi-product feature engineering requires a 'product_id' column.")

    frames = [
        create_product_features(group_df)
        for _, group_df in df.groupby("product_id", sort=True)
    ]
    return pd.concat(frames, ignore_index=True)


def build_single_step_features(
    history_sales: Sequence[float],
    target_date: pd.Timestamp | str,
    origin_date: pd.Timestamp | str,
) -> dict[str, float]:
    """Compute the exact 14-feature dict for one future date during recursive forecasting.

    Args:
        history_sales: Chronological sequence of past daily unit sales ending on
            (target_date - 1 day). Must contain at least 28 values.
        target_date: The future date being predicted.
        origin_date: Reference start date used during training.

    Returns:
        Dictionary mapping each column in FEATURE_COLUMNS to its float value.
    """
    if len(history_sales) < 28:
        raise ValueError(
            f"At least 28 days of prior sales history are required, got {len(history_sales)}."
        )

    ts = pd.Timestamp(target_date)
    base = pd.Timestamp(origin_date)

    dow = int(ts.day_of_week)
    month = int(ts.month)
    recent_7 = np.asarray(history_sales[-7:], dtype=float)
    recent_28 = np.asarray(history_sales[-28:], dtype=float)

    return {
        "days_since_start": float((ts - base).days),
        "day_of_week": float(dow),
        "is_weekend": float(1 if dow >= 5 else 0),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "month": float(month),
        "month_sin": float(np.sin(2.0 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * (month - 1) / 12.0)),
        "lag_1": float(history_sales[-1]),
        "lag_7": float(history_sales[-7]),
        "lag_14": float(history_sales[-14]),
        "rolling_mean_7": float(np.mean(recent_7)),
        "rolling_std_7": float(np.std(recent_7, ddof=0)),
        "rolling_mean_28": float(np.mean(recent_28)),
    }


def chronological_train_test_split(
    feature_df: pd.DataFrame,
    test_days: int = 60,
    min_train_rows: int = 30,
) -> ChronologicalSplit:
    """Split a single-SKU feature table strictly by time (no random shuffling).

    Args:
        feature_df: Feature DataFrame for a single product sorted by date.
        test_days: Number of most recent rows held out for evaluation.
        min_train_rows: Minimum rows required in the training set.

    Returns:
        ChronologicalSplit containing train_df and test_df.
    """
    ordered = feature_df.sort_values("date").reset_index(drop=True)
    n_rows = len(ordered)

    if test_days < 1:
        raise ValueError("test_days must be at least 1.")
    if n_rows < min_train_rows + 1:
        raise ValueError(
            f"Not enough rows ({n_rows}) for chronological split "
            f"(need at least {min_train_rows + 1})."
        )

    effective_test_days = min(test_days, n_rows - min_train_rows)
    split_idx = n_rows - effective_test_days

    train_df = ordered.iloc[:split_idx].reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].reset_index(drop=True)

    return ChronologicalSplit(train_df=train_df, test_df=test_df)


def main() -> None:
    """CLI entry point: load cleaned SQLite data and inspect engineered features."""
    from utils.database import load_sales_data

    sku_df = load_sales_data(product_id="SKU-102")
    if sku_df.empty:
        raise RuntimeError(
            "No records found in SQLite for SKU-102. Run 'python -m utils.database' first."
        )

    features_df = create_product_features(sku_df)
    split = chronological_train_test_split(features_df, test_days=60)

    print(f"Product              : SKU-102 ({sku_df['product_name'].iloc[-1]})")
    print(f"Raw clean rows       : {len(sku_df)}")
    print(f"Supervised rows      : {len(features_df)} (dropped 28 warm-up days)")
    print(f"Feature count        : {len(FEATURE_COLUMNS)}")
    print(
        f"Train window         : {split.train_df['date'].min().date()} to "
        f"{split.train_df['date'].max().date()} ({len(split.train_df)} rows)"
    )
    print(
        f"Test window          : {split.test_df['date'].min().date()} to "
        f"{split.test_df['date'].max().date()} ({len(split.test_df)} rows)"
    )
    print("\nSample engineered rows (last 5 days of test set):")
    preview_cols = [
        "date",
        "units_sold",
        "day_of_week",
        "lag_1",
        "lag_7",
        "rolling_mean_7",
        "rolling_mean_28",
    ]
    print(split.test_df[preview_cols].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
