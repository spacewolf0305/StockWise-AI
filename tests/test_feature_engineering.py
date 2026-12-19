"""Unit tests for leakage-free time-series feature engineering."""

import numpy as np
import pandas as pd
import pytest

from utils.feature_engineering import (
    FEATURE_COLUMNS,
    build_single_step_features,
    chronological_train_test_split,
    create_features_for_all_products,
    create_product_features,
)


def _make_sku_df(
    product_id: str = "SKU-1",
    n_days: int = 90,
    start_val: int = 10,
) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    units = [start_val + (i % 7) + (i // 10) for i in range(n_days)]
    return pd.DataFrame(
        {
            "date": dates,
            "product_id": product_id,
            "product_name": f"Product {product_id}",
            "category": "Test",
            "units_sold": units,
            "unit_price": 10.0,
            "current_stock": 100,
            "lead_time_days": 5,
        }
    )


def test_create_product_features_shape_and_no_nans() -> None:
    """Feature table drops 28 warm-up rows and has zero NaNs in all 14 features."""
    df = _make_sku_df(n_days=90)
    feat_df = create_product_features(df)

    assert len(feat_df) == 90 - 28
    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns
    assert feat_df[list(FEATURE_COLUMNS)].isna().sum().sum() == 0


def test_no_future_data_leakage_in_features() -> None:
    """Mutating day t and all future days must NOT change any feature on day t."""
    original = _make_sku_df(n_days=70)
    mutated = original.copy()
    check_day_idx = 45
    mutated.loc[check_day_idx:, "units_sold"] = 99999

    feat_original = create_product_features(original, drop_na=False)
    feat_mutated = create_product_features(mutated, drop_na=False)

    row_orig = feat_original.loc[check_day_idx, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    row_mut = feat_mutated.loc[check_day_idx, list(FEATURE_COLUMNS)].to_numpy(dtype=float)

    np.testing.assert_allclose(row_orig, row_mut, rtol=0.0, atol=1e-12)


def test_single_step_matches_batch_features_exactly() -> None:
    """Single-step recursive features match batch features with zero skew."""
    df = _make_sku_df(n_days=60)
    batch_df = create_product_features(df, drop_na=False)

    target_idx = 40
    history_sales = df.loc[: target_idx - 1, "units_sold"].tolist()
    target_date = df.loc[target_idx, "date"]
    origin_date = df["date"].min()

    single = build_single_step_features(
        history_sales=history_sales,
        target_date=target_date,
        origin_date=origin_date,
    )

    for col in FEATURE_COLUMNS:
        assert single[col] == pytest.approx(float(batch_df.loc[target_idx, col]), abs=1e-9)


def test_multi_product_features_do_not_bleed_across_skus() -> None:
    """Lag features are computed strictly within each product_id group."""
    sku1 = _make_sku_df("SKU-1", n_days=40, start_val=100)
    sku2 = _make_sku_df("SKU-2", n_days=40, start_val=5)
    combined = pd.concat([sku1, sku2], ignore_index=True)

    feat_all = create_features_for_all_products(combined)
    sku2_first_row = feat_all[feat_all["product_id"] == "SKU-2"].iloc[0]

    # SKU-2 sales stay around 5-15; if SKU-1 bled over, lag_1/rolling_mean_28 would jump > 50
    assert sku2_first_row["lag_1"] < 20
    assert sku2_first_row["rolling_mean_28"] < 20


def test_chronological_split_preserves_strict_time_order() -> None:
    """Train dates strictly precede test dates with no shuffling."""
    feat_df = create_product_features(_make_sku_df(n_days=120))
    split = chronological_train_test_split(feat_df, test_days=20)

    assert len(split.test_df) == 20
    assert len(split.train_df) == len(feat_df) - 20
    assert split.train_df["date"].max() < split.test_df["date"].min()
    assert list(split.X_train.columns) == list(FEATURE_COLUMNS)
    assert len(split.y_test) == 20


def test_insufficient_history_raises_value_error() -> None:
    """Fewer than 29 daily rows raises a clear ValueError."""
    short_df = _make_sku_df(n_days=20)
    with pytest.raises(ValueError, match="At least 29 daily records"):
        create_product_features(short_df)
