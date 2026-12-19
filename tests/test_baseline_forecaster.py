"""Unit tests for regression metrics and Scikit-learn baseline forecasting."""

import numpy as np
import pandas as pd
import pytest

from models.baseline_forecaster import (
    build_ridge_pipeline,
    forecast_future_days,
    train_and_evaluate_baselines,
)
from models.metrics import evaluate_predictions


def _make_structured_sku_df(n_days: int = 240, seed: int = 42) -> pd.DataFrame:
    """Create a realistic single-SKU time series with trend, seasonality, and weekday lift."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    idx = np.arange(n_days, dtype=float)
    dow = dates.day_of_week.to_numpy()

    trend = 1.0 + 0.15 * (idx / 365.0)
    seasonal = 1.0 + 0.25 * np.cos(2.0 * np.pi * (dates.month.to_numpy() - 7) / 12.0)
    weekend = np.where(dow >= 4, 1.30, 1.0)
    expected = 25.0 * trend * seasonal * weekend
    units = rng.poisson(lam=expected).astype(int)

    return pd.DataFrame(
        {
            "date": dates,
            "product_id": "SKU-TEST",
            "product_name": "Test Cold Brew",
            "category": "Beverages",
            "units_sold": units,
            "unit_price": 5.50,
            "current_stock": 80,
            "lead_time_days": 5,
        }
    )


def test_evaluate_predictions_accuracy_and_zero_safe_mape() -> None:
    """Metrics match exact formulas and handle zero actual values safely."""
    y_true = [10.0, 20.0, 0.0, 30.0]
    y_pred = [12.0, 18.0, 2.0, 28.0]

    metrics = evaluate_predictions(y_true, y_pred, model_name="TestModel")

    # Errors are [2, 2, 2, 2] -> MAE = 2.0, RMSE = 2.0, WAPE = 8/60 * 100 = 13.33%
    assert metrics.mae == pytest.approx(2.0)
    assert metrics.rmse == pytest.approx(2.0)
    assert metrics.wape == pytest.approx(13.33, abs=0.01)
    assert metrics.mape is not None
    assert metrics.model_name == "TestModel"


def test_evaluate_predictions_all_zeros_sets_mape_none() -> None:
    """When all actual sales are zero, MAPE returns None rather than raising ZeroDivisionError."""
    metrics = evaluate_predictions([0.0, 0.0], [1.0, 1.0], model_name="ZeroTest")
    assert metrics.mape is None
    assert metrics.wape == 0.0


def test_baseline_models_beat_naive_and_return_clean_forecasts() -> None:
    """Scikit-learn baselines outperform naive lag-7 and produce valid 7d/30d forecasts."""
    sku_df = _make_structured_sku_df(n_days=240)
    result = train_and_evaluate_baselines(sku_df, test_days=40, random_state=42)

    assert result.best_model_name in {"Ridge Regression", "Random Forest"}
    assert result.best_metrics.mae < result.naive_metrics.mae
    assert len(result.test_predictions_df) == 40
    assert (result.test_predictions_df["ridge_pred"] >= 0).all()
    assert (result.test_predictions_df["rf_pred"] >= 0).all()

    # Check 7-day and 30-day future forecast continuity and labels
    assert len(result.forecast_7d_df) == 7
    assert len(result.forecast_30d_df) == 30
    assert (result.forecast_30d_df["predicted_units"] >= 0).all()
    assert (result.forecast_30d_df["record_type"] == "forecast").all()

    last_hist_date = sku_df["date"].max()
    assert result.forecast_7d_df["date"].iloc[0] == last_hist_date + pd.Timedelta(days=1)
    assert result.forecast_30d_df["date"].iloc[-1] == last_hist_date + pd.Timedelta(days=30)
    pd.testing.assert_frame_equal(
        result.forecast_7d_df,
        result.forecast_30d_df.iloc[:7].reset_index(drop=True),
    )


def test_invalid_forecast_horizon_raises_value_error() -> None:
    """Non-positive forecast horizon raises a clear ValueError."""
    sku_df = _make_structured_sku_df(n_days=60)
    model = build_ridge_pipeline()
    with pytest.raises(ValueError, match="horizon_days must be at least 1"):
        forecast_future_days(model, sku_df, horizon_days=0)
