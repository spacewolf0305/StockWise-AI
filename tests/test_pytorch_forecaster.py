"""Unit tests for the PyTorch DemandMLP forecaster and multi-model comparison."""

import numpy as np
import pandas as pd
import torch

from models.pytorch_forecaster import (
    DemandMLP,
    PyTorchForecaster,
    compare_all_models,
    train_and_evaluate_pytorch,
)
from utils.feature_engineering import FEATURE_COLUMNS, create_product_features


def _make_structured_sku_df(n_days: int = 240, seed: int = 42) -> pd.DataFrame:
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
            "product_id": "SKU-PT",
            "product_name": "PyTorch Test SKU",
            "category": "Beverages",
            "units_sold": units,
            "unit_price": 6.00,
            "current_stock": 60,
            "lead_time_days": 5,
        }
    )


def test_demand_mlp_architecture_and_output_shape() -> None:
    """DemandMLP has expected parameter count (1025) and outputs (batch, 1)."""
    model = DemandMLP(input_dim=len(FEATURE_COLUMNS), hidden_dim_1=32, hidden_dim_2=16)
    # (14*32 + 32) + (32*16 + 16) + (16*1 + 1) = 480 + 528 + 17 = 1025
    assert model.count_parameters() == 1025

    sample_batch = torch.randn(8, len(FEATURE_COLUMNS))
    output = model(sample_batch)
    assert output.shape == (8, 1)


def test_pytorch_forecaster_reduces_loss_and_is_reproducible() -> None:
    """Training lowers MSE loss and fixed seeds yield identical predictions."""
    sku_df = _make_structured_sku_df(n_days=180)
    feat_df = create_product_features(sku_df)
    X = feat_df[list(FEATURE_COLUMNS)]
    y = feat_df["units_sold"]

    model_a = PyTorchForecaster(epochs=80, patience=20, seed=42).fit(X, y)
    model_b = PyTorchForecaster(epochs=80, patience=20, seed=42).fit(X, y)

    assert model_a.train_losses[-1] < model_a.train_losses[0]
    preds_a = model_a.predict(X.tail(10))
    preds_b = model_b.predict(X.tail(10))
    np.testing.assert_allclose(preds_a, preds_b, rtol=0.0, atol=1e-6)
    assert (preds_a >= 0).all()


def test_train_and_evaluate_pytorch_outputs_valid_forecasts() -> None:
    """PyTorch experiment produces valid holdout metrics and 7d/30d forecasts."""
    sku_df = _make_structured_sku_df(n_days=220)
    result = train_and_evaluate_pytorch(sku_df, test_days=30, epochs=100, patience=15, seed=42)

    assert result.metrics.model_name == "PyTorch MLP"
    assert result.metrics.mae >= 0.0
    assert result.parameter_count == 1025
    assert len(result.test_predictions_df) == 30
    assert len(result.forecast_7d_df) == 7
    assert len(result.forecast_30d_df) == 30
    assert (result.forecast_30d_df["predicted_units"] >= 0).all()
    assert (result.forecast_30d_df["record_type"] == "forecast").all()


def test_compare_all_models_evaluates_four_models_and_selects_winner() -> None:
    """compare_all_models benchmarks Naive, Ridge, RF, and PyTorch on the same split."""
    sku_df = _make_structured_sku_df(n_days=220)
    comp = compare_all_models(sku_df, test_days=30, seed=42)

    assert list(comp.metrics_table["model"]) == [
        "Naive (Lag-7)",
        "Ridge Regression",
        "Random Forest",
        "PyTorch MLP",
    ]
    assert comp.overall_winner in {"Ridge Regression", "Random Forest", "PyTorch MLP"}
    assert len(comp.winner_forecast_7d_df) == 7
    assert len(comp.winner_forecast_30d_df) == 30
