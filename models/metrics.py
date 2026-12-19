"""Shared regression evaluation metrics for demand forecasting models.

Used identically by both Phase 3 (Scikit-learn baselines) and Phase 4 (PyTorch
neural network) so all model comparisons are strictly apples-to-apples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


@dataclass(frozen=True)
class ForecastMetrics:
    """Evaluation summary for one forecasting model on a chronological test set."""

    model_name: str
    mae: float
    rmse: float
    wape: float
    mape: float | None
    r2: float

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "mae": self.mae,
            "rmse": self.rmse,
            "wape_pct": self.wape,
            "mape_pct": self.mape,
            "r2": self.r2,
        }


def evaluate_predictions(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    model_name: str,
) -> ForecastMetrics:
    """Compute MAE, RMSE, WAPE, zero-safe MAPE, and R2 for demand forecasts.

    Args:
        y_true: Ground-truth daily unit sales on the held-out test window.
        y_pred: Predicted daily unit sales from the model.
        model_name: Human-readable identifier (e.g., 'Naive (Lag-7)', 'Ridge').

    Returns:
        ForecastMetrics rounded to readable precision.
    """
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(root_mean_squared_error(actual, predicted))

    total_actual = float(np.sum(np.abs(actual)))
    wape = (
        float(np.sum(np.abs(actual - predicted)) / total_actual * 100.0)
        if total_actual > 0.0
        else 0.0
    )

    non_zero_mask = actual > 0
    if np.any(non_zero_mask):
        mape: float | None = round(
            float(
                np.mean(
                    np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])
                )
                * 100.0
            ),
            2,
        )
    else:
        mape = None

    r2 = float(r2_score(actual, predicted)) if len(actual) >= 2 else 0.0

    return ForecastMetrics(
        model_name=model_name,
        mae=round(mae, 3),
        rmse=round(rmse, 3),
        wape=round(wape, 2),
        mape=mape,
        r2=round(r2, 4),
    )
