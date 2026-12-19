"""Scikit-learn baseline demand forecasting models for StockWise AI.

Compares three models per product on a strict chronological holdout window:
1. Naive Seasonal Baseline (Lag-7: predicts today = same weekday last week)
2. Ridge Regression (Linear L2-regularized model inside a StandardScaler Pipeline)
3. Random Forest Regressor (Non-linear tree ensemble)

Then refits the best Scikit-learn model (lowest test MAE) on all historical data
to produce recursive 7-day and 30-day future demand forecasts clearly tagged
with record_type='forecast'.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models.metrics import ForecastMetrics, evaluate_predictions
from utils.feature_engineering import (
    FEATURE_COLUMNS,
    build_single_step_features,
    chronological_train_test_split,
    create_product_features,
)


@dataclass(frozen=True)
class BaselineExperimentResult:
    """Complete backtest comparison and future forecasts for one SKU."""

    product_id: str
    product_name: str
    naive_metrics: ForecastMetrics
    ridge_metrics: ForecastMetrics
    rf_metrics: ForecastMetrics
    best_model_name: str
    best_metrics: ForecastMetrics
    test_predictions_df: pd.DataFrame
    forecast_7d_df: pd.DataFrame
    forecast_30d_df: pd.DataFrame


def build_ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Build a leakage-safe StandardScaler + Ridge Regression pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_random_forest(random_state: int = 42) -> RandomForestRegressor:
    """Build a regularized Random Forest regressor suitable for small daily series."""
    return RandomForestRegressor(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=4,
        random_state=random_state,
    )


def forecast_future_days(
    fitted_model: Pipeline | RandomForestRegressor,
    product_df: pd.DataFrame,
    horizon_days: int = 30,
) -> pd.DataFrame:
    """Generate recursive multi-step daily demand forecasts for future dates.

    Each predicted day is appended to the rolling sales history before computing
    the next day's lag and rolling features using build_single_step_features.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")

    ordered = product_df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)

    if len(ordered) < 28:
        raise ValueError("At least 28 historical days are required for recursive forecasting.")

    product_id = str(ordered["product_id"].iloc[-1]) if "product_id" in ordered.columns else "SKU"
    origin_date = ordered["date"].min()
    last_date = ordered["date"].max()
    history_sales = ordered["units_sold"].astype(float).tolist()

    forecast_rows: list[dict[str, object]] = []
    feature_cols = list(FEATURE_COLUMNS)

    for step in range(1, horizon_days + 1):
        target_date = last_date + pd.Timedelta(days=step)
        step_features = build_single_step_features(
            history_sales=history_sales,
            target_date=target_date,
            origin_date=origin_date,
        )
        X_step = pd.DataFrame([step_features], columns=feature_cols)
        pred_units = max(0.0, float(fitted_model.predict(X_step)[0]))

        history_sales.append(pred_units)
        forecast_rows.append(
            {
                "date": target_date,
                "product_id": product_id,
                "predicted_units": round(pred_units, 2),
                "record_type": "forecast",
            }
        )

    return pd.DataFrame(forecast_rows)


def train_and_evaluate_baselines(
    product_df: pd.DataFrame,
    test_days: int = 60,
    random_state: int = 42,
) -> BaselineExperimentResult:
    """Train, chronologically evaluate, and forecast with Scikit-learn baselines."""
    ordered = product_df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)

    product_id = str(ordered["product_id"].iloc[-1])
    product_name = (
        str(ordered["product_name"].iloc[-1])
        if "product_name" in ordered.columns
        else product_id
    )

    feature_df = create_product_features(ordered)
    split = chronological_train_test_split(feature_df, test_days=test_days)

    # 1. Naive seasonal benchmark: predict today = sales from 7 days ago (lag_7)
    naive_preds = np.clip(split.X_test["lag_7"].to_numpy(dtype=float), a_min=0.0, a_max=None)
    naive_metrics = evaluate_predictions(split.y_test, naive_preds, model_name="Naive (Lag-7)")

    # 2. Ridge Regression baseline (with StandardScaler fitted strictly on X_train)
    ridge_model = build_ridge_pipeline(alpha=1.0)
    ridge_model.fit(split.X_train, split.y_train)
    ridge_preds = np.clip(ridge_model.predict(split.X_test), a_min=0.0, a_max=None)
    ridge_metrics = evaluate_predictions(split.y_test, ridge_preds, model_name="Ridge Regression")

    # 3. Random Forest Regressor baseline
    rf_model = build_random_forest(random_state=random_state)
    rf_model.fit(split.X_train, split.y_train)
    rf_preds = np.clip(rf_model.predict(split.X_test), a_min=0.0, a_max=None)
    rf_metrics = evaluate_predictions(split.y_test, rf_preds, model_name="Random Forest")

    # Select best ML baseline by lowest out-of-sample MAE
    if ridge_metrics.mae <= rf_metrics.mae:
        best_model_name = "Ridge Regression"
        best_metrics = ridge_metrics
        final_model = build_ridge_pipeline(alpha=1.0)
    else:
        best_model_name = "Random Forest"
        best_metrics = rf_metrics
        final_model = build_random_forest(random_state=random_state)

    # Refit winning baseline on full historical feature set for future forecasting
    X_full = feature_df[list(FEATURE_COLUMNS)]
    y_full = feature_df["units_sold"]
    final_model.fit(X_full, y_full)

    forecast_30d_df = forecast_future_days(final_model, ordered, horizon_days=30)
    forecast_7d_df = forecast_30d_df.iloc[:7].copy().reset_index(drop=True)

    test_predictions_df = pd.DataFrame(
        {
            "date": split.test_df["date"].values,
            "product_id": product_id,
            "actual_units": split.y_test.to_numpy(dtype=float),
            "naive_pred": np.round(naive_preds, 2),
            "ridge_pred": np.round(ridge_preds, 2),
            "rf_pred": np.round(rf_preds, 2),
        }
    )

    return BaselineExperimentResult(
        product_id=product_id,
        product_name=product_name,
        naive_metrics=naive_metrics,
        ridge_metrics=ridge_metrics,
        rf_metrics=rf_metrics,
        best_model_name=best_model_name,
        best_metrics=best_metrics,
        test_predictions_df=test_predictions_df,
        forecast_7d_df=forecast_7d_df,
        forecast_30d_df=forecast_30d_df,
    )


def main() -> None:
    """CLI entry point: evaluate Scikit-learn baselines across all SKUs in SQLite."""
    from utils.database import list_products, load_sales_data

    products = list_products()
    if not products:
        raise RuntimeError(
            "No products found in SQLite. Run 'python -m utils.database' first."
        )

    rows: list[dict[str, object]] = []
    for prod in products:
        sku_df = load_sales_data(product_id=prod["product_id"])
        result = train_and_evaluate_baselines(sku_df, test_days=60)
        rows.append(
            {
                "product_id": result.product_id,
                "naive_mae": result.naive_metrics.mae,
                "ridge_mae": result.ridge_metrics.mae,
                "rf_mae": result.rf_metrics.mae,
                "best_ml": result.best_model_name,
                "best_rmse": result.best_metrics.rmse,
                "best_wape%": result.best_metrics.wape,
                "fcst_7d": round(float(result.forecast_7d_df["predicted_units"].sum()), 1),
                "fcst_30d": round(float(result.forecast_30d_df["predicted_units"].sum()), 1),
            }
        )

    summary_df = pd.DataFrame(rows)
    print("=== Phase 3: Scikit-learn Baseline Evaluation (60-Day Chronological Holdout) ===")
    print(summary_df.to_string(index=False))
    print("\nAverage MAE across all 6 SKUs:")
    print(f"  - Naive (Lag-7)   : {summary_df['naive_mae'].mean():.3f} units/day")
    print(f"  - Ridge Regression: {summary_df['ridge_mae'].mean():.3f} units/day")
    print(f"  - Random Forest   : {summary_df['rf_mae'].mean():.3f} units/day")


if __name__ == "__main__":
    main()
