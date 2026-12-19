"""PyTorch Multi-Layer Perceptron (MLP) demand forecaster and model comparison.

Implements a compact, regularized feedforward neural network in PyTorch to teach
core deep learning mechanics (layers, weights, biases, ReLU activation, Dropout,
MSE loss, backpropagation, AdamW optimization, and early stopping) and compares
it honestly against Phase 3 Scikit-learn baselines on the exact same 60-day
chronological holdout window.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.baseline_forecaster import (
    BaselineExperimentResult,
    forecast_future_days,
    train_and_evaluate_baselines,
)
from models.metrics import ForecastMetrics, evaluate_predictions
from utils.feature_engineering import (
    FEATURE_COLUMNS,
    chronological_train_test_split,
    create_product_features,
)


class DemandMLP(nn.Module):
    """Compact 3-layer feedforward neural network for tabular demand regression.

    Architecture:
        Input (14) -> Linear(32) -> ReLU -> Dropout(0.1)
                   -> Linear(16) -> ReLU
                   -> Linear(1)
    """

    def __init__(
        self,
        input_dim: int = len(FEATURE_COLUMNS),
        hidden_dim_1: int = 32,
        hidden_dim_2: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def count_parameters(self) -> int:
        """Return total number of trainable weights and biases."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)


class PyTorchForecaster:
    """Scikit-learn-style wrapper around DemandMLP + StandardScaler.

    StandardScaler is fitted strictly on training features so the neural network
    receives zero-mean, unit-variance inputs without test-set leakage.
    """

    def __init__(
        self,
        epochs: int = 250,
        batch_size: int = 64,
        lr: float = 0.01,
        weight_decay: float = 1e-2,
        patience: int = 25,
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.dropout = dropout
        self.seed = seed

        self.scaler = StandardScaler()
        self.model: DemandMLP | None = None
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.best_epoch: int = 0

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> PyTorchForecaster:
        """Train DemandMLP with chronological internal validation and early stopping."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_np = X_train[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_np = y_train.to_numpy(dtype=np.float32).reshape(-1, 1)

        # Hold out the final 15% of training rows chronologically for early stopping
        val_size = max(10, int(len(X_np) * 0.15))
        if len(X_np) <= val_size + 10:
            val_size = max(1, len(X_np) // 5)

        X_fit_raw, X_val_raw = X_np[:-val_size], X_np[-val_size:]
        y_fit_np, y_val_np = y_np[:-val_size], y_np[-val_size:]

        # Fit scaler strictly on training split (never on validation or test)
        X_fit_scaled = self.scaler.fit_transform(X_fit_raw).astype(np.float32)
        X_val_scaled = self.scaler.transform(X_val_raw).astype(np.float32)

        train_dataset = TensorDataset(
            torch.from_numpy(X_fit_scaled),
            torch.from_numpy(y_fit_np),
        )
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        X_val_tensor = torch.from_numpy(X_val_scaled)
        y_val_tensor = torch.from_numpy(y_val_np)

        self.model = DemandMLP(input_dim=X_np.shape[1], dropout=self.dropout)
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.train_losses = []
        self.val_losses = []
        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        epochs_without_improvement = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            batch_losses: list[float] = []

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                preds = self.model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            train_epoch_loss = float(np.mean(batch_losses))
            self.train_losses.append(train_epoch_loss)

            self.model.eval()
            with torch.no_grad():
                val_preds = self.model(X_val_tensor)
                val_loss = float(criterion(val_preds, y_val_tensor).item())
            self.val_losses.append(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict non-negative daily unit demand for feature DataFrame X."""
        if self.model is None:
            raise RuntimeError("PyTorchForecaster must be fitted before calling predict().")

        X_np = X[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        X_scaled = self.scaler.transform(X_np).astype(np.float32)

        self.model.eval()
        with torch.no_grad():
            preds = self.model(torch.from_numpy(X_scaled)).squeeze(-1).numpy()

        return np.clip(preds.astype(float), a_min=0.0, a_max=None)


@dataclass(frozen=True)
class PyTorchExperimentResult:
    """Evaluation metrics, training diagnostics, and future forecasts for DemandMLP."""

    product_id: str
    product_name: str
    metrics: ForecastMetrics
    parameter_count: int
    epochs_ran: int
    best_epoch: int
    train_losses: list[float]
    val_losses: list[float]
    test_predictions_df: pd.DataFrame
    forecast_7d_df: pd.DataFrame
    forecast_30d_df: pd.DataFrame


@dataclass(frozen=True)
class ModelComparisonResult:
    """Side-by-side evaluation comparing Scikit-learn baselines and PyTorch MLP."""

    product_id: str
    product_name: str
    baseline_result: BaselineExperimentResult
    pytorch_result: PyTorchExperimentResult
    metrics_table: pd.DataFrame
    overall_winner: str
    winner_metrics: ForecastMetrics
    winner_forecast_7d_df: pd.DataFrame
    winner_forecast_30d_df: pd.DataFrame


def train_and_evaluate_pytorch(
    product_df: pd.DataFrame,
    test_days: int = 60,
    epochs: int = 250,
    patience: int = 25,
    lr: float = 0.01,
    seed: int = 42,
) -> PyTorchExperimentResult:
    """Train DemandMLP on chronological split, evaluate on holdout, and forecast 7d/30d."""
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

    eval_forecaster = PyTorchForecaster(
        epochs=epochs,
        patience=patience,
        lr=lr,
        seed=seed,
    )
    eval_forecaster.fit(split.X_train, split.y_train)
    test_preds = eval_forecaster.predict(split.X_test)
    metrics = evaluate_predictions(split.y_test, test_preds, model_name="PyTorch MLP")

    # Refit on full historical feature set for future 7-day and 30-day forecasts
    final_forecaster = PyTorchForecaster(
        epochs=epochs,
        patience=patience,
        lr=lr,
        seed=seed,
    )
    final_forecaster.fit(feature_df[list(FEATURE_COLUMNS)], feature_df["units_sold"])

    forecast_30d_df = forecast_future_days(final_forecaster, ordered, horizon_days=30)
    forecast_7d_df = forecast_30d_df.iloc[:7].copy().reset_index(drop=True)

    test_predictions_df = pd.DataFrame(
        {
            "date": split.test_df["date"].values,
            "product_id": product_id,
            "actual_units": split.y_test.to_numpy(dtype=float),
            "pytorch_pred": np.round(test_preds, 2),
        }
    )

    assert eval_forecaster.model is not None
    return PyTorchExperimentResult(
        product_id=product_id,
        product_name=product_name,
        metrics=metrics,
        parameter_count=eval_forecaster.model.count_parameters(),
        epochs_ran=len(eval_forecaster.train_losses),
        best_epoch=eval_forecaster.best_epoch,
        train_losses=eval_forecaster.train_losses,
        val_losses=eval_forecaster.val_losses,
        test_predictions_df=test_predictions_df,
        forecast_7d_df=forecast_7d_df,
        forecast_30d_df=forecast_30d_df,
    )


def compare_all_models(
    product_df: pd.DataFrame,
    test_days: int = 60,
    seed: int = 42,
) -> ModelComparisonResult:
    """Run Naive, Ridge, Random Forest, and PyTorch MLP on the exact same split."""
    baseline = train_and_evaluate_baselines(
        product_df,
        test_days=test_days,
        random_state=seed,
    )
    pytorch = train_and_evaluate_pytorch(
        product_df,
        test_days=test_days,
        seed=seed,
    )

    all_metrics = [
        baseline.naive_metrics,
        baseline.ridge_metrics,
        baseline.rf_metrics,
        pytorch.metrics,
    ]
    metrics_table = pd.DataFrame([m.to_dict() for m in all_metrics])

    # Select overall winner among the trained ML models by lowest out-of-sample MAE
    if pytorch.metrics.mae < baseline.best_metrics.mae:
        overall_winner = "PyTorch MLP"
        winner_metrics = pytorch.metrics
        winner_7d = pytorch.forecast_7d_df
        winner_30d = pytorch.forecast_30d_df
    else:
        overall_winner = baseline.best_model_name
        winner_metrics = baseline.best_metrics
        winner_7d = baseline.forecast_7d_df
        winner_30d = baseline.forecast_30d_df

    return ModelComparisonResult(
        product_id=baseline.product_id,
        product_name=baseline.product_name,
        baseline_result=baseline,
        pytorch_result=pytorch,
        metrics_table=metrics_table,
        overall_winner=overall_winner,
        winner_metrics=winner_metrics,
        winner_forecast_7d_df=winner_7d,
        winner_forecast_30d_df=winner_30d,
    )


def main() -> None:
    """CLI entry point: compare Scikit-learn baselines vs PyTorch MLP across all SKUs."""
    from utils.database import list_products, load_sales_data

    products = list_products()
    if not products:
        raise RuntimeError(
            "No products found in SQLite. Run 'python -m utils.database' first."
        )

    rows: list[dict[str, object]] = []
    param_count = 0

    for prod in products:
        sku_df = load_sales_data(product_id=prod["product_id"])
        comp = compare_all_models(sku_df, test_days=60, seed=42)
        param_count = comp.pytorch_result.parameter_count
        rows.append(
            {
                "product_id": comp.product_id,
                "naive_mae": comp.baseline_result.naive_metrics.mae,
                "ridge_mae": comp.baseline_result.ridge_metrics.mae,
                "rf_mae": comp.baseline_result.rf_metrics.mae,
                "pytorch_mae": comp.pytorch_result.metrics.mae,
                "pytorch_rmse": comp.pytorch_result.metrics.rmse,
                "best_epoch": comp.pytorch_result.best_epoch,
                "winner": comp.overall_winner,
            }
        )

    summary_df = pd.DataFrame(rows)
    print(f"=== Phase 4: Scikit-learn vs PyTorch MLP Comparison (DemandMLP params: {param_count}) ===")
    print(summary_df.to_string(index=False))
    print("\nAverage MAE across all 6 SKUs (60-day chronological holdout):")
    print(f"  - Naive (Lag-7)   : {summary_df['naive_mae'].mean():.3f} units/day")
    print(f"  - Ridge Regression: {summary_df['ridge_mae'].mean():.3f} units/day")
    print(f"  - Random Forest   : {summary_df['rf_mae'].mean():.3f} units/day")
    print(f"  - PyTorch MLP     : {summary_df['pytorch_mae'].mean():.3f} units/day")


if __name__ == "__main__":
    main()
