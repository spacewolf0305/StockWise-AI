"""Unit tests for the StockWise AI inventory risk and reorder engine."""

import math

import pandas as pd
import pytest

from services.inventory_engine import (
    assess_sku_inventory,
    build_inventory_report,
    calculate_safety_stock,
)


def _make_flat_forecast(daily_units: float, days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "product_id": "SKU-TEST",
            "predicted_units": [daily_units] * days,
            "record_type": "forecast",
        }
    )


def test_safety_stock_formula_exact() -> None:
    """Safety stock matches ceil(z * std * sqrt(lead_time_days))."""
    # z=1.645, std=10.0, lead_time=4 -> 1.645 * 10 * 2 = 32.9 -> ceil = 33
    assert calculate_safety_stock(10.0, lead_time_days=4, service_level=0.95) == 33
    assert calculate_safety_stock(0.0, lead_time_days=5, service_level=0.95) == 0


def test_critical_stockout_risk_and_reorder_quantity() -> None:
    """Stock below lead-time demand triggers CRITICAL risk and full target replenishment."""
    fcst = _make_flat_forecast(daily_units=20.0, days=30)
    # Lead time 5 days -> lead_time_demand = 100.0
    # Safety stock: ceil(1.645 * 5.0 * sqrt(5)) = ceil(18.39) = 19
    # ROP = 119; Target 30d + SS = 600 + 19 = 619; current_stock = 40 -> reorder = 579
    rec = assess_sku_inventory(
        product_id="SKU-CRIT",
        product_name="Cold Brew",
        category="Beverages",
        current_stock=40,
        lead_time_days=5,
        unit_price=5.50,
        historical_daily_std=5.0,
        forecast_30d_df=fcst,
    )

    assert rec.risk_level == "CRITICAL"
    assert rec.lead_time_demand == pytest.approx(100.0)
    assert rec.safety_stock == math.ceil(1.645 * 5.0 * math.sqrt(5))
    assert rec.reorder_point == 100 + rec.safety_stock
    assert rec.suggested_reorder_qty == (600 + rec.safety_stock) - 40
    assert rec.days_of_supply == pytest.approx(2.0)
    assert len(rec.assumptions) >= 4


def test_high_risk_between_lead_time_and_reorder_point() -> None:
    """Stock above lead-time demand but at/below ROP triggers HIGH risk."""
    fcst = _make_flat_forecast(daily_units=10.0, days=30)
    # lead_time_demand = 40, safety_stock = ceil(1.645 * 4 * 2) = 14, ROP = 54
    rec = assess_sku_inventory(
        product_id="SKU-HIGH",
        product_name="Green Tea",
        category="Beverages",
        current_stock=50,
        lead_time_days=4,
        unit_price=8.99,
        historical_daily_std=4.0,
        forecast_30d_df=fcst,
    )

    assert rec.risk_level == "HIGH"
    assert rec.suggested_reorder_qty > 0


def test_healthy_stock_needs_zero_reorder() -> None:
    """Stock above ROP and below overstock threshold classifies as HEALTHY with 0 reorder."""
    fcst = _make_flat_forecast(daily_units=10.0, days=30)
    rec = assess_sku_inventory(
        product_id="SKU-OK",
        product_name="Candle",
        category="Home",
        current_stock=150,  # 15 days of supply, well above ROP (~54) and < 45 days
        lead_time_days=4,
        unit_price=16.0,
        historical_daily_std=4.0,
        forecast_30d_df=fcst,
    )

    assert rec.risk_level == "HEALTHY"
    assert rec.suggested_reorder_qty == 0


def test_overstock_detection_and_zero_reorder() -> None:
    """Stock exceeding overstock_days_threshold flags OVERSTOCK with 0 reorder."""
    fcst = _make_flat_forecast(daily_units=5.0, days=30)
    rec = assess_sku_inventory(
        product_id="SKU-OVER",
        product_name="Water Bottle",
        category="Home",
        current_stock=300,  # 60 days of supply > 45
        lead_time_days=10,
        unit_price=24.99,
        historical_daily_std=2.0,
        forecast_30d_df=fcst,
    )

    assert rec.risk_level == "OVERSTOCK"
    assert rec.suggested_reorder_qty == 0
    assert rec.days_of_supply == pytest.approx(60.0)


def test_invalid_service_level_and_build_report_sorting() -> None:
    """Unsupported service levels raise ValueError, and report sorts CRITICAL first."""
    fcst = _make_flat_forecast(daily_units=10.0, days=30)
    with pytest.raises(ValueError, match="Unsupported service_level"):
        calculate_safety_stock(5.0, lead_time_days=3, service_level=0.77)

    sales_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-12-30", "2025-12-31", "2025-12-30", "2025-12-31"]),
            "product_id": ["SKU-SAFE", "SKU-SAFE", "SKU-URGENT", "SKU-URGENT"],
            "product_name": ["Safe Item", "Safe Item", "Urgent Item", "Urgent Item"],
            "category": ["General"] * 4,
            "units_sold": [10, 12, 10, 12],
            "unit_price": [10.0] * 4,
            "current_stock": [200, 180, 20, 10],
            "lead_time_days": [5, 5, 5, 5],
        }
    )
    forecast_map = {
        "SKU-SAFE": (fcst, "Ridge Regression", 2.1),
        "SKU-URGENT": (fcst, "Ridge Regression", 2.1),
    }

    recs = build_inventory_report(sales_df, forecast_map)
    assert recs[0].product_id == "SKU-URGENT"
    assert recs[0].risk_level == "CRITICAL"
    assert recs[1].product_id == "SKU-SAFE"
    assert recs[1].risk_level == "HEALTHY"
