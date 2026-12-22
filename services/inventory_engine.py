"""Inventory risk assessment, MOQ/case-pack rounding, and supplier PO engine.

Combines historical demand volatility, winning ML/PyTorch demand forecasts,
current stock on hand, supplier lead times, and commercial purchasing rules:

- Safety Stock:   SS = ceil(z * daily_sales_std * sqrt(lead_time_days))
- Reorder Point:  ROP = ceil(lead_time_demand + SS)
- Base Reorder:   max(0, ceil(target_coverage_demand + SS) - current_stock)
- Final Order:    Rounded up to satisfy supplier MOQ and case_pack_size.

Every recommendation explicitly documents its underlying assumptions and
limitations so business owners and the Gemini assistant never treat
forecasts as guaranteed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

SERVICE_LEVEL_Z_SCORES: dict[float, float] = {
    0.90: 1.282,
    0.95: 1.645,
    0.99: 2.326,
}

DEFAULT_SERVICE_LEVEL = 0.95
DEFAULT_TARGET_COVERAGE_DAYS = 30
DEFAULT_OVERSTOCK_DAYS = 45.0


@dataclass(frozen=True)
class InventoryRecommendation:
    """Structured inventory risk assessment and reorder plan for one SKU."""

    product_id: str
    product_name: str
    category: str
    current_stock: int
    unit_price: float
    lead_time_days: int
    forecast_model_used: str
    model_mae: float
    forecast_7d_units: float
    forecast_30d_units: float
    avg_daily_forecast: float
    historical_daily_std: float
    lead_time_demand: float
    safety_stock: int
    reorder_point: int
    days_of_supply: float
    risk_level: str  # CRITICAL | HIGH | HEALTHY | OVERSTOCK
    suggested_reorder_qty: int
    service_level: float
    target_coverage_days: int
    recommendation_summary: str
    assumptions: tuple[str, ...]
    # v2 commercial purchasing fields (default-valued for backwards compatibility)
    unit_cost: float = 0.0
    supplier_name: str = "Default Supplier"
    moq: int = 1
    case_pack_size: int = 1
    cases_to_order: int = 0
    estimated_po_cost: float = 0.0
    gross_margin_pct: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Convert recommendation into a clean dictionary for tables or LLM context."""
        return {
            "product_id": self.product_id,
            "product_name": self.product_name,
            "category": self.category,
            "supplier_name": self.supplier_name,
            "current_stock": self.current_stock,
            "unit_price": self.unit_price,
            "unit_cost": self.unit_cost,
            "gross_margin_pct": self.gross_margin_pct,
            "lead_time_days": self.lead_time_days,
            "moq": self.moq,
            "case_pack_size": self.case_pack_size,
            "forecast_model_used": self.forecast_model_used,
            "model_mae": self.model_mae,
            "forecast_7d_units": self.forecast_7d_units,
            "forecast_30d_units": self.forecast_30d_units,
            "avg_daily_forecast": self.avg_daily_forecast,
            "historical_daily_std": self.historical_daily_std,
            "lead_time_demand": self.lead_time_demand,
            "safety_stock": self.safety_stock,
            "reorder_point": self.reorder_point,
            "days_of_supply": self.days_of_supply,
            "risk_level": self.risk_level,
            "suggested_reorder_qty": self.suggested_reorder_qty,
            "cases_to_order": self.cases_to_order,
            "estimated_po_cost": self.estimated_po_cost,
            "service_level": self.service_level,
            "target_coverage_days": self.target_coverage_days,
            "recommendation_summary": self.recommendation_summary,
            "assumptions": list(self.assumptions),
        }


def get_z_score(service_level: float) -> float:
    """Resolve a supported cycle service level to its standard normal z-score."""
    rounded = round(float(service_level), 2)
    if rounded not in SERVICE_LEVEL_Z_SCORES:
        supported = ", ".join(f"{lvl:.0%}" for lvl in SERVICE_LEVEL_Z_SCORES)
        raise ValueError(
            f"Unsupported service_level={service_level}. Supported values: {supported}."
        )
    return SERVICE_LEVEL_Z_SCORES[rounded]


def calculate_safety_stock(
    daily_demand_std: float,
    lead_time_days: int,
    service_level: float = DEFAULT_SERVICE_LEVEL,
) -> int:
    """Compute safety stock buffer: ceil(z * daily_demand_std * sqrt(lead_time_days))."""
    if daily_demand_std < 0:
        raise ValueError("daily_demand_std cannot be negative.")
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be at least 1.")

    z = get_z_score(service_level)
    return int(math.ceil(z * daily_demand_std * math.sqrt(lead_time_days)))


def assess_sku_inventory(
    product_id: str,
    product_name: str,
    category: str,
    current_stock: int,
    lead_time_days: int,
    unit_price: float,
    historical_daily_std: float,
    forecast_30d_df: pd.DataFrame,
    forecast_model_used: str = "Best ML Model",
    model_mae: float = 0.0,
    service_level: float = DEFAULT_SERVICE_LEVEL,
    target_coverage_days: int = DEFAULT_TARGET_COVERAGE_DAYS,
    overstock_days_threshold: float = DEFAULT_OVERSTOCK_DAYS,
    unit_cost: float = 0.0,
    supplier_name: str = "Default Supplier",
    moq: int = 1,
    case_pack_size: int = 1,
) -> InventoryRecommendation:
    """Evaluate stockout/overstock risk and MOQ/case-pack reorder quantity for one SKU."""
    if current_stock < 0:
        raise ValueError("current_stock cannot be negative.")
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be at least 1.")
    if target_coverage_days < 1:
        raise ValueError("target_coverage_days must be at least 1.")
    if unit_cost < 0:
        raise ValueError("unit_cost cannot be negative.")
    if moq < 1:
        raise ValueError("moq must be at least 1.")
    if case_pack_size < 1:
        raise ValueError("case_pack_size must be at least 1.")
    if "predicted_units" not in forecast_30d_df.columns or forecast_30d_df.empty:
        raise ValueError("forecast_30d_df must be a non-empty DataFrame with 'predicted_units'.")

    preds = forecast_30d_df["predicted_units"].astype(float).clip(lower=0.0).reset_index(drop=True)
    avg_daily_forecast = float(preds.mean())
    forecast_7d_units = float(preds.iloc[: min(7, len(preds))].sum())
    forecast_30d_units = float(preds.iloc[: min(30, len(preds))].sum())

    # Forecasted demand during supplier lead time
    if lead_time_days <= len(preds):
        lead_time_demand = float(preds.iloc[:lead_time_days].sum())
    else:
        lead_time_demand = avg_daily_forecast * lead_time_days

    # Target demand to cover after reordering
    if target_coverage_days <= len(preds):
        target_demand = float(preds.iloc[:target_coverage_days].sum())
    else:
        target_demand = avg_daily_forecast * target_coverage_days

    z_score = get_z_score(service_level)
    safety_stock = calculate_safety_stock(
        daily_demand_std=historical_daily_std,
        lead_time_days=lead_time_days,
        service_level=service_level,
    )
    reorder_point = int(math.ceil(lead_time_demand + safety_stock))

    if avg_daily_forecast > 0.0:
        days_of_supply = round(current_stock / avg_daily_forecast, 1)
    else:
        days_of_supply = 999.0

    # Risk classification and reorder quantity (applying MOQ and case-pack rounding)
    if current_stock <= lead_time_demand:
        risk_level = "CRITICAL"
    elif current_stock <= reorder_point:
        risk_level = "HIGH"
    elif days_of_supply > overstock_days_threshold:
        risk_level = "OVERSTOCK"
    else:
        risk_level = "HEALTHY"

    if risk_level in {"CRITICAL", "HIGH"}:
        target_stock_level = int(math.ceil(target_demand + safety_stock))
        raw_reorder_qty = max(0, target_stock_level - current_stock)
        if raw_reorder_qty > 0:
            adjusted = max(raw_reorder_qty, moq)
            suggested_reorder_qty = int(math.ceil(adjusted / case_pack_size) * case_pack_size)
            cases_to_order = suggested_reorder_qty // case_pack_size
        else:
            suggested_reorder_qty = 0
            cases_to_order = 0
    else:
        suggested_reorder_qty = 0
        cases_to_order = 0

    estimated_po_cost = round(suggested_reorder_qty * float(unit_cost), 2)
    gross_margin_pct: float | None = (
        round(((float(unit_price) - float(unit_cost)) / float(unit_price)) * 100.0, 1)
        if (unit_price > 0 and unit_cost > 0)
        else None
    )

    clean_supplier = str(supplier_name).strip() or "Default Supplier"

    if risk_level == "CRITICAL":
        summary = (
            f"URGENT STOCKOUT RISK: Current stock ({current_stock} units, ~{days_of_supply} days "
            f"of supply) is below forecasted {lead_time_days}-day lead-time demand "
            f"({lead_time_demand:.1f} units). Place an order for {suggested_reorder_qty} units immediately."
        )
    elif risk_level == "HIGH":
        summary = (
            f"REORDER NOW: Current stock ({current_stock} units, ~{days_of_supply} days of supply) "
            f"has dropped below the reorder point ({reorder_point} units, including {safety_stock} "
            f"safety stock). Suggested reorder: {suggested_reorder_qty} units."
        )
    elif risk_level == "OVERSTOCK":
        summary = (
            f"OVERSTOCK ALERT: Current stock ({current_stock} units) covers ~{days_of_supply} days "
            f"of forecasted demand (above the {overstock_days_threshold:.0f}-day threshold). "
            f"Pause reordering and consider promotional discounting to free working capital."
        )
    else:
        summary = (
            f"HEALTHY STOCK: Current stock ({current_stock} units, ~{days_of_supply} days of supply) "
            f"sits comfortably above the reorder point ({reorder_point} units). No reorder needed today."
        )

    assumptions_list = [
        f"Cycle service level set to {service_level:.0%} (z = {z_score:.3f}), assuming roughly normal lead-time demand variability.",
        f"Supplier lead time is assumed constant at {lead_time_days} day(s); unexpected supplier delays are not modeled.",
        f"Demand variability uses historical daily sales std ({historical_daily_std:.2f} units/day).",
        f"Demand forecasts come from {forecast_model_used} (holdout MAE = {model_mae:.2f} units/day) and exclude unmodeled promotions or sudden market shocks.",
        f"Reorder quantities aim to replenish up to {target_coverage_days} days of forecasted demand plus {safety_stock} units of safety stock.",
    ]
    if moq > 1 or case_pack_size > 1:
        assumptions_list.append(
            f"Order quantity is adjusted for supplier MOQ ({moq} units) and rounded up to full case packs ({case_pack_size} units/case)."
        )

    return InventoryRecommendation(
        product_id=product_id,
        product_name=product_name,
        category=category,
        current_stock=int(current_stock),
        unit_price=round(float(unit_price), 2),
        lead_time_days=int(lead_time_days),
        forecast_model_used=forecast_model_used,
        model_mae=round(float(model_mae), 3),
        forecast_7d_units=round(forecast_7d_units, 1),
        forecast_30d_units=round(forecast_30d_units, 1),
        avg_daily_forecast=round(avg_daily_forecast, 2),
        historical_daily_std=round(float(historical_daily_std), 2),
        lead_time_demand=round(lead_time_demand, 1),
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        days_of_supply=days_of_supply,
        risk_level=risk_level,
        suggested_reorder_qty=suggested_reorder_qty,
        service_level=service_level,
        target_coverage_days=target_coverage_days,
        recommendation_summary=summary,
        assumptions=tuple(assumptions_list),
        unit_cost=round(float(unit_cost), 2),
        supplier_name=clean_supplier,
        moq=int(moq),
        case_pack_size=int(case_pack_size),
        cases_to_order=cases_to_order,
        estimated_po_cost=estimated_po_cost,
        gross_margin_pct=gross_margin_pct,
    )


def build_inventory_report(
    sales_df: pd.DataFrame,
    forecast_results: dict[str, tuple[pd.DataFrame, str, float]],
    service_level: float = DEFAULT_SERVICE_LEVEL,
    target_coverage_days: int = DEFAULT_TARGET_COVERAGE_DAYS,
    overstock_days_threshold: float = DEFAULT_OVERSTOCK_DAYS,
) -> list[InventoryRecommendation]:
    """Generate inventory recommendations across all products in forecast_results.

    Args:
        sales_df: Cleaned multi-SKU historical sales DataFrame.
        forecast_results: Mapping of product_id -> (forecast_30d_df, model_name, model_mae).
    """
    ordered = sales_df.sort_values(["product_id", "date"])
    recommendations: list[InventoryRecommendation] = []

    for product_id, group_df in ordered.groupby("product_id", sort=True):
        pid = str(product_id)
        if pid not in forecast_results:
            continue

        forecast_30d_df, model_name, model_mae = forecast_results[pid]
        latest = group_df.iloc[-1]
        daily_std = float(group_df["units_sold"].std(ddof=1)) if len(group_df) > 1 else 0.0

        unit_cost = float(latest["unit_cost"]) if "unit_cost" in latest.index else 0.0
        supplier_name = (
            str(latest["supplier_name"]) if "supplier_name" in latest.index else "Default Supplier"
        )
        moq = max(1, int(latest["moq"])) if "moq" in latest.index else 1
        case_pack_size = (
            max(1, int(latest["case_pack_size"])) if "case_pack_size" in latest.index else 1
        )

        rec = assess_sku_inventory(
            product_id=pid,
            product_name=str(latest["product_name"]),
            category=str(latest["category"]),
            current_stock=int(latest["current_stock"]),
            lead_time_days=int(latest["lead_time_days"]),
            unit_price=float(latest["unit_price"]),
            historical_daily_std=daily_std,
            forecast_30d_df=forecast_30d_df,
            forecast_model_used=model_name,
            model_mae=model_mae,
            service_level=service_level,
            target_coverage_days=target_coverage_days,
            overstock_days_threshold=overstock_days_threshold,
            unit_cost=unit_cost,
            supplier_name=supplier_name,
            moq=moq,
            case_pack_size=case_pack_size,
        )
        recommendations.append(rec)

    risk_priority = {"CRITICAL": 0, "HIGH": 1, "OVERSTOCK": 2, "HEALTHY": 3}
    recommendations.sort(key=lambda r: (risk_priority.get(r.risk_level, 99), r.days_of_supply))
    return recommendations


def build_supplier_purchase_orders(
    recommendations: list[InventoryRecommendation],
) -> pd.DataFrame:
    """Build a supplier-grouped purchase order table for all SKUs needing reorder."""
    po_columns = [
        "supplier_name",
        "product_id",
        "product_name",
        "risk_level",
        "order_units",
        "case_pack_size",
        "cases_to_order",
        "moq",
        "unit_cost",
        "estimated_po_cost",
        "lead_time_days",
    ]
    rows = [
        {
            "supplier_name": r.supplier_name,
            "product_id": r.product_id,
            "product_name": r.product_name,
            "risk_level": r.risk_level,
            "order_units": r.suggested_reorder_qty,
            "case_pack_size": r.case_pack_size,
            "cases_to_order": r.cases_to_order,
            "moq": r.moq,
            # No cost price on file: leave the cost blank rather than print a $0 order.
            "unit_cost": r.unit_cost if (r.unit_cost or 0) > 0 else None,
            "estimated_po_cost": r.estimated_po_cost if (r.unit_cost or 0) > 0 else None,
            "lead_time_days": r.lead_time_days,
        }
        for r in recommendations
        if r.suggested_reorder_qty > 0
    ]

    if not rows:
        return pd.DataFrame(columns=po_columns)

    risk_rank = {"CRITICAL": 0, "HIGH": 1, "OVERSTOCK": 2, "HEALTHY": 3}
    po_df = pd.DataFrame(rows, columns=po_columns)
    po_df["_risk_rank"] = po_df["risk_level"].map(risk_rank).fillna(99)
    po_df = (
        po_df.sort_values(["supplier_name", "_risk_rank", "product_id"])
        .drop(columns=["_risk_rank"])
        .reset_index(drop=True)
    )
    return po_df


def main() -> None:
    """CLI entry point: run model comparison + inventory risk analysis across all SKUs."""
    from models.pytorch_forecaster import compare_all_models
    from utils.database import list_products, load_sales_data

    sales_df = load_sales_data()
    products = list_products()
    if sales_df.empty or not products:
        raise RuntimeError(
            "No sales data found in SQLite. Run 'python -m utils.database' first."
        )

    forecast_map: dict[str, tuple[pd.DataFrame, str, float]] = {}
    for prod in products:
        pid = prod["product_id"]
        sku_df = sales_df[sales_df["product_id"] == pid]
        comp = compare_all_models(sku_df, test_days=60, seed=42)
        forecast_map[pid] = (
            comp.winner_forecast_30d_df,
            comp.overall_winner,
            comp.winner_metrics.mae,
        )

    recs = build_inventory_report(sales_df, forecast_map)
    table = pd.DataFrame(
        [
            {
                "product_id": r.product_id,
                "product_name": r.product_name,
                "stock": r.current_stock,
                "lead_d": r.lead_time_days,
                "fcst_7d": r.forecast_7d_units,
                "fcst_30d": r.forecast_30d_units,
                "safety": r.safety_stock,
                "rop": r.reorder_point,
                "dos": r.days_of_supply,
                "risk": r.risk_level,
                "reorder_qty": r.suggested_reorder_qty,
            }
            for r in recs
        ]
    )

    print("=== Phase 5: Inventory Risk & Reorder Recommendations (95% Service Level) ===")
    print(table.to_string(index=False))
    print("\nTop Priority Action Summary:")
    for r in recs[:3]:
        print(f"  [{r.risk_level}] {r.product_id} ({r.product_name}): {r.recommendation_summary}")
    print("\nAssumptions documented for top SKU:")
    for assumption in recs[0].assumptions:
        print(f"  - {assumption}")


if __name__ == "__main__":
    main()
