"""StockWise AI — Interactive Retail Inventory & Demand Intelligence Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.baseline_forecaster import train_and_evaluate_baselines
from models.pytorch_forecaster import compare_all_models
from services.genai_assistant import (
    AssistantResponse,
    StockWiseAssistant,
    build_inventory_context_payload,
)
from services.inventory_engine import (
    InventoryRecommendation,
    build_inventory_report,
    build_supplier_purchase_orders,
)
from utils.data_loader import (
    ALL_CANONICAL_COLUMNS,
    REQUIRED_COLUMNS,
    DataValidationError,
    apply_column_mapping,
    clean_sales_data,
    compute_product_summary,
    compute_sales_summary,
    load_and_clean_sales_csv,
    load_tabular_file,
    suggest_column_mapping,
)
from utils.database import DEFAULT_DB_PATH, load_sales_data, save_sales_data
from utils.shopify_merger import build_demo_shopify_exports, merge_shopify_exports

SAMPLE_CSV_PATH = Path("data/sample_sales.csv")

RISK_COLORS: dict[str, str] = {
    "CRITICAL": "#DC2626",
    "HIGH": "#EA580C",
    "OVERSTOCK": "#7C3AED",
    "HEALTHY": "#16A34A",
}

RISK_BADGES: dict[str, str] = {
    "CRITICAL": "🔴 CRITICAL",
    "HIGH": "🟠 HIGH",
    "OVERSTOCK": "🟣 OVERSTOCK",
    "HEALTHY": "🟢 HEALTHY",
}


def ensure_database_seeded() -> pd.DataFrame:
    """Load cleaned sales from SQLite, seeding from data/sample_sales.csv if empty."""
    df = load_sales_data(db_path=DEFAULT_DB_PATH)
    if df.empty and SAMPLE_CSV_PATH.exists():
        cleaned_df, _ = load_and_clean_sales_csv(SAMPLE_CSV_PATH)
        save_sales_data(cleaned_df, db_path=DEFAULT_DB_PATH, replace_existing=True)
        df = load_sales_data(db_path=DEFAULT_DB_PATH)
    return df


@st.cache_data(show_spinner=False)
def run_forecasting_suite(
    sales_df: pd.DataFrame,
    include_pytorch: bool = True,
    test_days: int = 60,
) -> dict[str, dict[str, Any]]:
    """Train and evaluate forecasting models per SKU, cached across UI reruns."""
    results: dict[str, dict[str, Any]] = {}

    for product_id, group_df in sales_df.groupby("product_id", sort=True):
        pid = str(product_id)
        ordered = group_df.sort_values("date").reset_index(drop=True)
        if len(ordered) < 60:
            # Skip SKUs without enough history for 28-day warm-up + train/test split
            continue

        effective_test = min(test_days, max(7, len(ordered) // 5))

        if include_pytorch:
            comp = compare_all_models(ordered, test_days=effective_test, seed=42)
            merged_test = comp.baseline_result.test_predictions_df.merge(
                comp.pytorch_result.test_predictions_df[["date", "pytorch_pred"]],
                on="date",
                how="left",
            )
            results[pid] = {
                "product_name": comp.product_name,
                "metrics_table": comp.metrics_table,
                "overall_winner": comp.overall_winner,
                "winner_mae": comp.winner_metrics.mae,
                "winner_rmse": comp.winner_metrics.rmse,
                "winner_wape": comp.winner_metrics.wape,
                "test_predictions_df": merged_test,
                "forecast_7d_df": comp.winner_forecast_7d_df,
                "forecast_30d_df": comp.winner_forecast_30d_df,
                "pytorch_train_losses": comp.pytorch_result.train_losses,
                "pytorch_val_losses": comp.pytorch_result.val_losses,
                "pytorch_best_epoch": comp.pytorch_result.best_epoch,
                "pytorch_params": comp.pytorch_result.parameter_count,
            }
        else:
            base = train_and_evaluate_baselines(ordered, test_days=effective_test, random_state=42)
            metrics_table = pd.DataFrame(
                [
                    base.naive_metrics.to_dict(),
                    base.ridge_metrics.to_dict(),
                    base.rf_metrics.to_dict(),
                ]
            )
            results[pid] = {
                "product_name": base.product_name,
                "metrics_table": metrics_table,
                "overall_winner": base.best_model_name,
                "winner_mae": base.best_metrics.mae,
                "winner_rmse": base.best_metrics.rmse,
                "winner_wape": base.best_metrics.wape,
                "test_predictions_df": base.test_predictions_df,
                "forecast_7d_df": base.forecast_7d_df,
                "forecast_30d_df": base.forecast_30d_df,
                "pytorch_train_losses": [],
                "pytorch_val_losses": [],
                "pytorch_best_epoch": 0,
                "pytorch_params": 0,
            }

    return results


def build_stock_vs_rop_chart(recs: list[InventoryRecommendation]) -> go.Figure:
    """Grouped bar chart comparing Current Stock against Reorder Point (ROP)."""
    labels = [f"{r.product_id}<br>{r.product_name[:18]}" for r in recs]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current Stock",
            x=labels,
            y=[r.current_stock for r in recs],
            marker_color="#2563EB",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Reorder Point (ROP)",
            x=labels,
            y=[r.reorder_point for r in recs],
            marker_color="#F59E0B",
        )
    )
    fig.update_layout(
        title="Current Stock vs. Reorder Point (ROP)",
        barmode="group",
        xaxis_title="Product",
        yaxis_title="Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=380,
    )
    return fig


def build_demand_forecast_bar_chart(recs: list[InventoryRecommendation]) -> go.Figure:
    """Bar chart of 30-day forecasted unit demand colored by inventory risk tier."""
    labels = [f"{r.product_id}<br>{r.product_name[:18]}" for r in recs]
    colors = [RISK_COLORS.get(r.risk_level, "#64748B") for r in recs]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=[r.forecast_30d_units for r in recs],
                marker_color=colors,
                text=[f"{r.risk_level}<br>{r.forecast_30d_units:.0f}" for r in recs],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="30-Day Forecasted Demand by SKU (Colored by Risk Tier)",
        xaxis_title="Product",
        yaxis_title="Predicted Units (Next 30 Days)",
        margin=dict(l=20, r=20, t=60, b=20),
        height=380,
    )
    return fig


def build_sku_history_and_forecast_chart(
    sku_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    product_name: str,
    model_name: str,
    history_window: int | None = 90,
) -> go.Figure:
    """Plot historical actual daily sales (solid) vs. future forecast (dashed)."""
    ordered = sku_df.sort_values("date")
    if history_window is not None:
        ordered = ordered.tail(history_window)

    last_hist_date = ordered["date"].max()
    last_hist_val = float(ordered["units_sold"].iloc[-1])

    # Connect forecast visually from the final actual point while keeping labels distinct
    fcst_dates = [last_hist_date] + forecast_df["date"].tolist()
    fcst_vals = [last_hist_val] + forecast_df["predicted_units"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ordered["date"],
            y=ordered["units_sold"],
            mode="lines+markers",
            name="Historical Actual Sales",
            line=dict(color="#2563EB", width=2.2),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fcst_dates,
            y=fcst_vals,
            mode="lines+markers",
            name=f"Predicted Demand ({model_name})",
            line=dict(color="#EA580C", width=2.5, dash="dash"),
            marker=dict(size=5),
        )
    )

    divider_x = pd.Timestamp(last_hist_date).isoformat()
    fig.add_shape(
        type="line",
        x0=divider_x,
        x1=divider_x,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#64748B", width=1.5, dash="dot"),
    )
    fig.add_annotation(
        x=divider_x,
        y=1.02,
        yref="paper",
        text="Forecast Start",
        showarrow=False,
        font=dict(size=11, color="#64748B"),
    )

    fig.update_layout(
        title=f"{product_name} — Historical Actuals vs. Predicted Demand",
        xaxis_title="Date",
        yaxis_title="Daily Units",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
        height=420,
    )
    return fig


def build_backtest_chart(
    test_preds_df: pd.DataFrame,
    product_name: str,
    include_pytorch: bool,
) -> go.Figure:
    """Compare actual sales vs. model predictions on the held-out chronological test window."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_preds_df["date"],
            y=test_preds_df["actual_units"],
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color="#0F172A", width=2.2),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_preds_df["date"],
            y=test_preds_df["ridge_pred"],
            mode="lines",
            name="Ridge Regression",
            line=dict(color="#2563EB", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_preds_df["date"],
            y=test_preds_df["rf_pred"],
            mode="lines",
            name="Random Forest",
            line=dict(color="#16A34A", width=2, dash="dash"),
        )
    )
    if include_pytorch and "pytorch_pred" in test_preds_df.columns:
        fig.add_trace(
            go.Scatter(
                x=test_preds_df["date"],
                y=test_preds_df["pytorch_pred"],
                mode="lines",
                name="PyTorch MLP",
                line=dict(color="#DC2626", width=2),
            )
        )

    fig.update_layout(
        title=f"{product_name} — Holdout Backtest (Actual vs. Model Predictions)",
        xaxis_title="Holdout Test Date",
        yaxis_title="Daily Units",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
    )
    return fig


def build_pytorch_loss_chart(
    train_losses: list[float],
    val_losses: list[float],
    best_epoch: int,
    product_name: str,
) -> go.Figure:
    """Plot PyTorch DemandMLP training vs. validation MSE loss curves."""
    epochs = list(range(1, len(train_losses) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_losses,
            mode="lines",
            name="Training MSE Loss",
            line=dict(color="#2563EB", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_losses,
            mode="lines",
            name="Validation MSE Loss",
            line=dict(color="#EA580C", width=2),
        )
    )
    if best_epoch > 0:
        fig.add_shape(
            type="line",
            x0=best_epoch,
            x1=best_epoch,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#16A34A", width=1.5, dash="dot"),
        )
        fig.add_annotation(
            x=best_epoch,
            y=1.02,
            yref="paper",
            text=f"Best Epoch ({best_epoch})",
            showarrow=False,
            font=dict(size=11, color="#16A34A"),
        )

    fig.update_layout(
        title=f"{product_name} — PyTorch MLP Learning Curve (Early Stopping)",
        xaxis_title="Epoch",
        yaxis_title="MSE Loss",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
        height=340,
    )
    return fig


def build_store_mae_chart(
    all_results: dict[str, dict[str, Any]],
) -> go.Figure:
    """Bar chart of average holdout MAE across all evaluated SKUs per model."""
    frames = [res["metrics_table"][["model", "mae"]] for res in all_results.values()]
    combined = pd.concat(frames, ignore_index=True)
    avg_mae = combined.groupby("model", as_index=False)["mae"].mean().sort_values("mae")

    fig = go.Figure(
        data=[
            go.Bar(
                x=avg_mae["model"],
                y=avg_mae["mae"].round(3),
                marker_color="#2563EB",
                text=[f"{v:.3f}" for v in avg_mae["mae"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Store-Wide Average Holdout MAE (Lower Is Better)",
        xaxis_title="Model",
        yaxis_title="Average MAE (Units / Day)",
        margin=dict(l=20, r=20, t=60, b=20),
        height=340,
    )
    return fig


def render_assistant_response(response: AssistantResponse) -> None:
    """Display a structured Gemini/fallback AssistantResponse cleanly."""
    st.markdown(f"#### {response.headline}")
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Key Findings**")
        for item in response.key_findings:
            st.markdown(f"- {item}")
    with col_right:
        st.markdown("**Recommended Actions**")
        for item in response.recommended_actions:
            st.markdown(f"- {item}")

    with st.expander("Assumptions & Limitations", expanded=True):
        for caveat in response.risks_and_limitations:
            st.markdown(f"- {caveat}")
        if response.status_note:
            st.caption(response.status_note)


def build_sample_template_csv() -> bytes:
    """Return a clean downloadable CSV template demonstrating v2 purchasing columns."""
    template_df = pd.DataFrame(
        [
            {
                "date": "2025-12-30",
                "product_id": "SKU-101",
                "product_name": "Organic Green Tea (50g)",
                "category": "Beverages",
                "units_sold": 18,
                "unit_price": 8.99,
                "unit_cost": 4.25,
                "current_stock": 145,
                "lead_time_days": 5,
                "supplier_name": "FreshLeaf Distributors",
                "moq": 24,
                "case_pack_size": 12,
            },
            {
                "date": "2025-12-31",
                "product_id": "SKU-101",
                "product_name": "Organic Green Tea (50g)",
                "category": "Beverages",
                "units_sold": 21,
                "unit_price": 8.99,
                "unit_cost": 4.25,
                "current_stock": 124,
                "lead_time_days": 5,
                "supplier_name": "FreshLeaf Distributors",
                "moq": 24,
                "case_pack_size": 12,
            },
        ]
    )
    return template_df.to_csv(index=False).encode("utf-8")


def main() -> None:
    """Main Streamlit dashboard application entry point."""
    st.set_page_config(
        page_title="StockWise AI — Inventory & Demand Intelligence",
        page_icon="📦",
        layout="wide",
    )

    st.title("📦 StockWise AI")
    st.caption(
        "AI-Powered Retail Inventory & Demand Intelligence Platform — "
        "Scikit-learn Baselines, PyTorch Neural Network, Supply Chain Reorder Math & Grounded Gemini Explanations"
    )

    # --- Sidebar: Data Ingestion & Policy Controls ---
    with st.sidebar:
        st.header("1. Sales Data")
        upload_mode = st.radio(
            "Upload Mode",
            options=["Single CSV / Excel", "Shopify Dual Export (Orders + Products)"],
            index=0,
        )

        if upload_mode == "Single CSV / Excel":
            uploaded_file = st.file_uploader(
                "Upload CSV or Excel (.xlsx) sales export",
                type=["csv", "xlsx"],
                help=(
                    "Accepts Shopify, Excel, or custom exports! Required: date, product_id, "
                    "units_sold, current_stock. Optional: product_name, category, unit_price, "
                    "unit_cost, lead_time_days, supplier_name, moq, case_pack_size."
                ),
            )

            st.caption(
                "🔒 **Private session:** Uploaded files stay in your browser session only — "
                "never saved to a shared database or visible to other visitors."
            )

            if uploaded_file is not None:
                file_signature = f"{uploaded_file.name}:{uploaded_file.size}"
                if st.session_state.get("last_uploaded_sig") != file_signature:
                    try:
                        raw_df = load_tabular_file(uploaded_file, filename=uploaded_file.name)
                        normalized_cols = {str(c).strip().lower() for c in raw_df.columns}
                        if all(req in normalized_cols for req in REQUIRED_COLUMNS):
                            cleaned_df, report = clean_sales_data(raw_df)
                            st.session_state["session_sales_df"] = cleaned_df
                            st.session_state["last_uploaded_sig"] = file_signature
                            st.session_state["last_cleaning_report"] = report
                            st.session_state.pop("last_shopify_merge_report", None)
                            st.session_state.pop("pending_mapping_df", None)
                            st.session_state.pop("pending_mapping_sig", None)
                            st.success(f"Loaded {report.final_rows} clean rows privately in your session.")
                        else:
                            st.session_state["pending_mapping_df"] = raw_df
                            st.session_state["pending_mapping_sig"] = file_signature
                            st.session_state["pending_mapping_name"] = uploaded_file.name
                            st.info("Custom columns detected — map them in the panel on the right.")
                    except DataValidationError as exc:
                        st.error(f"Upload Validation Error: {exc}")

            st.download_button(
                label="⬇️ Download Sample CSV Template",
                data=build_sample_template_csv(),
                file_name="stockwise_template.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.caption(
                "Merge your **Shopify Orders CSV** (`Created at`, `Lineitem sku`, `Lineitem quantity`) "
                "with your **Shopify Products CSV** (modern `URL handle`/`SKU`/`Inventory quantity` or classic `Variant SKU`)."
            )
            orders_upload = st.file_uploader(
                "1) Shopify Orders CSV / XLSX",
                type=["csv", "xlsx"],
                key="shopify_orders_uploader",
            )
            products_upload = st.file_uploader(
                "2) Shopify Products CSV / XLSX",
                type=["csv", "xlsx"],
                key="shopify_products_uploader",
            )
            sh_c1, sh_c2 = st.columns(2)
            sh_lead = sh_c1.number_input("Lead Time (d)", min_value=1, max_value=90, value=7)
            sh_moq = sh_c2.number_input("Default MOQ", min_value=1, max_value=10000, value=1)
            sh_case = st.number_input("Default Case Pack", min_value=1, max_value=1000, value=1)
            sh_excl_cancel = st.checkbox("Exclude cancelled orders", value=True)
            st.caption("🔒 **Private session:** Both files are merged strictly in memory for your tab only.")

            if st.button("🔗 Merge Shopify Exports", type="primary", width="stretch"):
                if orders_upload is None or products_upload is None:
                    st.warning("Please upload both an Orders file and a Products file.")
                else:
                    try:
                        merged_df, clean_rep, merge_rep = merge_shopify_exports(
                            orders_upload,
                            products_upload,
                            orders_filename=orders_upload.name,
                            products_filename=products_upload.name,
                            exclude_cancelled=sh_excl_cancel,
                            default_lead_time_days=int(sh_lead),
                            default_moq=int(sh_moq),
                            default_case_pack_size=int(sh_case),
                        )
                        st.session_state["session_sales_df"] = merged_df
                        st.session_state["last_cleaning_report"] = clean_rep
                        st.session_state["last_shopify_merge_report"] = merge_rep
                        st.session_state.pop("pending_mapping_df", None)
                        st.session_state.pop("pending_mapping_sig", None)
                        st.rerun()
                    except DataValidationError as exc:
                        st.error(f"Shopify Merge Error: {exc}")

            if st.button("🧪 Try Built-in Shopify Demo Pair", width="stretch"):
                demo_orders, demo_products = build_demo_shopify_exports(days=120, seed=42)
                merged_df, clean_rep, merge_rep = merge_shopify_exports(
                    BytesIO(demo_orders),
                    BytesIO(demo_products),
                    orders_filename="demo_orders.csv",
                    products_filename="demo_products.csv",
                    exclude_cancelled=sh_excl_cancel,
                    default_lead_time_days=int(sh_lead),
                    default_moq=int(sh_moq),
                    default_case_pack_size=int(sh_case),
                )
                st.session_state["session_sales_df"] = merged_df
                st.session_state["last_cleaning_report"] = clean_rep
                st.session_state["last_shopify_merge_report"] = merge_rep
                st.session_state.pop("pending_mapping_df", None)
                st.session_state.pop("pending_mapping_sig", None)
                st.rerun()

        if st.button("Reset to Sample Dataset", width="stretch"):
            for key in (
                "session_sales_df",
                "last_uploaded_sig",
                "last_cleaning_report",
                "last_shopify_merge_report",
                "pending_mapping_df",
                "pending_mapping_sig",
            ):
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        st.header("2. Inventory Policy")
        service_level_label = st.selectbox(
            "Target Service Level",
            options=["90% (z=1.28)", "95% (z=1.65)", "99% (z=2.33)"],
            index=1,
        )
        service_level_map = {
            "90% (z=1.28)": 0.90,
            "95% (z=1.65)": 0.95,
            "99% (z=2.33)": 0.99,
        }
        service_level = service_level_map[service_level_label]

        target_coverage_days = st.slider(
            "Target Reorder Coverage (Days)",
            min_value=14,
            max_value=60,
            value=30,
            step=1,
        )
        overstock_days = float(
            st.slider(
                "Overstock Threshold (Days of Supply)",
                min_value=30,
                max_value=90,
                value=45,
                step=5,
            )
        )

        st.divider()
        st.header("3. Forecasting Engine")
        include_pytorch = st.checkbox(
            "Include PyTorch MLP comparison",
            value=False,
            help=(
                "Fast mode (~2s) compares Naive, Ridge & Random Forest. "
                "Toggle on to benchmark PyTorch DemandMLP (~30s)."
            ),
        )
        if not include_pytorch:
            st.caption("⚡ Fast mode active (Naive, Ridge & Random Forest).")

        assistant = StockWiseAssistant()
        st.divider()
        st.header("4. Gemini AI Status")
        if assistant.is_configured:
            st.success(f"Connected ({assistant.model_name})")
        else:
            st.info(
                "Running in **Offline Mode**: AI explanations are generated from rule-based "
                "templates grounded in your forecast table. (Self-hosting? Set `GEMINI_API_KEY` "
                "to switch on live Gemini explanations.)"
            )

    # --- Interactive Column Mapper for Custom Shopify / Excel Exports ---
    if "pending_mapping_df" in st.session_state:
        pending_df = st.session_state["pending_mapping_df"]
        pending_name = st.session_state.get("pending_mapping_name", "uploaded file")
        with st.expander(f"🧭 Map Columns for '{pending_name}' (Shopify / Excel Ready)", expanded=True):
            st.caption(
                "We auto-matched likely column names below. Confirm the 4 required fields "
                "(date, product_id, units_sold, current_stock) and any optional purchasing fields."
            )
            source_cols = [str(c) for c in pending_df.columns]
            suggested = suggest_column_mapping(source_cols)
            none_label = "— Not mapped —"
            options = [none_label] + source_cols
            user_mapping: dict[str, str | None] = {}

            map_cols = st.columns(3)
            for idx, canonical in enumerate(ALL_CANONICAL_COLUMNS):
                is_req = canonical in REQUIRED_COLUMNS
                label = f"{canonical} *" if is_req else canonical
                default_src = suggested.get(canonical)
                default_idx = options.index(default_src) if default_src in options else 0
                choice = map_cols[idx % 3].selectbox(
                    label,
                    options=options,
                    index=default_idx,
                    key=f"mapper_{canonical}_{st.session_state.get('pending_mapping_sig')}",
                )
                user_mapping[canonical] = None if choice == none_label else choice

            aggregate_orders = st.checkbox(
                "Aggregate multiple order rows per day (enable for Shopify Orders exports)",
                value=False,
            )

            btn_col1, btn_col2 = st.columns([1, 4])
            if btn_col1.button("Validate & Load Data", type="primary"):
                missing_req = [r for r in REQUIRED_COLUMNS if user_mapping.get(r) is None]
                if missing_req:
                    st.error(f"Please map required field(s): {', '.join(missing_req)}")
                else:
                    try:
                        mapped_df = apply_column_mapping(pending_df, user_mapping)
                        cleaned_df, report = clean_sales_data(
                            mapped_df,
                            aggregate_order_rows=aggregate_orders,
                        )
                        st.session_state["session_sales_df"] = cleaned_df
                        st.session_state["last_uploaded_sig"] = st.session_state.get("pending_mapping_sig")
                        st.session_state["last_cleaning_report"] = report
                        st.session_state.pop("pending_mapping_df", None)
                        st.session_state.pop("pending_mapping_sig", None)
                        st.rerun()
                    except DataValidationError as exc:
                        st.error(f"Validation Error: {exc}")
            if btn_col2.button("Cancel Upload"):
                st.session_state.pop("pending_mapping_df", None)
                st.session_state.pop("pending_mapping_sig", None)
                st.rerun()

    # --- Load Private Session Upload or Default Public Sample Dataset ---
    if "session_sales_df" in st.session_state:
        sales_df = st.session_state["session_sales_df"]
    else:
        sales_df = ensure_database_seeded()
    if sales_df.empty:
        st.warning(
            "No sales data found. Upload a valid CSV in the sidebar or run `python -m utils.data_generator`."
        )
        st.stop()

    sales_summary = compute_sales_summary(sales_df)
    product_summary_df = compute_product_summary(sales_df)

    # --- Train / Evaluate Models (Cached) ---
    with st.spinner("Running chronological model evaluation and demand forecasts..."):
        model_results = run_forecasting_suite(
            sales_df,
            include_pytorch=include_pytorch,
            test_days=60,
        )

    if not model_results:
        st.error(
            "None of the uploaded SKUs have at least 60 daily records required for chronological forecasting."
        )
        st.stop()

    forecast_map = {
        pid: (res["forecast_30d_df"], res["overall_winner"], res["winner_mae"])
        for pid, res in model_results.items()
    }
    recommendations = build_inventory_report(
        sales_df,
        forecast_map,
        service_level=service_level,
        target_coverage_days=target_coverage_days,
        overstock_days_threshold=overstock_days,
    )
    recs_by_id = {r.product_id: r for r in recommendations}

    # --- Top KPI Strip ---
    urgent_count = sum(1 for r in recommendations if r.risk_level in {"CRITICAL", "HIGH"})
    overstock_count = sum(1 for r in recommendations if r.risk_level == "OVERSTOCK")
    total_reorder_units = sum(r.suggested_reorder_qty for r in recommendations)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Tracked Products",
        f"{len(recommendations)} SKUs",
        f"{sales_summary['date_start']} → {sales_summary['date_end']}",
    )
    kpi2.metric(
        "Urgent Reorder Alerts",
        f"{urgent_count} SKUs",
        "CRITICAL / HIGH risk",
        delta_color="inverse" if urgent_count > 0 else "normal",
    )
    kpi3.metric(
        "Overstocked SKUs",
        f"{overstock_count} SKUs",
        f"> {overstock_days:.0f} days supply",
    )
    kpi4.metric(
        "Total Suggested Reorder",
        f"{total_reorder_units:,} units",
        f"{service_level:.0%} service level",
    )

    if "last_shopify_merge_report" in st.session_state:
        mrep = st.session_state["last_shopify_merge_report"]
        with st.expander("🔗 Shopify Merge Audit Report", expanded=True):
            st.write(
                f"Products rows read: **{mrep.products_rows_read}** | "
                f"Tracked SKUs: **{mrep.tracked_skus_found}** | "
                f"Untracked/digital skipped: **{mrep.untracked_skus_skipped}** | "
                f"Order rows read: **{mrep.order_rows_read}** | "
                f"Cancelled excluded: **{mrep.cancelled_rows_excluded}** | "
                f"Matched SKUs: **{mrep.matched_skus}** | "
                f"Daily rows built: **{mrep.final_daily_rows}** "
                f"(`{mrep.date_start}` → `{mrep.date_end}`)"
            )
            if getattr(mrep, "order_level_fields_filled", 0):
                st.caption(
                    f"Extra items in multi-item orders given their order's date: "
                    f"**{mrep.order_level_fields_filled}**"
                )
            if getattr(mrep, "order_lines_sku_normalized", 0):
                st.caption(
                    f"Order lines matched after fixing SKU case/spaces: "
                    f"**{mrep.order_lines_sku_normalized}**"
                )
            if getattr(mrep, "skus_missing_cost", ()):
                st.warning(
                    "No cost price in Shopify for: "
                    + ", ".join(mrep.skus_missing_cost[:10])
                    + ". Their purchase-order cost is left blank; add 'Cost per item' in Shopify."
                )
            if mrep.unmatched_order_skus:
                sample_unmatched = ", ".join(mrep.unmatched_order_skus[:10])
                st.caption(
                    f"Order SKUs skipped (not tracked in Products CSV): `{sample_unmatched}`"
                )

    if "last_cleaning_report" in st.session_state:
        rep = st.session_state["last_cleaning_report"]
        with st.expander("Last CSV Cleaning Audit Report", expanded=False):
            st.write(
                f"Initial rows: **{rep.initial_rows}** → Clean rows: **{rep.final_rows}** | "
                f"Duplicates removed: **{rep.duplicates_removed}** | "
                f"Whitespace fixed: **{rep.whitespace_fixed}** | "
                f"Missing sales imputed: **{rep.missing_sales_imputed}** | "
                f"Negative sales repaired: **{rep.negative_sales_repaired}** | "
                f"Invalid dates dropped: **{rep.invalid_dates_dropped}**"
            )

    # --- Main 4-Tab Interface ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Inventory Overview",
            "📈 Product Forecast (7d / 30d)",
            "🧪 Model Evaluation (ML vs. PyTorch)",
            "🤖 AI Inventory Advisor",
        ]
    )

    # ==================== TAB 1: OVERVIEW ====================
    with tab1:
        st.subheader("Prioritized Reorder & Inventory Risk Plan")
        action_df = pd.DataFrame(
            [
                {
                    "Risk": RISK_BADGES.get(r.risk_level, r.risk_level),
                    "SKU": r.product_id,
                    "Product": r.product_name,
                    "Supplier": r.supplier_name,
                    "Current Stock": r.current_stock,
                    "Days of Supply": r.days_of_supply,
                    "Lead Time (d)": r.lead_time_days,
                    "7d Forecast": r.forecast_7d_units,
                    "30d Forecast": r.forecast_30d_units,
                    "Safety Stock": r.safety_stock,
                    "Reorder Point": r.reorder_point,
                    "MOQ": r.moq,
                    "Case Pack": r.case_pack_size,
                    "Suggested Reorder": r.suggested_reorder_qty,
                    "Cases": r.cases_to_order,
                    "Est. PO Cost": r.estimated_po_cost,
                    "Winning Model": r.forecast_model_used,
                    "Holdout MAE": r.model_mae,
                }
                for r in recommendations
            ]
        )
        st.dataframe(action_df, width="stretch", hide_index=True)

        dl_col1, dl_col2 = st.columns([1, 1])
        export_df = pd.DataFrame([r.to_dict() for r in recommendations]).drop(columns=["assumptions"])
        dl_col1.download_button(
            label="⬇️ Download Full Reorder Plan (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="stockwise_reorder_plan.csv",
            mime="text/csv",
            width="content",
        )

        po_df = build_supplier_purchase_orders(recommendations)
        if not po_df.empty:
            dl_col2.download_button(
                label="⬇️ Download Supplier Purchase Orders (CSV)",
                data=po_df.to_csv(index=False).encode("utf-8"),
                file_name="stockwise_supplier_purchase_orders.csv",
                mime="text/csv",
                width="content",
            )
            with st.expander(f"Supplier Purchase Orders ({len(po_df)} line item(s))", expanded=False):
                st.dataframe(po_df, width="stretch", hide_index=True)

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(build_stock_vs_rop_chart(recommendations), width="stretch")
        with chart_col2:
            st.plotly_chart(build_demand_forecast_bar_chart(recommendations), width="stretch")

        with st.expander("Historical Sales Statistics by Product", expanded=False):
            st.dataframe(product_summary_df, width="stretch", hide_index=True)

    # ==================== TAB 2: PRODUCT DEEP-DIVE ====================
    with tab2:
        sku_options = [f"{r.product_id} — {r.product_name}" for r in recommendations]
        selected_label = st.selectbox("Select a Product to Inspect", options=sku_options)
        selected_pid = selected_label.split(" — ")[0]

        rec = recs_by_id[selected_pid]
        res = model_results[selected_pid]
        sku_df = sales_df[sales_df["product_id"] == selected_pid]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Risk Tier", RISK_BADGES.get(rec.risk_level, rec.risk_level))
        c2.metric("Current Stock", f"{rec.current_stock} units", f"~{rec.days_of_supply}d supply")
        c3.metric("7-Day Forecast", f"{rec.forecast_7d_units:.1f} units")
        c4.metric("30-Day Forecast", f"{rec.forecast_30d_units:.1f} units", f"MAE {rec.model_mae}")
        c5.metric(
            "Suggested Reorder",
            f"{rec.suggested_reorder_qty} units",
            f"ROP {rec.reorder_point} | SS {rec.safety_stock}",
        )

        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            horizon_choice = st.radio(
                "Forecast Horizon",
                options=["Next 7 Days", "Next 30 Days"],
                index=1,
                horizontal=True,
            )
        with ctrl2:
            history_choice = st.radio(
                "Historical Context Window",
                options=["Last 90 Days", "Full History"],
                index=0,
                horizontal=True,
            )

        active_forecast_df = (
            res["forecast_7d_df"] if horizon_choice == "Next 7 Days" else res["forecast_30d_df"]
        )
        history_window = 90 if history_choice == "Last 90 Days" else None

        st.plotly_chart(
            build_sku_history_and_forecast_chart(
                sku_df=sku_df,
                forecast_df=active_forecast_df,
                product_name=rec.product_name,
                model_name=rec.forecast_model_used,
                history_window=history_window,
            ),
            width="stretch",
        )

        st.info(rec.recommendation_summary)

        with st.expander("Assumptions & Limitations Behind This Recommendation", expanded=False):
            for assumption in rec.assumptions:
                st.markdown(f"- {assumption}")

        if st.button(f"✨ Explain {rec.product_id} with StockWise AI", width="content"):
            with st.spinner("Generating grounded explanation..."):
                sku_explanation = assistant.explain_sku_recommendation(
                    rec,
                    sales_summary=sales_summary,
                )
            st.session_state[f"sku_explanation_{selected_pid}"] = sku_explanation

        cached_expl = st.session_state.get(f"sku_explanation_{selected_pid}")
        if cached_expl is not None:
            st.divider()
            render_assistant_response(cached_expl)

    # ==================== TAB 3: MODEL EVALUATION ====================
    with tab3:
        st.subheader("Honest Chronological Holdout Evaluation (Last 60 Days)")
        st.caption(
            "All models are trained strictly on past dates and evaluated on the exact same held-out future window "
            "with zero data leakage. StockWise AI selects the lowest-MAE model per SKU rather than blindly forcing deep learning."
        )

        eval_options = [f"{pid} — {res['product_name']}" for pid, res in model_results.items()]
        eval_label = st.selectbox("Select SKU for Backtest Diagnostics", options=eval_options)
        eval_pid = eval_label.split(" — ")[0]
        eval_res = model_results[eval_pid]

        m_col, chart_col = st.columns([1.1, 1.4])
        with m_col:
            st.markdown(f"**Holdout Metrics — {eval_pid} ({eval_res['product_name']})**")
            st.dataframe(eval_res["metrics_table"], width="stretch", hide_index=True)
            st.success(
                f"Selected Winner: **{eval_res['overall_winner']}** "
                f"(Holdout MAE: `{eval_res['winner_mae']}` units/day, WAPE: `{eval_res['winner_wape']}%`)"
            )
            if include_pytorch and eval_res["pytorch_params"] > 0:
                st.caption(
                    f"PyTorch DemandMLP: `{eval_res['pytorch_params']:,}` trainable parameters | "
                    f"Early stopping best epoch: `{eval_res['pytorch_best_epoch']}`"
                )
        with chart_col:
            st.plotly_chart(build_store_mae_chart(model_results), width="stretch")

        st.plotly_chart(
            build_backtest_chart(
                eval_res["test_predictions_df"],
                product_name=eval_res["product_name"],
                include_pytorch=include_pytorch,
            ),
            width="stretch",
        )

        if include_pytorch and eval_res["pytorch_train_losses"]:
            st.plotly_chart(
                build_pytorch_loss_chart(
                    train_losses=eval_res["pytorch_train_losses"],
                    val_losses=eval_res["pytorch_val_losses"],
                    best_epoch=eval_res["pytorch_best_epoch"],
                    product_name=eval_res["product_name"],
                ),
                width="stretch",
            )

    # ==================== TAB 4: AI ADVISOR ====================
    with tab4:
        st.subheader("Ask StockWise AI About Your Inventory")
        st.caption(
            "Every response is strictly grounded in your verified SQLite sales summary, winning ML forecasts, "
            "and supply-chain reorder calculations—never invented numbers."
        )

        quick_questions = [
            "Which products need immediate reordering right now and why?",
            "Where is excess stock tying up my inventory and what should I do?",
            "Summarize my 30-day demand outlook and biggest forecast limitations.",
        ]
        q_cols = st.columns(len(quick_questions))
        for idx, q_text in enumerate(quick_questions):
            if q_cols[idx].button(q_text, key=f"quick_q_{idx}", width="stretch"):
                st.session_state["advisor_question_input"] = q_text

        with st.form("advisor_qa_form", clear_on_submit=False):
            user_question = st.text_input(
                "Your inventory question:",
                key="advisor_question_input",
                placeholder="e.g., How many units of Cold Brew Coffee should I reorder and what are the assumptions?",
            )
            submitted = st.form_submit_button("Ask StockWise AI", type="primary")

        if submitted:
            if not user_question.strip():
                st.warning("Please enter a question first.")
            else:
                try:
                    with st.spinner("Analyzing verified inventory data..."):
                        qa_response = assistant.answer_inventory_question(
                            question=user_question,
                            recommendations=recommendations,
                            sales_summary=sales_summary,
                        )
                    st.session_state["last_qa_response"] = qa_response
                except ValueError as exc:
                    st.error(str(exc))

        if "last_qa_response" in st.session_state:
            st.divider()
            render_assistant_response(st.session_state["last_qa_response"])

        with st.expander("Inspect Grounded JSON Context Sent to AI (Transparency)", expanded=False):
            payload = build_inventory_context_payload(recommendations, sales_summary=sales_summary)
            st.code(json.dumps(payload, indent=2), language="json")


if __name__ == "__main__":
    main()
