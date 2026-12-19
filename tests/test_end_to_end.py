"""End-to-end integration tests covering the complete StockWise AI pipeline."""

from pathlib import Path

import plotly.graph_objects as go

from app import (
    build_backtest_chart,
    build_demand_forecast_bar_chart,
    build_pytorch_loss_chart,
    build_sku_history_and_forecast_chart,
    build_stock_vs_rop_chart,
    build_store_mae_chart,
)
from models.pytorch_forecaster import compare_all_models
from services.genai_assistant import StockWiseAssistant
from services.inventory_engine import build_inventory_report
from utils.data_generator import generate_sample_dataset
from utils.data_loader import compute_sales_summary, load_and_clean_sales_csv
from utils.database import load_sales_data, save_sales_data


def test_full_pipeline_csv_to_assistant_and_charts(tmp_path: Path) -> None:
    """Verify full flow: raw CSV -> clean -> SQLite -> ML/PyTorch -> inventory -> AI -> charts."""
    raw_csv = tmp_path / "raw_e2e.csv"
    db_file = tmp_path / "e2e.db"

    generate_sample_dataset(
        output_path=raw_csv,
        start_date="2025-07-01",
        end_date="2025-11-30",
        seed=42,
        include_anomalies=True,
    )

    cleaned_df, report = load_and_clean_sales_csv(raw_csv)
    assert report.duplicates_removed == 5
    assert cleaned_df["units_sold"].isna().sum() == 0

    written = save_sales_data(cleaned_df, db_path=db_file, replace_existing=True)
    reloaded = load_sales_data(db_path=db_file)
    assert written == len(reloaded)

    # Evaluate two contrasting SKUs: SKU-102 (low stock) and SKU-104 (overstock)
    selected_skus = ["SKU-102", "SKU-104"]
    forecast_map = {}
    all_results = {}

    for pid in selected_skus:
        sku_df = reloaded[reloaded["product_id"] == pid]
        comp = compare_all_models(sku_df, test_days=20, seed=42)
        forecast_map[pid] = (
            comp.winner_forecast_30d_df,
            comp.overall_winner,
            comp.winner_metrics.mae,
        )
        merged_test = comp.baseline_result.test_predictions_df.merge(
            comp.pytorch_result.test_predictions_df[["date", "pytorch_pred"]],
            on="date",
            how="left",
        )
        all_results[pid] = {
            "product_name": comp.product_name,
            "metrics_table": comp.metrics_table,
            "test_predictions_df": merged_test,
            "forecast_30d_df": comp.winner_forecast_30d_df,
            "pytorch_train_losses": comp.pytorch_result.train_losses,
            "pytorch_val_losses": comp.pytorch_result.val_losses,
            "pytorch_best_epoch": comp.pytorch_result.best_epoch,
        }

    subset_sales = reloaded[reloaded["product_id"].isin(selected_skus)]
    recs = build_inventory_report(subset_sales, forecast_map)
    recs_by_id = {r.product_id: r for r in recs}

    assert recs_by_id["SKU-102"].risk_level == "CRITICAL"
    assert recs_by_id["SKU-102"].suggested_reorder_qty > 0
    assert recs_by_id["SKU-104"].risk_level == "OVERSTOCK"
    assert recs_by_id["SKU-104"].suggested_reorder_qty == 0

    # Verify offline grounded assistant produces structured answer
    summary = compute_sales_summary(subset_sales)
    assistant = StockWiseAssistant(api_key="", load_env=False)
    qa = assistant.answer_inventory_question(
        "Which SKU needs urgent reordering?",
        recs,
        sales_summary=summary,
    )
    assert qa.used_llm is False
    assert len(qa.key_findings) >= 2
    assert len(qa.recommended_actions) >= 1

    # Verify all Streamlit Plotly chart builders produce valid Figures
    sku_102_df = reloaded[reloaded["product_id"] == "SKU-102"]
    res_102 = all_results["SKU-102"]

    figures = [
        build_stock_vs_rop_chart(recs),
        build_demand_forecast_bar_chart(recs),
        build_sku_history_and_forecast_chart(
            sku_102_df,
            res_102["forecast_30d_df"],
            res_102["product_name"],
            recs_by_id["SKU-102"].forecast_model_used,
        ),
        build_backtest_chart(
            res_102["test_predictions_df"],
            res_102["product_name"],
            include_pytorch=True,
        ),
        build_pytorch_loss_chart(
            res_102["pytorch_train_losses"],
            res_102["pytorch_val_losses"],
            res_102["pytorch_best_epoch"],
            res_102["product_name"],
        ),
        build_store_mae_chart(all_results),
    ]
    for fig in figures:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_security_hygiene_files_protect_secrets_and_local_db() -> None:
    """Verify .gitignore blocks secrets/databases and .env.example has no real key."""
    repo_root = Path(__file__).resolve().parent.parent
    gitignore_text = (repo_root / ".gitignore").read_text(encoding="utf-8")
    env_example_text = (repo_root / ".env.example").read_text(encoding="utf-8")

    assert ".env" in gitignore_text
    assert ".venv/" in gitignore_text
    assert "*.db" in gitignore_text
    assert "GEMINI_API_KEY=your_gemini_api_key_here" in env_example_text
