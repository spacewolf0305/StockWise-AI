"""Unit tests for the grounded Gemini API assistant (services/genai_assistant.py)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from services.genai_assistant import (
    MAX_QUESTION_CHARS,
    StockWiseAssistant,
    StructuredAIResponse,
    build_inventory_context_payload,
)
from services.inventory_engine import InventoryRecommendation, assess_sku_inventory


def _sample_recommendation() -> InventoryRecommendation:
    fcst = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=30, freq="D"),
            "product_id": "SKU-102",
            "predicted_units": [24.0] * 30,
            "record_type": "forecast",
        }
    )
    return assess_sku_inventory(
        product_id="SKU-102",
        product_name="Artisan Cold Brew Coffee",
        category="Beverages",
        current_stock=35,
        lead_time_days=6,
        unit_price=5.49,
        historical_daily_std=10.52,
        forecast_30d_df=fcst,
        forecast_model_used="Random Forest",
        model_mae=4.706,
    )


class _FakeModelsAPI:
    def __init__(self, response_text: str | None = None, raise_exc: Exception | None = None):
        self.response_text = response_text
        self.raise_exc = raise_exc
        self.last_prompt: str = ""
        self.last_model: str = ""

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.last_model = model
        self.last_prompt = contents
        if self.raise_exc is not None:
            raise self.raise_exc
        return SimpleNamespace(text=self.response_text)


def test_context_payload_contains_grounded_metrics() -> None:
    """Serialized JSON context preserves exact verified SKU numbers."""
    rec = _sample_recommendation()
    payload = build_inventory_context_payload([rec], sales_summary={"num_products": 6})

    sku_entry = payload["sku_inventory_analysis"][0]  # type: ignore[index]
    assert sku_entry["product_id"] == "SKU-102"
    assert sku_entry["current_stock"] == 35
    assert sku_entry["risk_level"] == "CRITICAL"
    assert sku_entry["suggested_reorder_qty"] > 0
    assert payload["store_historical_summary"]["num_products"] == 6  # type: ignore[index]


def test_placeholder_key_uses_safe_deterministic_fallback() -> None:
    """Unconfigured or placeholder GEMINI_API_KEY falls back cleanly without crashing."""
    rec = _sample_recommendation()
    assistant = StockWiseAssistant(
        api_key="your_gemini_api_key_here",
        load_env=False,
    )

    assert assistant.is_configured is False
    resp = assistant.explain_sku_recommendation(rec)

    assert resp.used_llm is False
    assert "SKU-102" in resp.headline
    assert len(resp.key_findings) >= 2
    assert len(resp.recommended_actions) >= 1
    assert len(resp.risks_and_limitations) >= 1


def test_mocked_gemini_returns_parsed_structured_response() -> None:
    """Valid Gemini JSON response is parsed cleanly and user questions are delimited."""
    rec = _sample_recommendation()
    mock_payload = StructuredAIResponse(
        headline="Artisan Cold Brew Coffee is at critical stockout risk.",
        key_findings=[
            "Current stock is 35 units (~1.5 days of supply), below the 6-day lead time.",
            "30-day demand forecast is 720.0 units (Random Forest, MAE 4.706 units/day).",
        ],
        recommended_actions=[
            f"Order {rec.suggested_reorder_qty} units immediately to restore 30-day coverage plus safety stock."
        ],
        risks_and_limitations=[
            "Forecasts are estimates based on past sales and are not guaranteed.",
        ],
    ).model_dump_json()

    fake_models = _FakeModelsAPI(response_text=mock_payload)
    fake_client = SimpleNamespace(models=fake_models)
    assistant = StockWiseAssistant(client=fake_client, model_name="gemini-2.5-flash", load_env=False)

    resp = assistant.answer_inventory_question(
        "Should I reorder Cold Brew today?",
        [rec],
    )

    assert resp.used_llm is True
    assert resp.model_name == "gemini-2.5-flash"
    assert "critical" in resp.headline.lower()
    assert "<user_question>" in fake_models.last_prompt
    assert "Should I reorder Cold Brew today?" in fake_models.last_prompt


def test_invalid_questions_raise_value_error() -> None:
    """Empty or oversized questions are rejected before contacting the API."""
    rec = _sample_recommendation()
    assistant = StockWiseAssistant(api_key="", load_env=False)

    with pytest.raises(ValueError, match="cannot be empty"):
        assistant.answer_inventory_question("   ", [rec])

    with pytest.raises(ValueError, match="maximum allowed length"):
        assistant.answer_inventory_question("x" * (MAX_QUESTION_CHARS + 1), [rec])


def test_api_failure_falls_back_gracefully() -> None:
    """Transient Gemini API exceptions degrade safely to deterministic summaries."""
    rec = _sample_recommendation()
    fake_models = _FakeModelsAPI(raise_exc=RuntimeError("Simulated network outage"))
    fake_client = SimpleNamespace(models=fake_models)
    assistant = StockWiseAssistant(client=fake_client, load_env=False)

    resp = assistant.explain_sku_recommendation(rec, allow_fallback=True)

    assert resp.used_llm is False
    assert "RuntimeError" in resp.status_note
    assert "SKU-102" in resp.headline
