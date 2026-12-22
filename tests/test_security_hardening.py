"""Tests for rate limits, the daily AI cap, production checks, docs and headers."""

from __future__ import annotations

import re

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

import api.shopify_app as shopify_app
from api.main import app
from api.security import (
    LIMITS,
    RATE_LIMITER,
    Limit,
    RateLimiter,
    bucket_for_path,
    check_production_config,
)
from utils import shop_store

client = TestClient(app)

ASK = {"demo": True, "question": "Which SKUs risk stockout first?"}
STRONG_KEY = "k" * 40


def _production(monkeypatch, api_key=STRONG_KEY, enc_key="set"):
    monkeypatch.setenv("RENDER", "true")
    if api_key is None:
        monkeypatch.delenv("STOCKWISE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("STOCKWISE_API_KEY", api_key)
    if enc_key is None:
        monkeypatch.delenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", raising=False)
    else:
        monkeypatch.setenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())


# --- Rate limits -----------------------------------------------------------


def test_ai_advisor_is_limited_per_visitor():
    limit = LIMITS["ai"].requests
    for _ in range(limit):
        assert client.post("/shopify/app/ask", json=ASK).status_code == 200
    blocked = client.post("/shopify/app/ask", json=ASK)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert "Too many requests" in blocked.json()["detail"]
    # The block response still carries the safety headers.
    assert blocked.headers["X-Content-Type-Options"] == "nosniff"


def test_limits_are_per_bucket():
    for _ in range(LIMITS["ai"].requests + 1):
        client.post("/shopify/app/ask", json=ASK)
    # The AI bucket is full, but ordinary pages still work.
    assert client.get("/shopify/privacy").status_code == 200


def test_health_and_webhooks_are_never_limited():
    for _ in range(LIMITS["default"].requests + 5):
        assert client.get("/health").status_code == 200
    assert bucket_for_path("/shopify/webhooks/app-uninstalled") is None
    for _ in range(LIMITS["default"].requests + 5):
        # Rejected for a bad signature, never for speed.
        assert client.post("/shopify/webhooks/shop-redact", content=b"{}").status_code == 401


def test_on_render_each_real_visitor_gets_own_budget(monkeypatch):
    _production(monkeypatch)
    limit = LIMITS["ai"].requests
    for _ in range(limit):
        client.post("/shopify/app/ask", json=ASK, headers={"True-Client-IP": "203.0.113.1"})
    assert client.post("/shopify/app/ask", json=ASK, headers={"True-Client-IP": "203.0.113.1"}).status_code == 429
    assert client.post("/shopify/app/ask", json=ASK, headers={"True-Client-IP": "203.0.113.2"}).status_code == 200


def test_forged_forwarded_for_header_does_not_reset_limit(monkeypatch):
    _production(monkeypatch)
    headers = {"True-Client-IP": "203.0.113.9"}
    for _ in range(LIMITS["ai"].requests):
        client.post("/shopify/app/ask", json=ASK, headers=headers)
    forged = {**headers, "X-Forwarded-For": "198.51.100.77"}
    assert client.post("/shopify/app/ask", json=ASK, headers=forged).status_code == 429


def test_client_ip_headers_ignored_off_render():
    # Locally nothing sits in front of the app, so these headers could be faked.
    for i in range(LIMITS["ai"].requests):
        client.post("/shopify/app/ask", json=ASK, headers={"True-Client-IP": f"10.0.0.{i}"})
    assert client.post("/shopify/app/ask", json=ASK, headers={"True-Client-IP": "10.0.0.250"}).status_code == 429


def test_sliding_window_math():
    limiter = RateLimiter()
    limit = Limit(10, 60)
    t0 = 6000.0  # start of a window
    for i in range(10):
        assert limiter.hit("ai", "x", limit, now=t0 + i) == 0
    wait = limiter.hit("ai", "x", limit, now=t0 + 30)
    assert wait == 36  # full window: next one starts at 6060, then 6 more seconds of slide
    # Half way into the next window, half of the old 10 still counts: 5 more fit.
    for _ in range(5):
        assert limiter.hit("ai", "x", limit, now=t0 + 90) == 0
    assert limiter.hit("ai", "x", limit, now=t0 + 90) > 0
    # Two windows later nothing old counts.
    for _ in range(10):
        assert limiter.hit("ai", "x", limit, now=t0 + 200) == 0


def test_retry_after_is_honest():
    """Waiting exactly Retry-After seconds always gets the next request through."""
    limit = Limit(10, 60)
    for offset in (0.0, 7.5, 31.0, 59.9):
        limiter = RateLimiter()
        now = 6000.0 + offset
        while limiter.hit("ai", "y", limit, now=now) == 0:
            now += 2.3
        wait = limiter.hit("ai", "y", limit, now=now)
        assert wait > 0
        # A blocked request doesn't count, so we can probe without changing state.
        assert limiter.hit("ai", "y", limit, now=now + wait - 1.01) > 0  # not too generous
        assert limiter.hit("ai", "y", limit, now=now + wait) == 0  # not too strict


def test_limiter_memory_is_bounded(monkeypatch):
    limiter = RateLimiter()
    monkeypatch.setattr(RateLimiter, "MAX_KEYS", 50)
    for i in range(500):
        limiter.hit("ai", f"ip{i}", LIMITS["ai"], now=1000.0)
    assert len(limiter._windows) <= 50


# --- Daily AI cap ----------------------------------------------------------


class _FakeAssistant:
    calls_with_key = 0

    def __init__(self, api_key=None, **_kwargs):
        self.has_key = api_key != ""

    @property
    def is_configured(self):
        return self.has_key

    def answer_inventory_question(self, **_kwargs):
        from services.genai_assistant import AssistantResponse

        if self.has_key:
            _FakeAssistant.calls_with_key += 1
        return AssistantResponse(
            headline="h",
            key_findings=(),
            recommended_actions=(),
            risks_and_limitations=(),
            used_llm=self.has_key,
            model_name="gemini" if self.has_key else "deterministic-fallback",
            status_note="from gemini" if self.has_key else "fallback",
        )


def test_demo_ai_answers_capped_per_day(monkeypatch):
    monkeypatch.setattr(shopify_app, "StockWiseAssistant", _FakeAssistant)
    monkeypatch.setenv("STOCKWISE_DEMO_AI_DAILY_LIMIT", "3")
    _FakeAssistant.calls_with_key = 0
    answers = [client.post("/shopify/app/ask", json=ASK).json() for _ in range(5)]
    assert [a["used_llm"] for a in answers] == [True, True, True, False, False]
    assert _FakeAssistant.calls_with_key == 3
    assert "limit has been reached" in answers[-1]["status_note"]


def test_ai_cap_not_spent_when_gemini_not_configured(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("STOCKWISE_DEMO_AI_DAILY_LIMIT", "1")
    for _ in range(3):
        body = client.post("/shopify/app/ask", json=ASK).json()
        assert body["used_llm"] is False
        assert "limit has been reached" not in body["status_note"]


# --- Fail closed in production --------------------------------------------


def test_production_refuses_to_start_without_api_key(monkeypatch):
    _production(monkeypatch, api_key=None)
    with pytest.raises(RuntimeError, match="STOCKWISE_API_KEY"):
        check_production_config()


def test_production_refuses_to_start_without_encryption_key(monkeypatch):
    _production(monkeypatch, enc_key=None)
    with pytest.raises(RuntimeError, match="SHOPIFY_TOKEN_ENCRYPTION_KEY"):
        check_production_config()


def test_production_starts_when_configured(monkeypatch):
    _production(monkeypatch)
    check_production_config()
    with TestClient(app) as started:  # runs the startup check for real
        assert started.get("/health").status_code == 200


def test_app_startup_fails_without_secrets(monkeypatch):
    _production(monkeypatch, api_key=None, enc_key=None)
    with pytest.raises(RuntimeError, match="Refusing to start"):
        with TestClient(app):
            pass


def test_local_dev_runs_without_secrets(monkeypatch):
    monkeypatch.delenv("STOCKWISE_API_KEY", raising=False)
    monkeypatch.delenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", raising=False)
    check_production_config()


def test_api_never_runs_unlocked_in_production(monkeypatch):
    _production(monkeypatch, api_key=None)
    res = client.post("/api/v1/forecast/csv", files={"file": ("s.csv", b"date,sku\n", "text/csv")})
    assert res.status_code == 503


def test_store_token_never_saved_unencrypted_in_production(monkeypatch):
    _production(monkeypatch, enc_key=None)
    with pytest.raises(RuntimeError, match="unencrypted"):
        shop_store._encrypt_value("shpat_secret")


def test_store_token_encrypted_in_production(monkeypatch):
    _production(monkeypatch)
    stored = shop_store._encrypt_value("shpat_secret")
    assert stored.startswith(shop_store.ENC_PREFIX) and "shpat_secret" not in stored
    assert shop_store._decrypt_value(stored) == "shpat_secret"


# --- API docs --------------------------------------------------------------


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"])
def test_docs_hidden_in_production(monkeypatch, path):
    _production(monkeypatch)
    assert client.get(path).status_code == 404


def test_docs_available_locally():
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/api/v1/forecast/csv" in spec["paths"]
    assert "/docs" not in spec["paths"]  # the docs routes don't list themselves


def test_root_does_not_advertise_docs_in_production(monkeypatch):
    _production(monkeypatch)
    assert "docs" not in client.get("/").json()


def test_dashboard_hides_docs_link_in_production(monkeypatch):
    _production(monkeypatch)
    assert 'href="/docs"' not in client.get("/shopify/app?demo=true").text


# --- Browser-safety headers ------------------------------------------------


def test_standard_headers_on_json(monkeypatch):
    res = client.get("/health")
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'none'" in res.headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in res.headers["Content-Security-Policy"]
    assert "Strict-Transport-Security" not in res.headers  # local http
    _production(monkeypatch)
    assert "max-age=31536000" in client.get("/health").headers["Strict-Transport-Security"]


@pytest.mark.parametrize("path", ["/shopify/privacy", "/shopify/support"])
def test_static_pages_keep_styles_and_open_inside_shopify(path):
    res = client.get(path)
    csp = res.headers["Content-Security-Policy"]
    assert "<style>" in res.text and "style-src 'unsafe-inline'" in csp
    assert "https://admin.shopify.com" in csp.split("frame-ancestors")[1]
    assert "script-src" not in csp  # falls back to default-src 'none': no scripts
    assert "X-Frame-Options" not in res.headers


def test_dashboard_csp_uses_nonce_and_stays_embeddable():
    res = client.get("/shopify/app?demo=true")
    csp = res.headers["Content-Security-Policy"]
    nonce = re.search(r"'nonce-([^']+)'", csp).group(1)
    assert f'<script nonce="{nonce}">' in res.text
    assert "frame-ancestors 'self' https://admin.shopify.com;" in csp
    assert "object-src 'none'" in csp and "base-uri 'none'" in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    # No X-Frame-Options here: it would stop Shopify admin from showing the app.
    assert "X-Frame-Options" not in res.headers
    # Every script on the page carries the nonce, and there are no inline handlers.
    assert res.text.count("<script") == res.text.count(f'<script nonce="{nonce}">')
    assert not re.search(r"\son(click|input|change|submit)=", res.text)


def test_each_dashboard_load_gets_a_new_nonce():
    a = client.get("/shopify/app?demo=true").headers["Content-Security-Policy"]
    b = client.get("/shopify/app?demo=true").headers["Content-Security-Policy"]
    assert a != b


def test_dashboard_buttons_still_wired_up():
    page = client.get("/shopify/app?demo=true").text
    for needed in (
        "getElementById('sku-search').addEventListener('input', filterRows)",
        "getElementById('risk-filter').addEventListener('change', filterRows)",
        "getElementById('ask-form').addEventListener('submit', askAdvisor)",
        "chip.addEventListener('click', () => quickAsk(chip.dataset.question))",
    ):
        assert needed in page
    assert page.count('class="chip" data-question=') == 3
