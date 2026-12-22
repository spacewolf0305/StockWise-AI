"""Shared test setup."""

import pytest

from api.security import AI_USAGE, RATE_LIMITER


@pytest.fixture(autouse=True)
def _fresh_security_counters(monkeypatch):
    """Each test starts with empty rate-limit and AI-usage counters, in dev mode."""
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("STOCKWISE_ENV", raising=False)
    RATE_LIMITER.reset()
    AI_USAGE.reset()
    yield
    RATE_LIMITER.reset()
    AI_USAGE.reset()
