"""Production hardening for the StockWise AI API.

Everything security-related that is not tied to one route lives here:

- is_production() decides whether we're running for real (on Render) or locally.
- check_production_config() stops the server from starting without its secrets.
- RateLimiter + SecurityMiddleware cap how often one visitor can hit each route.
- AI_USAGE caps how many Gemini answers we pay for per day.
- The middleware also adds the standard browser-safety headers to every response.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

logger = logging.getLogger(__name__)

# Secrets the server must have before it is allowed to run in production.
REQUIRED_PRODUCTION_SECRETS = ("STOCKWISE_API_KEY", "SHOPIFY_TOKEN_ENCRYPTION_KEY")
MIN_API_KEY_LENGTH = 32

# Swagger/ReDoc pages. They're only served outside production.
DOCS_PATHS = ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json")


def is_production() -> bool:
    """True on Render (it sets RENDER=true) or when STOCKWISE_ENV=production."""
    env = os.getenv("STOCKWISE_ENV", "").strip().lower()
    if env in {"production", "prod"}:
        return True
    return bool(os.getenv("RENDER", "").strip())


def check_production_config() -> None:
    """Refuse to start in production if a secret is missing.

    Without STOCKWISE_API_KEY the forecasting API would be open to anyone, and
    without SHOPIFY_TOKEN_ENCRYPTION_KEY store keys would be saved unencrypted.
    Crashing on startup is the safe choice: on Render a deploy that fails its
    health check never replaces the version that's already running.
    """
    if not is_production():
        return
    missing = [name for name in REQUIRED_PRODUCTION_SECRETS if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            "Refusing to start in production without these settings: " + ", ".join(missing)
        )
    if len(os.getenv("STOCKWISE_API_KEY", "").strip()) < MIN_API_KEY_LENGTH:
        logger.warning(
            "STOCKWISE_API_KEY is shorter than %d characters; use a long random value.",
            MIN_API_KEY_LENGTH,
        )


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Limit:
    requests: int
    window_seconds: int = 60


# Per visitor (IP address). Numbers are generous for a real merchant clicking
# around, and far too low to be useful for flooding the server.
LIMITS: dict[str, Limit] = {
    "ai": Limit(10),  # questions to the AI advisor
    "heavy": Limit(20),  # ML forecasting endpoints
    "auth": Limit(20),  # install, OAuth callback, billing
    "page": Limit(30),  # dashboard and CSV download
    "default": Limit(120),  # everything else
}

EXEMPT_PATHS = {"/", "/health"}


def bucket_for_path(path: str) -> str | None:
    """Pick the rate-limit bucket for a URL path. None means not limited."""
    if path in EXEMPT_PATHS:
        return None
    # Shopify sends these from its own servers for every store, and each one is
    # signature-checked. Limiting them by IP would drop real uninstall/GDPR events.
    if path.startswith("/shopify/webhooks/"):
        return None
    if path in {"/shopify/app/ask", "/api/v1/assistant/ask-csv"}:
        return "ai"
    if path.startswith("/api/v1/"):
        return "heavy"
    if path in {
        "/shopify/install",
        "/shopify/callback",
        "/shopify/session/exchange",
        "/shopify/billing/upgrade",
    }:
        return "auth"
    if path in {"/shopify/app", "/shopify/app/po.csv", "/shopify/app/po-link"}:
        return "page"
    return "default"


class RateLimiter:
    """Sliding-window counter per (bucket, client).

    Keeps two counters per key: the current window and the previous one. The
    previous window's count is weighted by how much of it still overlaps the
    last `window_seconds`, which avoids the double burst you get at the edge of
    a plain fixed window. Memory is a few numbers per visitor.
    """

    MAX_KEYS = 20_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # key -> [window_start, current_count, previous_count]
        self._windows: dict[tuple[str, str], list[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()

    def hit(self, bucket: str, client: str, limit: Limit, now: float | None = None) -> int:
        """Record one request. Returns 0 if allowed, else seconds to wait."""
        now = time.time() if now is None else now
        window = limit.window_seconds
        start = math.floor(now / window) * window
        key = (bucket, client)
        with self._lock:
            entry = self._windows.get(key)
            if entry is None:
                if len(self._windows) >= self.MAX_KEYS:
                    self._prune(now)
                entry = [start, 0.0, 0.0]
                self._windows[key] = entry
            elif entry[0] != start:
                # Moved into a new window. If we skipped one entirely, the old
                # count no longer overlaps at all.
                entry[2] = entry[1] if start - entry[0] == window else 0.0
                entry[1] = 0.0
                entry[0] = start

            overlap = 1.0 - (now - start) / window
            estimated = entry[2] * overlap + entry[1]
            if estimated + 1 > limit.requests:
                return self._retry_after(entry, now, window, limit)
            entry[1] += 1
            return 0

    @staticmethod
    def _retry_after(entry: list[float], now: float, window: int, limit: Limit) -> int:
        """Seconds until one more request would fit, if nothing else arrives."""
        start, current, previous = entry
        room = limit.requests - 1  # the estimate must drop to this or below
        if current <= room:
            # Fits later in this window, once enough of the old one slides out.
            wait_until = start + window * (1.0 - (room - current) / previous)
        else:
            # This window is full. In the next one it becomes the "previous"
            # window and has to slide out far enough.
            wait_until = start + window + window * (1.0 - room / current)
        return max(1, math.ceil(wait_until - now))

    def _prune(self, now: float) -> None:
        stale = [k for k, v in self._windows.items() if now - v[0] >= 2 * LIMITS[k[0]].window_seconds]
        for key in stale:
            del self._windows[key]
        if len(self._windows) >= self.MAX_KEYS:
            # Still full of active visitors. Starting over only resets counters;
            # it never lets anyone past their own limit for long.
            logger.warning("Rate limiter key table full; resetting counters.")
            self._windows.clear()


RATE_LIMITER = RateLimiter()


def client_ip(request: Request) -> str:
    """Best-effort real visitor IP.

    On Render, Cloudflare sits in front and sets True-Client-IP, which a visitor
    can't fake. X-Forwarded-For is NOT used: Render appends to whatever the
    visitor sent, so its first entry can be anything. Off Render those headers
    could be forged, so we use the socket address instead.
    """
    if os.getenv("RENDER", "").strip():
        for header in ("true-client-ip", "cf-connecting-ip"):
            value = request.headers.get(header, "").strip()
            if value:
                return value
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Daily cap on paid AI answers
# ---------------------------------------------------------------------------


def _int_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


class DailyAIUsage:
    """Counts Gemini answers per UTC day so a flood can't run up the bill.

    Demo visitors share one pool. Each installed store gets its own pool.
    When a pool is empty the advisor still answers, using the built-in
    summary that doesn't call Gemini.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day = ""
        self._counts: dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self._day = ""
            self._counts.clear()

    @staticmethod
    def limit_for(pool: str) -> int:
        if pool == "demo":
            return _int_env("STOCKWISE_DEMO_AI_DAILY_LIMIT", 200)
        return _int_env("STOCKWISE_SHOP_AI_DAILY_LIMIT", 100)

    def try_use(self, pool: str) -> bool:
        """Take one answer from the pool. False means today's pool is used up."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            if today != self._day:
                self._day = today
                self._counts.clear()
            used = self._counts.get(pool, 0)
            if used >= self.limit_for(pool):
                return False
            self._counts[pool] = used + 1
            return True


AI_USAGE = DailyAIUsage()


# ---------------------------------------------------------------------------
# Middleware: rate limits + browser-safety headers
# ---------------------------------------------------------------------------

# Used for JSON and anything else that doesn't set its own policy: load nothing,
# never be framed.
DEFAULT_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"

# Plain HTML pages without scripts (privacy policy, support). They keep their
# inline styles, and may open inside the Shopify admin from the dashboard.
STATIC_HTML_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; "
    "base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'self' https://admin.shopify.com https://*.myshopify.com"
)


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        bucket = bucket_for_path(path)
        if bucket is not None and request.method != "OPTIONS":
            wait = RATE_LIMITER.hit(bucket, client_ip(request), LIMITS[bucket])
            if wait:
                response: Response = JSONResponse(
                    {"detail": "Too many requests. Please wait a moment and try again."},
                    status_code=429,
                    headers={"Retry-After": str(wait)},
                )
                add_security_headers(response, path)
                return response

        response = await call_next(request)
        add_security_headers(response, path)
        return response


def add_security_headers(response: Response, path: str) -> None:
    headers = response.headers
    headers.setdefault("X-Content-Type-Options", "nosniff")
    # Other sites only ever see our domain, never the full URL with its query.
    headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if is_production():
        headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    # Pages that set their own CSP (the Shopify dashboard must allow being
    # framed by the Shopify admin) keep it. Local Swagger docs need its CDN.
    if "content-security-policy" in headers or path in DOCS_PATHS:
        return
    if headers.get("content-type", "").startswith("text/html"):
        headers["Content-Security-Policy"] = STATIC_HTML_CSP
    else:
        headers["Content-Security-Policy"] = DEFAULT_CSP
        headers.setdefault("X-Frame-Options", "DENY")
