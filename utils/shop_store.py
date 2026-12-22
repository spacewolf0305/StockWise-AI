"""Dual-backend (PostgreSQL / SQLite) encrypted token store for Shopify shops.

- Uses PostgreSQL automatically when DATABASE_URL is configured (e.g., Render Free Postgres or Neon).
- Falls back cleanly to parameterized local SQLite (data/shopify_shops.db) for development and tests.
- Encrypts OAuth access_token and refresh_token at rest using Fernet (AES-128-CBC + HMAC-SHA256)
  whenever SHOPIFY_TOKEN_ENCRYPTION_KEY is configured.
- Zero customer PII is stored.
"""

from __future__ import annotations

import base64
import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

DEFAULT_SHOPIFY_DB_PATH = Path("data/shopify_shops.db")
ENC_PREFIX = "enc:v1:"


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the active SQLite shop database path."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("SHOPIFY_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_SHOPIFY_DB_PATH


def _resolve_database_url(db_path: str | Path | None = None) -> str | None:
    """Return normalized PostgreSQL URL when configured (unless db_path forces SQLite)."""
    if db_path is not None:
        return None
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return None
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    return raw if raw.startswith("postgresql://") else None


def get_storage_backend(db_path: str | Path | None = None) -> str:
    """Return the active token storage backend name ('postgresql' or 'sqlite')."""
    return "postgresql" if _resolve_database_url(db_path) else "sqlite"


def _is_production() -> bool:
    # Same rule as api.security.is_production; utils/ doesn't import from api/.
    if os.getenv("STOCKWISE_ENV", "").strip().lower() in {"production", "prod"}:
        return True
    return bool(os.getenv("RENDER", "").strip())


def _build_fernet() -> Fernet | None:
    """Build a Fernet instance from SHOPIFY_TOKEN_ENCRYPTION_KEY (if configured)."""
    raw = os.getenv("SHOPIFY_TOKEN_ENCRYPTION_KEY", "").strip()
    if not raw:
        return None
    try:
        return Fernet(raw.encode("utf-8"))
    except (ValueError, TypeError):
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw.encode("utf-8")).digest())
        return Fernet(derived)


def _encrypt_value(value: str | None) -> str | None:
    """Encrypt a non-empty secret token if SHOPIFY_TOKEN_ENCRYPTION_KEY is set."""
    if value is None or value == "":
        return value
    fernet = _build_fernet()
    if fernet is None:
        if _is_production():
            raise RuntimeError(
                "SHOPIFY_TOKEN_ENCRYPTION_KEY is not set; refusing to store a Shopify "
                "token unencrypted in production."
            )
        return value
    token = fernet.encrypt(value.encode("utf-8")).decode("utf-8")
    return f"{ENC_PREFIX}{token}"


def _decrypt_value(value: str | None) -> str | None:
    """Decrypt an enc:v1: token value, leaving legacy plaintext untouched."""
    if value is None or not value.startswith(ENC_PREFIX):
        return value
    fernet = _build_fernet()
    if fernet is None:
        raise RuntimeError(
            "Encrypted Shopify token found, but SHOPIFY_TOKEN_ENCRYPTION_KEY is not configured."
        )
    ciphertext = value[len(ENC_PREFIX) :].encode("utf-8")
    try:
        return fernet.decrypt(ciphertext).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError(
            "Failed to decrypt Shopify token. Verify SHOPIFY_TOKEN_ENCRYPTION_KEY."
        ) from exc


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-style row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _connect_postgres(database_url: str) -> Any:
    """Open a PostgreSQL connection via psycopg with dict_row factory."""
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(database_url, row_factory=dict_row)


def _init_postgres_schema(database_url: str) -> None:
    """Create/migrate the shops table on PostgreSQL idempotently."""
    with closing(_connect_postgres(database_url)) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS shops (
                    shop_domain TEXT PRIMARY KEY,
                    access_token TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    installed_at TEXT NOT NULL,
                    billing_plan TEXT NOT NULL DEFAULT 'free',
                    refresh_token TEXT,
                    expires_at DOUBLE PRECISION
                )
                """
            )
            cur.execute("ALTER TABLE shops ADD COLUMN IF NOT EXISTS refresh_token TEXT")
            cur.execute("ALTER TABLE shops ADD COLUMN IF NOT EXISTS expires_at DOUBLE PRECISION")
        conn.commit()


def _init_sqlite_schema(resolved: Path) -> None:
    """Create/migrate the shops table on SQLite idempotently."""
    with closing(_connect_sqlite(resolved)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shops (
                    shop_domain TEXT PRIMARY KEY,
                    access_token TEXT NOT NULL,
                    scopes TEXT NOT NULL,
                    installed_at TEXT NOT NULL,
                    billing_plan TEXT NOT NULL DEFAULT 'free',
                    refresh_token TEXT,
                    expires_at REAL
                )
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(shops)").fetchall()
            }
            if "refresh_token" not in existing_cols:
                conn.execute("ALTER TABLE shops ADD COLUMN refresh_token TEXT")
            if "expires_at" not in existing_cols:
                conn.execute("ALTER TABLE shops ADD COLUMN expires_at REAL")


def init_shop_db(db_path: str | Path | None = None) -> str | Path:
    """Initialize shops table on the active backend (PostgreSQL or SQLite)."""
    database_url = _resolve_database_url(db_path)
    if database_url:
        _init_postgres_schema(database_url)
        return "postgresql"
    resolved = _resolve_db_path(db_path)
    _init_sqlite_schema(resolved)
    return resolved


def upsert_shop(
    shop_domain: str,
    access_token: str,
    scopes: str,
    billing_plan: str = "free",
    refresh_token: str | None = None,
    expires_at: float | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert or update an installed Shopify shop using parameterized SQL + optional encryption."""
    normalized_domain = shop_domain.strip().lower()
    installed_at = datetime.now(timezone.utc).isoformat()
    enc_access = _encrypt_value(access_token) or ""
    enc_refresh = _encrypt_value(refresh_token)

    database_url = _resolve_database_url(db_path)
    if database_url:
        _init_postgres_schema(database_url)
        with closing(_connect_postgres(database_url)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO shops (
                        shop_domain, access_token, scopes, installed_at,
                        billing_plan, refresh_token, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (shop_domain) DO UPDATE SET
                        access_token = EXCLUDED.access_token,
                        scopes = EXCLUDED.scopes,
                        installed_at = EXCLUDED.installed_at,
                        billing_plan = EXCLUDED.billing_plan,
                        refresh_token = EXCLUDED.refresh_token,
                        expires_at = EXCLUDED.expires_at
                    """,
                    (
                        normalized_domain,
                        enc_access,
                        scopes,
                        installed_at,
                        billing_plan,
                        enc_refresh,
                        expires_at,
                    ),
                )
            conn.commit()
    else:
        resolved = _resolve_db_path(db_path)
        _init_sqlite_schema(resolved)
        with closing(_connect_sqlite(resolved)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO shops (
                        shop_domain, access_token, scopes, installed_at,
                        billing_plan, refresh_token, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(shop_domain) DO UPDATE SET
                        access_token = excluded.access_token,
                        scopes = excluded.scopes,
                        installed_at = excluded.installed_at,
                        billing_plan = excluded.billing_plan,
                        refresh_token = excluded.refresh_token,
                        expires_at = excluded.expires_at
                    """,
                    (
                        normalized_domain,
                        enc_access,
                        scopes,
                        installed_at,
                        billing_plan,
                        enc_refresh,
                        expires_at,
                    ),
                )

    return {
        "shop_domain": normalized_domain,
        "scopes": scopes,
        "installed_at": installed_at,
        "billing_plan": billing_plan,
        "refresh_token": refresh_token,
        "expires_at": expires_at,
    }


def get_shop(
    shop_domain: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch and decrypt an installed shop record by domain, or None if not found."""
    normalized_domain = shop_domain.strip().lower()
    database_url = _resolve_database_url(db_path)

    if database_url:
        _init_postgres_schema(database_url)
        with closing(_connect_postgres(database_url)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT shop_domain, access_token, scopes, installed_at,
                           billing_plan, refresh_token, expires_at
                    FROM shops
                    WHERE shop_domain = %s
                    """,
                    (normalized_domain,),
                )
                row = cur.fetchone()
    else:
        resolved = _resolve_db_path(db_path)
        _init_sqlite_schema(resolved)
        with closing(_connect_sqlite(resolved)) as conn:
            row = conn.execute(
                """
                SELECT shop_domain, access_token, scopes, installed_at,
                       billing_plan, refresh_token, expires_at
                FROM shops
                WHERE shop_domain = ?
                """,
                (normalized_domain,),
            ).fetchone()

    if row is None:
        return None
    record = dict(row)
    record["access_token"] = _decrypt_value(record.get("access_token")) or ""
    record["refresh_token"] = _decrypt_value(record.get("refresh_token"))
    return record


def update_shop_billing_plan(
    shop_domain: str,
    billing_plan: str,
    db_path: str | Path | None = None,
) -> bool:
    """Update only a shop's active billing plan ('free' or 'pro')."""
    normalized_domain = shop_domain.strip().lower()
    normalized_plan = billing_plan.strip().lower() or "free"
    database_url = _resolve_database_url(db_path)

    if database_url:
        _init_postgres_schema(database_url)
        with closing(_connect_postgres(database_url)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE shops SET billing_plan = %s WHERE shop_domain = %s",
                    (normalized_plan, normalized_domain),
                )
                updated = bool(cur.rowcount and cur.rowcount > 0)
            conn.commit()
        return updated

    resolved = _resolve_db_path(db_path)
    _init_sqlite_schema(resolved)
    with closing(_connect_sqlite(resolved)) as conn:
        with conn:
            cursor = conn.execute(
                "UPDATE shops SET billing_plan = ? WHERE shop_domain = ?",
                (normalized_plan, normalized_domain),
            )
            return cursor.rowcount > 0


def delete_shop(
    shop_domain: str,
    db_path: str | Path | None = None,
) -> bool:
    """Delete an installed shop record (used on app uninstall & shop/redact webhooks)."""
    normalized_domain = shop_domain.strip().lower()
    database_url = _resolve_database_url(db_path)

    if database_url:
        _init_postgres_schema(database_url)
        with closing(_connect_postgres(database_url)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM shops WHERE shop_domain = %s",
                    (normalized_domain,),
                )
                deleted = bool(cur.rowcount and cur.rowcount > 0)
            conn.commit()
        return deleted

    resolved = _resolve_db_path(db_path)
    _init_sqlite_schema(resolved)
    with closing(_connect_sqlite(resolved)) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM shops WHERE shop_domain = ?",
                (normalized_domain,),
            )
            return cursor.rowcount > 0
