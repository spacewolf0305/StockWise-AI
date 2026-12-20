"""Parameterized SQLite storage for installed Shopify merchant shops.

Stores only merchant shop domain, OAuth offline access token, granted scopes,
installation timestamp, and billing plan. Zero customer PII is persisted.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SHOPIFY_DB_PATH = Path("data/shopify_shops.db")


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the active Shopify shop database path."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("SHOPIFY_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_SHOPIFY_DB_PATH


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-style row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_shop_db(db_path: str | Path | None = None) -> Path:
    """Create the shops table if missing and auto-migrate legacy columns."""
    resolved = _resolve_db_path(db_path)
    with closing(_connect(resolved)) as conn:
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
    """Insert or update an installed Shopify shop using parameterized SQL."""
    resolved = init_shop_db(db_path)
    normalized_domain = shop_domain.strip().lower()
    installed_at = datetime.now(timezone.utc).isoformat()

    with closing(_connect(resolved)) as conn:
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
                    access_token,
                    scopes,
                    installed_at,
                    billing_plan,
                    refresh_token,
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
    """Fetch an installed shop record by domain, or None if not found."""
    resolved = init_shop_db(db_path)
    normalized_domain = shop_domain.strip().lower()

    with closing(_connect(resolved)) as conn:
        row = conn.execute(
            """
            SELECT shop_domain, access_token, scopes, installed_at,
                   billing_plan, refresh_token, expires_at
            FROM shops
            WHERE shop_domain = ?
            """,
            (normalized_domain,),
        ).fetchone()

    return dict(row) if row is not None else None


def delete_shop(
    shop_domain: str,
    db_path: str | Path | None = None,
) -> bool:
    """Delete an installed shop record (used on app uninstall & shop/redact webhooks)."""
    resolved = init_shop_db(db_path)
    normalized_domain = shop_domain.strip().lower()

    with closing(_connect(resolved)) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM shops WHERE shop_domain = ?",
                (normalized_domain,),
            )
            return cursor.rowcount > 0
