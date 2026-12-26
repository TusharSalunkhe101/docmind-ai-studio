"""SQLite database layer with WAL mode and strictly parameterized queries."""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

logger = logging.getLogger("docmind.db")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "docmind.db"


class DatabaseError(Exception):
    """Raised when a SQLite database operation fails."""


def get_db_path() -> Path:
    """Return the configured SQLite database file path."""
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield a WAL-mode SQLite connection with foreign keys and safe error handling."""
    target = db_path or get_db_path()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
        logger.exception("SQLite operation failed")
        raise DatabaseError("Database operation failed.") from exc
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize database tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT,
                provider TEXT NOT NULL DEFAULT 'email',
                picture TEXT DEFAULT '',
                created_at REAL NOT NULL,
                last_login_at REAL
            );
            """
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                identifier TEXT NOT NULL,
                attempted_at REAL NOT NULL,
                success INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_login_attempts_id_time ON login_attempts(identifier, attempted_at);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                requested_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_llm_requests_user_time ON llm_requests(user_id, requested_at);"
        )


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Fetch a user record by normalized email address."""
    normalized = email.strip().lower()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            SELECT id, email, name, password_hash, provider, picture, created_at, last_login_at
            FROM users
            WHERE email = ?
            LIMIT 1;
            """,
            (normalized,),
        )
        return _row_to_dict(cur.fetchone())


def get_user_by_id(user_id: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Fetch a user record by user ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            SELECT id, email, name, password_hash, provider, picture, created_at, last_login_at
            FROM users
            WHERE id = ?
            LIMIT 1;
            """,
            (user_id,),
        )
        return _row_to_dict(cur.fetchone())


def create_user(
    *,
    email: str,
    name: str,
    password_hash: Optional[str] = None,
    provider: str = "email",
    picture: str = "",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Insert a new user record and return the created user dictionary."""
    user_id = uuid.uuid4().hex
    now = time.time()
    normalized = email.strip().lower()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, name, password_hash, provider, picture, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (user_id, normalized, name.strip(), password_hash, provider, picture or "", now, now),
        )
    return {
        "id": user_id,
        "email": normalized,
        "name": name.strip(),
        "password_hash": password_hash,
        "provider": provider,
        "picture": picture or "",
        "created_at": now,
        "last_login_at": now,
    }


def upsert_google_user(
    *,
    email: str,
    name: str,
    picture: str = "",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Create or link a local user record on Google OIDC sign-in."""
    normalized = email.strip().lower()
    existing = get_user_by_email(normalized, db_path=db_path)
    now = time.time()
    if existing is None:
        return create_user(
            email=normalized,
            name=name or normalized.split("@")[0],
            password_hash=None,
            provider="google",
            picture=picture or "",
            db_path=db_path,
        )

    updated_name = name.strip() if name and name.strip() else existing["name"]
    updated_picture = picture if picture else existing.get("picture", "")
    # Preserve existing provider if email account already exists, or link Google if none
    provider = existing["provider"] if existing.get("password_hash") else "google"
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE users
            SET name = ?, picture = ?, provider = ?, last_login_at = ?
            WHERE id = ?;
            """,
            (updated_name, updated_picture, provider, now, existing["id"]),
        )
    refreshed = get_user_by_id(existing["id"], db_path=db_path)
    if refreshed is None:
        raise DatabaseError("Unable to load updated user record.")
    return refreshed


def update_last_login(user_id: str, db_path: Optional[Path] = None) -> None:
    """Update the last_login_at timestamp for a user."""
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?;",
            (now, user_id),
        )


def record_login_attempt(
    identifier: str,
    success: bool,
    db_path: Optional[Path] = None,
) -> None:
    """Record a login/signup attempt and prune records older than 24 hours."""
    now = time.time()
    cutoff = now - 86400
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO login_attempts (identifier, attempted_at, success)
            VALUES (?, ?, ?);
            """,
            (identifier, now, 1 if success else 0),
        )
        if success:
            # Clear prior failed attempts for this identifier after a successful sign-in
            conn.execute(
                "DELETE FROM login_attempts WHERE identifier = ? AND success = 0;",
                (identifier,),
            )
        conn.execute(
            "DELETE FROM login_attempts WHERE attempted_at < ?;",
            (cutoff,),
        )


def get_recent_failed_attempts(
    identifier: str,
    window_seconds: int = 900,
    db_path: Optional[Path] = None,
) -> list[float]:
    """Return timestamps of failed login attempts within the lockout window, newest last."""
    since = time.time() - window_seconds
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            SELECT attempted_at
            FROM login_attempts
            WHERE identifier = ? AND success = 0 AND attempted_at >= ?
            ORDER BY attempted_at ASC;
            """,
            (identifier, since),
        )
        return [float(row["attempted_at"]) for row in cur.fetchall()]


def count_recent_llm_requests(
    user_id: str,
    window_seconds: int = 600,
    db_path: Optional[Path] = None,
) -> list[float]:
    """Return timestamps of recent LLM requests for rate limiting."""
    since = time.time() - window_seconds
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            SELECT requested_at
            FROM llm_requests
            WHERE user_id = ? AND requested_at >= ?
            ORDER BY requested_at ASC;
            """,
            (user_id, since),
        )
        return [float(row["requested_at"]) for row in cur.fetchall()]


def record_llm_request(user_id: str, db_path: Optional[Path] = None) -> None:
    """Record an LLM request timestamp and prune entries older than 1 hour."""
    now = time.time()
    cutoff = now - 3600
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO llm_requests (user_id, requested_at) VALUES (?, ?);",
            (user_id, now),
        )
        conn.execute(
            "DELETE FROM llm_requests WHERE requested_at < ?;",
            (cutoff,),
        )
