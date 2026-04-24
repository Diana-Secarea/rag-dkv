"""
JWT utilities and user store.

UserStore
  SQLite-backed table of (user_id, password_hash).
  user_id = slugified lowercase username chosen at registration.

JWT
  HS256, payload: {"sub": user_id, "exp": unix_timestamp}
  Signed with settings.jwt_secret_key.
"""
from __future__ import annotations

import re
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import bcrypt
import jwt

from app.core.config import get_settings


def _slugify(name: str) -> str:
    """Lowercase, keep only alphanum + underscores, collapse runs."""
    slug = re.sub(r"[^a-z0-9_]+", "_", name.lower().strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "user"


# ── User Store ────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class UserStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def initialize(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._get_conn()
        conn.execute(_DDL)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def register(self, username: str, password: str) -> str:
        """
        Create a new user.  Returns user_id.
        Raises ValueError if the username is already taken.
        """
        user_id = _slugify(username)
        if not user_id:
            raise ValueError("Invalid username")
        password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO users (user_id, password_hash) VALUES (?, ?)",
                (user_id, password_hash),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise ValueError(f"Username '{user_id}' is already taken")
        return user_id

    def verify(self, username: str, password: str) -> str | None:
        """
        Verify credentials.  Returns user_id on success, None on failure.
        """
        user_id = _slugify(username)
        conn = self._get_conn()
        row = conn.execute(
            "SELECT password_hash FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            return None
        if not bcrypt.checkpw(password.encode(), row["password_hash"].encode()):
            return None
        return user_id

    def exists(self, user_id: str) -> bool:
        conn = self._get_conn()
        return (
            conn.execute(
                "SELECT 1 FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            is not None
        )


# ── JWT helpers ───────────────────────────────────────────────────────────────

def create_token(user_id: str) -> str:
    settings = get_settings()
    expiry = datetime.now(UTC) + timedelta(hours=settings.jwt_expire_hours)
    payload = {"sub": user_id, "exp": expiry}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm="HS256")


def decode_token(token: str) -> str | None:
    """Return user_id from a valid token, or None if invalid/expired."""
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=["HS256"])
        return payload.get("sub")
    except jwt.PyJWTError:
        return None
