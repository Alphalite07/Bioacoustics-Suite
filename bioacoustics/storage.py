"""Lightweight SQLite persistence for recent analysis runs across suite modules."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

DEFAULT_DB_PATH = os.path.join("runs", "suite_history.db")
_DB_LOCK = threading.Lock()


def _connect(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS job_history (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def record_job_history(
    job_id: str,
    kind: str,
    title: str,
    summary: dict[str, Any],
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Persist a compact job summary row to SQLite."""
    now = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO job_history (id, kind, title, summary_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (job_id, kind, title, json.dumps(summary), now),
            )
            conn.commit()


def list_job_history(limit: int = 25, db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return most recent analysis runs."""
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT id, kind, title, summary_json, created_at FROM job_history ORDER BY created_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
    out: list[dict[str, Any]] = []
    for jid, kind, title, sjson, created in rows:
        try:
            summary = json.loads(sjson)
        except json.JSONDecodeError:
            summary = {}
        out.append(
            {
                "id": jid,
                "kind": kind,
                "title": title,
                "summary": summary,
                "created_at": created,
            }
        )
    return out
