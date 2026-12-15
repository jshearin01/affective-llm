"""SQLite-backed persistent session store for Affective Model Runner.

Persists per-session emotional state (12D e_t, h_trigger, Delta-rule fast_mem F_t,
self_telemetry), conversation history, and turn counts across runner restarts — keeping
affective state strictly outside the user's text prompt window.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class SessionRecord:
    session_id: str
    engine: str
    state_payload: Dict[str, Any]
    history: List[Dict[str, str]]
    last_telemetry: Dict[str, Any]
    turn_count: int
    updated_at: float


class AffectiveSessionStore:
    """Thread-safe SQLite session store for multi-user persistent emotional state."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS affective_sessions (
                    session_id TEXT PRIMARY KEY,
                    engine TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )

    def get(self, session_id: str) -> Optional[SessionRecord]:
        cur = self._conn.execute(
            "SELECT session_id, engine, state_json, history_json, telemetry_json, turn_count, updated_at "
            "FROM affective_sessions WHERE session_id = ?",
            (session_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return SessionRecord(
            session_id=row[0],
            engine=row[1],
            state_payload=json.loads(row[2]),
            history=json.loads(row[3]),
            last_telemetry=json.loads(row[4]),
            turn_count=int(row[5]),
            updated_at=float(row[6]),
        )

    def save(self, rec: SessionRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO affective_sessions
                    (session_id, engine, state_json, history_json, telemetry_json, turn_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    engine = excluded.engine,
                    state_json = excluded.state_json,
                    history_json = excluded.history_json,
                    telemetry_json = excluded.telemetry_json,
                    turn_count = excluded.turn_count,
                    updated_at = excluded.updated_at
                """,
                (
                    rec.session_id,
                    rec.engine,
                    json.dumps(rec.state_payload),
                    json.dumps(rec.history),
                    json.dumps(rec.last_telemetry),
                    rec.turn_count,
                    time.time(),
                ),
            )

    def delete(self, session_id: str) -> bool:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM affective_sessions WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount > 0

    def list_sessions(self) -> List[Dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT session_id, engine, telemetry_json, turn_count, updated_at "
            "FROM affective_sessions ORDER BY updated_at DESC"
        )
        out: List[Dict[str, Any]] = []
        for sid, eng, tel_json, turns, ts in cur.fetchall():
            tel = json.loads(tel_json)
            out.append({
                "session_id": sid,
                "engine": eng,
                "turn_count": int(turns),
                "region": tel.get("state", {}).get("region", "neutral"),
                "updated_at": float(ts),
            })
        return out

    def close(self) -> None:
        self._conn.close()
