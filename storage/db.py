"""SQLite persistence for BhashaSetu conversations and per-message history logs."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH
from core.schemas import PipelineOutput, SendResult

logger = logging.getLogger(__name__)

_CREATE_CONVERSATIONS_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    owner_language TEXT NOT NULL DEFAULT 'en',
    detected_lang TEXT NOT NULL DEFAULT '',
    first_message TEXT NOT NULL DEFAULT ''
)
"""

_CREATE_MESSAGES_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    direction TEXT NOT NULL,
    original_text TEXT NOT NULL,
    detected_lang TEXT,
    confidence REAL,
    owner_view TEXT,
    intent TEXT,
    sentiment TEXT,
    urgency TEXT,
    chosen_reply TEXT,
    sent_text TEXT,
    latency_ms REAL,
    payload_json TEXT,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
)
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class ChatStorage:
    """SQLite storage manager using parameterized queries and context-managed connections."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._schema_ready = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_schema(self) -> None:
        """Create tables and migrate optional columns lazily on first use."""
        if self._schema_ready:
            return
        with self._connect() as conn:
            conn.execute(_CREATE_CONVERSATIONS_SQL)
            conn.execute(_CREATE_MESSAGES_SQL)
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "payload_json" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN payload_json TEXT")
        self._schema_ready = True

    def save_inbound(self, conversation_id: str, output: PipelineOutput) -> int:
        """Persist an analyzed inbound customer message and return its row id."""
        self.ensure_schema()
        now = _utc_now_iso()
        lang_label = output.detection.mixed_label or output.detection.language
        payload_json = output.model_dump_json()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, created_at, updated_at, owner_language, detected_lang, first_message
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    owner_language = excluded.owner_language
                """,
                (
                    conversation_id,
                    now,
                    now,
                    output.owner_language,
                    lang_label,
                    output.original_text,
                ),
            )
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, timestamp, direction, original_text,
                    detected_lang, confidence, owner_view, intent, sentiment,
                    urgency, chosen_reply, sent_text, latency_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    now,
                    "inbound",
                    output.original_text,
                    lang_label,
                    output.detection.confidence,
                    output.owner_text,
                    output.intent,
                    output.sentiment,
                    output.urgency,
                    None,
                    None,
                    output.timings.total_ms,
                    payload_json,
                ),
            )
            return int(cursor.lastrowid or 0)

    def save_outbound(
        self,
        conversation_id: str,
        result: SendResult,
        chosen_reply: str | None = None,
    ) -> bool:
        """Persist a sent owner reply once per inbound message (idempotent on duplicate clicks)."""
        self.ensure_schema()
        now = _utc_now_iso()
        payload_json = result.model_dump_json()

        with self._connect() as conn:
            latest = conn.execute(
                """
                SELECT id, direction
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            if latest is not None and latest["direction"] == "outbound":
                logger.debug(
                    "Skipping duplicate outbound save for conversation %s.",
                    conversation_id,
                )
                return False

            conn.execute(
                """
                INSERT INTO conversations (
                    id, created_at, updated_at, owner_language, detected_lang, first_message
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    owner_language = excluded.owner_language
                """,
                (
                    conversation_id,
                    now,
                    now,
                    result.owner_language,
                    result.customer_language,
                    result.owner_text,
                ),
            )
            conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, timestamp, direction, original_text,
                    detected_lang, confidence, owner_view, intent, sentiment,
                    urgency, chosen_reply, sent_text, latency_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    now,
                    "outbound",
                    result.owner_text,
                    result.customer_language,
                    None,
                    result.owner_text,
                    None,
                    None,
                    None,
                    chosen_reply if chosen_reply is not None else result.owner_text,
                    result.customer_text,
                    result.latency_ms,
                    payload_json,
                ),
            )
            return True

    def get_recent_conversations(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent conversations (time, language, first message)."""
        self.ensure_schema()
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.created_at,
                    c.updated_at,
                    c.owner_language,
                    c.detected_lang,
                    c.first_message,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, COALESCE(MAX(m.id), c.rowid) DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_recent_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent analyzed customer messages newest-first for clickable History UI."""
        self.ensure_schema()
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.id AS message_id,
                    m.conversation_id,
                    m.timestamp,
                    m.original_text,
                    m.detected_lang,
                    m.intent,
                    CASE WHEN m.payload_json IS NOT NULL THEN 1 ELSE 0 END AS has_payload,
                    EXISTS (
                        SELECT 1
                        FROM messages out_m
                        WHERE out_m.conversation_id = m.conversation_id
                          AND out_m.direction = 'outbound'
                          AND out_m.id > m.id
                          AND NOT EXISTS (
                              SELECT 1
                              FROM messages next_in
                              WHERE next_in.conversation_id = m.conversation_id
                                AND next_in.direction = 'inbound'
                                AND next_in.id > m.id
                                AND next_in.id < out_m.id
                          )
                    ) AS is_sent
                FROM messages m
                WHERE m.direction = 'inbound'
                ORDER BY m.timestamp DESC, m.id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def load_history_entry(
        self,
        message_id: int,
    ) -> tuple[PipelineOutput | None, SendResult | None, str | None]:
        """Load the stored PipelineOutput and any linked SendResult for one inbound row."""
        self.ensure_schema()
        with self._connect() as conn:
            inbound = conn.execute(
                """
                SELECT *
                FROM messages
                WHERE id = ? AND direction = 'inbound'
                """,
                (message_id,),
            ).fetchone()
            if inbound is None or not inbound["payload_json"]:
                return None, None, None

            outbound = conn.execute(
                """
                SELECT *
                FROM messages out_m
                WHERE out_m.conversation_id = ?
                  AND out_m.direction = 'outbound'
                  AND out_m.id > ?
                  AND NOT EXISTS (
                      SELECT 1
                      FROM messages next_in
                      WHERE next_in.conversation_id = ?
                        AND next_in.direction = 'inbound'
                        AND next_in.id > ?
                        AND next_in.id < out_m.id
                  )
                ORDER BY out_m.id ASC
                LIMIT 1
                """,
                (
                    inbound["conversation_id"],
                    message_id,
                    inbound["conversation_id"],
                    message_id,
                ),
            ).fetchone()

        output = PipelineOutput.model_validate_json(inbound["payload_json"])
        send_res: SendResult | None = None
        chosen_reply: str | None = None
        if outbound is not None:
            chosen_reply = outbound["chosen_reply"]
            if outbound["payload_json"]:
                send_res = SendResult.model_validate_json(outbound["payload_json"])
            else:
                send_res = SendResult(
                    owner_language=output.owner_language,
                    customer_language=(outbound["detected_lang"] or output.detection.language),
                    owner_text=outbound["owner_view"] or outbound["original_text"],
                    english_text=outbound["owner_view"] or outbound["original_text"],
                    customer_text=outbound["sent_text"] or "",
                    latency_ms=float(outbound["latency_ms"] or 0.0),
                )
        return output, send_res, chosen_reply

    def get_conversation_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return all persisted messages for a single conversation in chronological order."""
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def clear_history(self) -> None:
        """Delete all stored conversations and messages."""
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM conversations")
