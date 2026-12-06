"""Unit tests for SQLite persistence layer, history reload, and double-send prevention."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from core.schemas import (
    DetectionResult,
    PipelineOutput,
    ReplySuggestion,
    SendResult,
    StageTimings,
)
from storage.db import ChatStorage


def _make_sample_output(
    text: str = "तुम्ही उद्या मीटिंगला येऊ शकाल का?",
    lang: str = "mr",
) -> PipelineOutput:
    return PipelineOutput(
        original_text=text,
        detection=DetectionResult(
            language=lang,  # type: ignore[arg-type]
            language_name="Marathi" if lang == "mr" else "Hindi",
            confidence=0.94,
            is_short_message=False,
            is_romanized=False,
            method="devanagari_marker",
        ),
        english_text="Will you be able to come to the meeting tomorrow?",
        owner_text="Will you be able to come to the meeting tomorrow?",
        owner_language="en",
        owner_name="Aarav Deshmukh",
        intent="meeting_request",
        sentiment="neutral",
        urgency="medium",
        suggestions=[
            ReplySuggestion(tone="Formal", english_text="I will confirm soon. — Aarav", owner_text="I will confirm soon. — Aarav"),
            ReplySuggestion(tone="Friendly", english_text="I will check and let you know! — Aarav", owner_text="I will check and let you know! — Aarav"),
            ReplySuggestion(tone="Short", english_text="Checking tomorrow's schedule. — Aarav", owner_text="Checking tomorrow's schedule. — Aarav"),
        ],
        timings=StageTimings(detect_ms=4.2, translate_to_en_ms=320.0, llm_ms=1200.0, total_ms=1524.2),
    )


def _make_sample_send() -> SendResult:
    return SendResult(
        owner_language="en",
        customer_language="mr",
        owner_text="I will check tomorrow's schedule and confirm. — Aarav",
        english_text="I will check tomorrow's schedule and confirm. — Aarav",
        customer_text="मी उद्याचे वेळापत्रक तपासून कळवतो. — Aarav",
        latency_ms=280.5,
    )


def test_lazy_schema_creation_and_round_trip(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "chat.db"
    storage = ChatStorage(db_path=db_file)
    output = _make_sample_output()
    send_res = _make_sample_send()

    msg_id = storage.save_inbound("conv-1", output)
    assert msg_id > 0
    saved_first = storage.save_outbound("conv-1", send_res, chosen_reply="Friendly")
    assert saved_first is True

    # Double-clicking Send must NOT insert a duplicate outbound message.
    saved_second = storage.save_outbound("conv-1", send_res, chosen_reply="Friendly")
    assert saved_second is False

    msgs = storage.get_conversation_messages("conv-1")
    assert len(msgs) == 2
    assert msgs[0]["direction"] == "inbound"
    assert msgs[0]["intent"] == "meeting_request"
    assert msgs[1]["direction"] == "outbound"
    assert msgs[1]["chosen_reply"] == "Friendly"

    loaded_out, loaded_send, loaded_tone = storage.load_history_entry(msg_id)
    assert loaded_out is not None
    assert loaded_out.intent == "meeting_request"
    assert len(loaded_out.suggestions) == 3
    assert loaded_send is not None
    assert loaded_send.customer_text == send_res.customer_text
    assert loaded_tone == "Friendly"


def test_each_analyzed_message_is_listed_newest_first(tmp_storage: ChatStorage) -> None:
    for idx in range(5):
        tmp_storage.save_inbound(
            f"entry-{idx}",
            _make_sample_output(text=f"Customer message number {idx}"),
        )

    history = tmp_storage.get_recent_history(limit=10)
    assert len(history) == 5
    assert history[0]["conversation_id"] == "entry-4"
    assert history[-1]["conversation_id"] == "entry-0"

    # Even if two inbound messages share a conversation_id, both appear as distinct entries.
    tmp_storage.save_inbound("shared-conv", _make_sample_output(text="Follow up question"))
    history_after = tmp_storage.get_recent_history(limit=10)
    assert len(history_after) == 6
    assert history_after[0]["original_text"] == "Follow up question"

    tmp_storage.clear_history()
    assert tmp_storage.get_recent_history(limit=10) == []


def test_parameterized_queries_survive_sql_injection_payload(tmp_path: Path) -> None:
    db_file = tmp_path / "safe.db"
    storage = ChatStorage(db_path=db_file)
    malicious = "hello'); DROP TABLE messages; --"
    storage.save_inbound("conv-'; DROP TABLE conversations; --", _make_sample_output(text=malicious))

    convs = storage.get_recent_conversations(limit=5)
    assert len(convs) == 1
    assert convs[0]["first_message"] == malicious

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"conversations", "messages"}.issubset(tables)
