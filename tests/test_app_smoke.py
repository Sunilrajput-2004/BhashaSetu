"""Smoke test verifying Streamlit app wiring, Owner notes, Mixed UI, Send lock, and History reload."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.llm
import core.translate
import storage.db
from config import PROJECT_ROOT, LanguageCode
from tests.conftest import FakeTranslator, SpyLLMClient


def test_app_smoke_general_mode_history_and_send_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    st.cache_resource.clear()
    db_file = tmp_path / "ui_smoke.db"

    def mock_translate(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en":
            return "Will you come to the meeting tomorrow?"
        if src == "hi" and tgt == "en":
            return "Please help, my laptop is not turning on."
        if tgt == "mr":
            return f"MR: {text}"
        return f"[{src}->{tgt}] {text}"

    monkeypatch.setattr(
        core.translate,
        "NLLBTranslator",
        lambda *args, **kwargs: FakeTranslator(fn=mock_translate),
    )
    monkeypatch.setattr(core.llm, "OllamaLLMClient", SpyLLMClient)
    original_storage = storage.db.ChatStorage
    monkeypatch.setattr(
        storage.db,
        "ChatStorage",
        lambda *args, **kwargs: original_storage(db_path=db_file),
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Sidebar must show general-purpose labels with signature and My notes empty by default.
    assert any(h.value == "My settings" for h in at.sidebar.subheader)
    assert at.sidebar.segmented_control(key="owner_language_widget").label == "I read messages in"
    sig_input = at.sidebar.text_input(key="owner_name")
    assert sig_input.label == "My signature (optional)"
    assert sig_input.value == ""
    notes_area = at.sidebar.text_area(key="faq_text")
    assert notes_area.label == "My notes"
    assert notes_area.value == ""
    assert at.segmented_control(key="sim_customer_lang_widget").label == "Sender's language"

    # Analyze first message (Meetup sample -> Marathi).
    at.button(key="sample_0_Meetup").click().run()
    next(b for b in at.button if b.label == "Analyze message").click().run()
    assert not at.exception
    assert at.session_state["current_output"] is not None
    assert at.session_state["reply_language"] == "mr"
    assert "— Owner" not in at.session_state["draft_reply_text"]

    # Switching tone button ("Use Formal") updates draft cleanly.
    at.button(key="use_tone_Formal").click().run()
    assert at.session_state["selected_suggestion_tone"] == "Formal"
    assert "confirm soon" in at.session_state["draft_reply_text"]

    # Sidebar tone change ("Short") updates draft immediately.
    at.sidebar.segmented_control(key="preferred_tone_widget").set_value("Short").run()
    assert at.session_state["selected_suggestion_tone"] == "Short"
    assert "tomorrow's schedule" in at.session_state["draft_reply_text"]

    # Manual editing persists across Reply-in toggle without overwriting user text.
    rev = at.session_state["draft_revision"]
    at.text_area(key=f"draft_reply_editor_{rev}").set_value("Confirmed, let us meet at 5 PM!").run()
    at.segmented_control(key="reply_language_widget").set_value("hi").run()
    assert at.session_state["draft_reply_text"] == "Confirmed, let us meet at 5 PM!"
    at.segmented_control(key="reply_language_widget").set_value("mr").run()
    assert at.session_state["draft_reply_text"] == "Confirmed, let us meet at 5 PM!"

    # Send reply once -> Send button becomes disabled ("Reply sent").
    send_btn = next(b for b in at.button if b.label == "Send in Marathi")
    send_btn.click().run()
    assert not at.exception
    assert at.session_state["last_send_result"] is not None
    sent_btn = next(b for b in at.button if b.label == "Reply sent")
    assert sent_btn.disabled is True

    # Analyze second message (Mixed English + Marathi) -> draft MUST NOT stay stale from message 1.
    at.button(key="sample_1_Mixed").click().run()
    next(b for b in at.button if b.label == "Analyze message").click().run()
    assert not at.exception
    assert at.session_state["current_output"].detection.is_mixed is True
    assert at.session_state["reply_language"] == "mr"
    assert "5 PM!" not in at.session_state["draft_reply_text"]
    mixed_send_btn = next(b for b in at.button if b.label == "Send in Marathi")
    mixed_send_btn.click().run()
    assert not at.exception
    assert at.session_state["last_send_result"].customer_language == "mr"
    assert at.session_state["last_send_result"].customer_text.startswith("MR: ")

    # Analyze Romanized message -> Reply-in defaults to English and draft resets cleanly.
    at.button(key="sample_1_Romanized").click().run()
    next(b for b in at.button if b.label == "Analyze message").click().run()
    assert not at.exception
    assert at.session_state["reply_language"] == "en"
    assert any("Translation confidence: Approximate (" in m.value for m in at.markdown)

    # Analyze third message (Laptop help -> Hindi) without clicking Reset chat.
    at.button(key="sample_0_Laptop help").click().run()
    next(b for b in at.button if b.label == "Analyze message").click().run()
    assert not at.exception
    assert at.session_state["reply_language"] == "hi"
    # Manual edit before History reload to verify History replaces draft cleanly.
    rev_hi = at.session_state["draft_revision"]
    at.text_area(key=f"draft_reply_editor_{rev_hi}").set_value("Temporary custom laptop draft").run()

    db_reader = original_storage(db_path=db_file)
    history = db_reader.get_recent_history(limit=10)
    assert len(history) == 4
    assert history[0]["detected_lang"] == "hi"
    assert history[-1]["detected_lang"] == "mr"
    assert history[-1]["is_sent"] == 1
    assert history[0]["is_sent"] == 0

    # Clicking the oldest (sent) history entry reloads its Marathi insights & exact sent draft.
    older_id = history[-1]["message_id"]
    hist_btn = next(b for b in at.sidebar.button if b.key == f"history_entry_{older_id}")
    hist_btn.click().run()
    assert not at.exception
    assert at.session_state["current_output"].detection.language == "mr"
    assert at.session_state["last_send_result"] is not None
    assert at.session_state["draft_reply_text"] == "Confirmed, let us meet at 5 PM!"
    assert "Temporary custom laptop draft" not in at.session_state["draft_reply_text"]
    assert next(b for b in at.button if b.label == "Reply sent").disabled is True

    # Clear history empties DB cleanly.
    clear_btn = next(b for b in at.sidebar.button if b.label == "Clear history")
    clear_btn.click().run()
    assert not at.exception
    assert db_reader.get_recent_history(limit=10) == []

    # Verify standalone Translate tab runs cleanly via translate_input_text & run_direct_translate.
    at.text_area(key="translate_input_text").set_value("तुम्ही कसे आहात?").run()
    next(b for b in at.button if b.label == "Translate").click().run()
    assert not at.exception
    assert at.session_state["direct_translation_result"] is not None
    assert at.session_state["direct_translation_result"].translated_text != ""

    st.cache_resource.clear()
