"""Streamlit UI for BhashaSetu — pure presentation layer delegating all logic to core/."""

from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as components

from config import (
    DEFAULT_OWNER_LANGUAGE,
    DEFAULT_OWNER_NAME,
    DEFAULT_REPLY_TONE,
    LANG_CODE_TO_NAME,
    LANGUAGE_CODES,
    OLLAMA_MODEL_NAME,
    OWNER_NOTES_PLACEHOLDER,
    REPLY_TONE_OPTIONS,
    LanguageCode,
    ToneLabel,
    format_language_label,
)
from core.detect import LanguageDetector
from core.llm import OllamaLLMClient
from core.pipeline import BhashaSetuPipeline, default_reply_language
from core.schemas import (
    ConversationTurn,
    DetectionResult,
    DirectTranslationResult,
    InboundPrepared,
    PipelineOutput,
    SendResult,
)
from core.translate import NLLBTranslator
from storage.db import ChatStorage
from ui.components import (
    ChipVariant,
    chat_bubble,
    chip,
    latency_bars,
    original_vs_english_card,
    page_header,
    sidebar_brand,
    stat_tile,
    warning_banner,
)
from ui.styles import inject_styles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="BhashaSetu — AI Multilingual Communication Assistant",
    page_icon=":material/translate:",
    layout="wide",
    initial_sidebar_state="expanded",
)

_LANG_SEGMENT_LABELS: dict[LanguageCode, str] = {
    "en": "English",
    "hi": "हिंदी",
    "mr": "मराठी",
}
_SOURCE_SEGMENT_LABELS: dict[str, str] = {
    "auto": "Auto",
    "en": "English",
    "hi": "हिंदी",
    "mr": "मराठी",
}

_QUICK_SAMPLE_ROWS: tuple[tuple[tuple[str, LanguageCode, str], ...], ...] = (
    (
        ("Meetup", "mr", "तुम्ही उद्या मीटिंगला येऊ शकाल का?"),
        ("Laptop help", "hi", "मुझे आपकी मदद चाहिए, मेरा लैपटॉप चालू नहीं हो रहा।"),
        ("Reschedule", "en", "Can we reschedule our call to Friday?"),
    ),
    (
        ("Mixed", "mr", "Hi, मला उद्या भेटायचं आहे. Are you free in the evening?"),
        ("Thanks", "mr", "वेळेवर मदत केल्याबद्दल मनापासून धन्यवाद!"),
        ("Romanized", "mr", "tumhi kasa aahat"),
    ),
)


@st.cache_resource(
    show_spinner="Loading language detection, NLLB-200 translator, and optional local LLM..."
)
def load_pipeline() -> BhashaSetuPipeline:
    """Initialize and cache heavy NLP models once across reruns."""
    detector = LanguageDetector()
    translator = NLLBTranslator()
    llm_client = OllamaLLMClient()
    llm_client.warm_up()
    storage: ChatStorage | None = None
    try:
        storage = ChatStorage()
        storage.ensure_schema()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to initialize SQLite chat storage: %s", exc)
        storage = None
    return BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm_client,
        storage=storage,
    )


def _init_session_state() -> None:
    st.session_state.setdefault("owner_language", DEFAULT_OWNER_LANGUAGE)
    st.session_state.setdefault("owner_language_widget", DEFAULT_OWNER_LANGUAGE)
    st.session_state.setdefault("preferred_tone", DEFAULT_REPLY_TONE)
    st.session_state.setdefault("preferred_tone_widget", DEFAULT_REPLY_TONE)
    st.session_state.setdefault("owner_name", DEFAULT_OWNER_NAME)
    st.session_state.setdefault("faq_text", "")
    st.session_state.setdefault("sim_customer_lang", "mr")
    st.session_state.setdefault("sim_customer_lang_widget", "mr")
    st.session_state.setdefault("reply_language", DEFAULT_OWNER_LANGUAGE)
    st.session_state.setdefault("reply_language_widget", DEFAULT_OWNER_LANGUAGE)
    st.session_state.setdefault("customer_input_box", "")
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("conversation_memory", [])
    st.session_state.setdefault("current_output", None)
    st.session_state.setdefault("draft_reply_text", "")
    st.session_state.setdefault("draft_base_text", "")
    st.session_state.setdefault("draft_is_custom", False)
    st.session_state.setdefault("draft_revision", 0)
    st.session_state.setdefault("selected_suggestion_tone", None)
    st.session_state.setdefault("last_send_result", None)
    st.session_state.setdefault("conversation_id", str(uuid4()))

    st.session_state.setdefault("translate_source_lang", "auto")
    st.session_state.setdefault("translate_source_lang_widget", "auto")
    st.session_state.setdefault("translate_target_lang", "en")
    st.session_state.setdefault("translate_target_lang_widget", "en")
    st.session_state.setdefault("translate_input_text", "")
    st.session_state.setdefault("direct_translation_result", None)


def _guard_segmented_value(widget_key: str, state_key: str) -> None:
    """Keep segmented controls from unselecting when the active pill is clicked."""
    if st.session_state[widget_key] is None:
        st.session_state[widget_key] = st.session_state[state_key]
    else:
        st.session_state[state_key] = st.session_state[widget_key]


def _set_programmatic_draft(text: str) -> None:
    """Replace the reply draft via versioned widget key so no stale draft can linger."""
    st.session_state.draft_reply_text = text
    st.session_state.draft_base_text = text
    st.session_state.draft_is_custom = False
    st.session_state.draft_revision = int(st.session_state.get("draft_revision", 0)) + 1


def _sync_manual_draft_from_widget(editor_key: str) -> None:
    """Mirror manual edits into session state and preserve them across secondary controls."""
    edited = str(st.session_state.get(editor_key, ""))
    st.session_state.draft_reply_text = edited
    base = str(st.session_state.get("draft_base_text", ""))
    st.session_state.draft_is_custom = edited.strip() != base.strip()


def _on_preferred_tone_change() -> None:
    """Sync Default reply tone changes immediately to the highlighted card and draft box."""
    _guard_segmented_value("preferred_tone_widget", "preferred_tone")
    new_tone: ToneLabel = st.session_state.preferred_tone
    current: PipelineOutput | None = st.session_state.get("current_output")
    if current is not None and st.session_state.get("last_send_result") is None:
        st.session_state.selected_suggestion_tone = new_tone
        _set_programmatic_draft(_find_suggestion_by_tone(current, new_tone))


def _select_suggestion(tone: ToneLabel, owner_text: str) -> None:
    st.session_state.selected_suggestion_tone = tone
    _set_programmatic_draft(owner_text)


def _fill_sample_message(text: str, lang_code: LanguageCode) -> None:
    st.session_state.customer_input_box = text
    st.session_state.sim_customer_lang = lang_code
    st.session_state.sim_customer_lang_widget = lang_code


def _reset_conversation() -> None:
    st.session_state.chat_messages = []
    st.session_state.conversation_memory = []
    st.session_state.current_output = None
    _set_programmatic_draft("")
    st.session_state.selected_suggestion_tone = None
    st.session_state.last_send_result = None
    st.session_state.conversation_id = str(uuid4())


def _format_history_timestamp(iso_ts: str | None) -> str:
    """Format an ISO-8601 timestamp into a compact local display string."""
    if not iso_ts:
        return "Unknown"
    try:
        return datetime.fromisoformat(iso_ts).astimezone().strftime("%d %b %H:%M")
    except ValueError:
        return iso_ts[:16]


def _format_history_lang(lang_value: str | None) -> str:
    code_or_label = (lang_value or "").strip()
    if code_or_label in LANG_CODE_TO_NAME:
        return LANG_CODE_TO_NAME[code_or_label]  # type: ignore[index]
    return code_or_label or "Unknown"


def _load_history_entry_into_state(
    storage: ChatStorage,
    pipeline: BhashaSetuPipeline,
    message_id: int,
    conversation_id: str,
    owner_language: LanguageCode,
    preferred_tone: ToneLabel,
) -> bool:
    """Restore a saved History entry's insights, suggestions, and send status."""
    output, send_res, chosen_reply = storage.load_history_entry(message_id)
    if output is None:
        return False

    if output.owner_language != owner_language:
        output = pipeline.retranslate_for_owner_language(output, owner_language)

    selected_tone: ToneLabel = (
        chosen_reply
        if chosen_reply in REPLY_TONE_OPTIONS
        else preferred_tone
    )  # type: ignore[assignment]

    st.session_state.conversation_id = conversation_id
    st.session_state.current_output = output
    st.session_state.selected_suggestion_tone = selected_tone
    st.session_state.last_send_result = send_res

    if send_res is not None:
        _set_programmatic_draft(send_res.owner_text)
        target_lang: LanguageCode = send_res.customer_language
    else:
        _set_programmatic_draft(_find_suggestion_by_tone(output, selected_tone))
        target_lang = default_reply_language(output)

    st.session_state.reply_language = target_lang
    st.session_state.reply_language_widget = target_lang

    restored_chat = [
        {
            "role": "customer",
            "customer_text": output.original_text,
            "customer_lang": output.detection.language,
            "english_text": output.english_text,
            "owner_text": output.owner_text,
        }
    ]
    if send_res is not None:
        restored_chat.append(
            {
                "role": "owner",
                "customer_text": send_res.customer_text,
                "customer_lang": send_res.customer_language,
                "english_text": send_res.english_text,
                "owner_text": send_res.owner_text,
            }
        )
    st.session_state.chat_messages = restored_chat
    st.session_state.conversation_memory = [
        ConversationTurn(
            role="customer",
            original_text=output.original_text,
            language=output.detection.language,
            english_text=output.english_text,
            owner_text=output.owner_text,
        )
    ]
    return True


def _sync_live_owner_language(
    pipeline: BhashaSetuPipeline,
    new_owner_language: LanguageCode,
) -> None:
    """Re-translate active insights and suggestion cards live when owner switches language."""
    current: PipelineOutput | None = st.session_state.current_output
    if current is None or current.owner_language == new_owner_language:
        return

    updated = pipeline.retranslate_for_owner_language(current, new_owner_language)
    st.session_state.current_output = updated

    if st.session_state.last_send_result is None and not st.session_state.get("draft_is_custom", False):
        active_tone: ToneLabel | None = st.session_state.selected_suggestion_tone
        if active_tone is not None:
            matching = next(
                (item for item in updated.suggestions if item.tone == active_tone),
                None,
            )
            if matching is not None:
                _set_programmatic_draft(matching.owner_text)


def _find_suggestion_by_tone(
    output: PipelineOutput,
    tone: ToneLabel,
) -> str:
    for item in output.suggestions:
        if item.tone == tone:
            return item.owner_text
    return output.suggestions[0].owner_text


def _sentiment_variant(sentiment: str) -> ChipVariant:
    if sentiment == "positive":
        return "green"
    if sentiment == "negative":
        return "red"
    return "neutral"


def _urgency_variant(urgency: str) -> ChipVariant:
    if urgency == "high":
        return "red"
    if urgency == "medium":
        return "saffron"
    return "muted"


def _quality_variant(confidence: str) -> ChipVariant:
    if confidence == "High":
        return "green"
    if confidence == "Medium":
        return "amber"
    return "red"


def _render_stage1_insights(
    detection: DetectionResult,
    original_text: str,
    owner_language: LanguageCode,
    owner_text: str,
    english_text: str,
    warnings: list[str],
    converted_text: str | None = None,
    converted_note: str | None = None,
    translation_confidence: str = "High",
    back_translation_chrf: float | None = None,
) -> None:
    """Render warnings, Language/Confidence tiles, quality badge, and owner-first translation card."""
    banner = warning_banner(warnings)
    if banner:
        st.markdown(banner, unsafe_allow_html=True)

    if detection.is_mixed and detection.mixed_label:
        lang_value = detection.mixed_label
        lang_sublabel = f"Dominant: {detection.language_name} · {detection.method}"
        compare_lang_label = detection.mixed_label
        tile_lang_code: str | None = None
    else:
        lang_value = _LANG_SEGMENT_LABELS[detection.language]
        lang_sublabel = f"{detection.language_name} · {detection.method}"
        compare_lang_label = detection.language_name
        tile_lang_code = detection.language

    script_note = (
        converted_note
        if converted_text and converted_note
        else ("Romanized script" if detection.is_romanized else "Native script")
    )
    tiles_html = (
        '<div class="bs-stat-grid">'
        + stat_tile(
            "Language",
            lang_value,
            sublabel=lang_sublabel,
            language_code=tile_lang_code,
        )
        + stat_tile(
            "Confidence",
            f"{detection.confidence:.0%}",
            sublabel=script_note,
        )
        + "</div>"
    )
    st.markdown(tiles_html, unsafe_allow_html=True)

    effective_conf = (
        "Medium"
        if detection.is_romanized and translation_confidence == "High"
        else translation_confidence
    )
    if detection.is_romanized:
        quality_label = f"Translation confidence: Approximate ({effective_conf})"
    else:
        quality_label = f"Translation confidence: {effective_conf}"
    if back_translation_chrf is not None:
        quality_label = f"{quality_label} (chrF {back_translation_chrf:.0f})"
    quality_tooltip = (
        "Heuristic round-trip chrF surface similarity score (not a calibrated probability). "
        "Romanized translations are always marked Approximate."
    )
    st.markdown(
        f'<div class="bs-chip-row">{chip(quality_label, variant=_quality_variant(effective_conf), title=quality_tooltip)}</div>',
        unsafe_allow_html=True,
    )

    compare_html = original_vs_english_card(
        original_text=original_text,
        original_lang_label=compare_lang_label,
        original_lang_code=detection.language,
        english_text=english_text,
        owner_text=owner_text,
        owner_lang_label=format_language_label(owner_language),
        owner_lang_code=owner_language,
        converted_text=converted_text,
        converted_note=converted_note,
    )
    st.markdown(compare_html, unsafe_allow_html=True)


def _render_copy_button(text_to_copy: str) -> None:
    """Render a theme-matched clipboard copy button for the Translate tab."""
    payload_js = json.dumps(text_to_copy)
    copy_html = f"""
    <div style="margin:0;padding:0;">
      <button id="bs-copy-btn" type="button" style="
        width:100%;
        height:44px;
        border-radius:12px;
        border:1px solid #E4E0D8;
        background:#FFFFFF;
        color:#172033;
        font-family:'Inter', sans-serif;
        font-size:14px;
        font-weight:500;
        cursor:pointer;
        transition:background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
      ">Copy translation</button>
    </div>
    <script>
      (function() {{
        const btn = document.getElementById("bs-copy-btn");
        const txt = {payload_js};
        function markCopied() {{
          btn.textContent = "Copied to clipboard";
          btn.style.borderColor = "#0E6B6B";
          btn.style.color = "#0E6B6B";
          setTimeout(() => {{
            btn.textContent = "Copy translation";
            btn.style.borderColor = "#E4E0D8";
            btn.style.color = "#172033";
          }}, 1800);
        }}
        btn.addEventListener("mouseover", () => {{
          btn.style.borderColor = "#0E6B6B";
          btn.style.color = "#0E6B6B";
          btn.style.background = "#F4F2EE";
        }});
        btn.addEventListener("mouseout", () => {{
          btn.style.borderColor = "#E4E0D8";
          btn.style.color = "#172033";
          btn.style.background = "#FFFFFF";
        }});
        btn.addEventListener("click", () => {{
          if (navigator.clipboard && navigator.clipboard.writeText) {{
            navigator.clipboard.writeText(txt).then(markCopied).catch(() => {{
              const ta = document.createElement("textarea");
              ta.value = txt;
              document.body.appendChild(ta);
              ta.select();
              document.execCommand("copy");
              document.body.removeChild(ta);
              markCopied();
            }});
          }} else {{
            const ta = document.createElement("textarea");
            ta.value = txt;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
            markCopied();
          }}
        }});
      }})();
    </script>
    """
    components.html(copy_html, height=52)


def _render_chat_tab(
    pipeline: BhashaSetuPipeline,
    owner_language: LanguageCode,
    preferred_tone: ToneLabel,
    owner_name: str,
    faq_text: str,
) -> None:
    """Render the 3-column conversation desk showing owner translation before AI replies."""
    left_col, mid_col, right_col = st.columns([1.0, 1.0, 1.05], gap="medium")
    pending_prepared: InboundPrepared | None = None

    with left_col:
        with st.container(border=True, key="col_customer"):
            st.markdown('<div class="bs-col-title">Incoming message</div>', unsafe_allow_html=True)

            st.segmented_control(
                "Sender's language",
                options=list(LANGUAGE_CODES),
                format_func=lambda code: _LANG_SEGMENT_LABELS[code],
                key="sim_customer_lang_widget",
                selection_mode="single",
                on_change=_guard_segmented_value,
                args=("sim_customer_lang_widget", "sim_customer_lang"),
                width="stretch",
            )

            st.markdown('<div class="bs-section-label">Quick samples</div>', unsafe_allow_html=True)
            for row_idx, sample_row in enumerate(_QUICK_SAMPLE_ROWS):
                sample_cols = st.columns(3, gap="small")
                for col, (label, sample_lang, sample_text) in zip(
                    sample_cols, sample_row, strict=True
                ):
                    with col:
                        st.button(
                            label,
                            key=f"sample_{row_idx}_{label}",
                            on_click=_fill_sample_message,
                            args=(sample_text, sample_lang),
                            width="stretch",
                        )

            st.markdown('<div class="bs-section-label">Conversation</div>', unsafe_allow_html=True)
            if not st.session_state.chat_messages:
                st.markdown(
                    '<div class="bs-empty-state">No messages yet. Pick a sample above or type below.</div>',
                    unsafe_allow_html=True,
                )
            else:
                bubbles = [
                    chat_bubble(
                        role=entry["role"],
                        primary_text=entry["customer_text"],
                        language_code=entry["customer_lang"],
                        english_copy=entry["english_text"],
                        meta_label=(
                            f"Detected: {LANG_CODE_TO_NAME[entry['customer_lang']]}"
                            if entry["role"] == "customer"
                            else f"Sent in {LANG_CODE_TO_NAME[entry['customer_lang']]}"
                        ),
                    )
                    for entry in st.session_state.chat_messages
                ]
                st.markdown(
                    f'<div class="bs-chat-feed">{"".join(bubbles)}</div>',
                    unsafe_allow_html=True,
                )

            last_sent: SendResult | None = st.session_state.last_send_result
            if last_sent is not None and last_sent.warnings:
                st.markdown(warning_banner(last_sent.warnings), unsafe_allow_html=True)

            with st.form("customer_message_form", border=False):
                customer_msg = st.text_area(
                    "Incoming message",
                    key="customer_input_box",
                    height=80,
                    placeholder="Type or paste a message in Marathi, Hindi, English, or Romanized text...",
                    label_visibility="collapsed",
                )
                submitted = st.form_submit_button(
                    "Analyze message",
                    type="primary",
                    icon=":material/send:",
                    width="stretch",
                )

            if submitted:
                if not customer_msg.strip():
                    st.warning("Please enter a message first.")
                else:
                    st.session_state.conversation_id = str(uuid4())
                    with st.spinner("Detecting language & translating..."):
                        pending_prepared = pipeline.prepare_inbound(
                            message=customer_msg,
                            owner_language=owner_language,
                        )

    with mid_col:
        with st.container(border=True, key="col_insights"):
            st.markdown('<div class="bs-col-title">Translation &amp; insights</div>', unsafe_allow_html=True)
            current: PipelineOutput | None = st.session_state.current_output

            if pending_prepared is not None:
                _render_stage1_insights(
                    detection=pending_prepared.detection,
                    original_text=pending_prepared.original_text,
                    owner_language=pending_prepared.owner_language,
                    owner_text=pending_prepared.owner_text,
                    english_text=pending_prepared.english_text,
                    warnings=pending_prepared.warnings,
                    converted_text=pending_prepared.converted_text,
                    converted_note=pending_prepared.converted_note,
                    translation_confidence=pending_prepared.translation_confidence,
                    back_translation_chrf=pending_prepared.back_translation_chrf,
                )
                st.markdown('<div class="bs-section-label">Pipeline latency</div>', unsafe_allow_html=True)
                st.markdown(
                    latency_bars(
                        detect_ms=pending_prepared.detect_ms,
                        translate_ms=(
                            pending_prepared.translate_to_en_ms
                            + pending_prepared.translate_to_owner_ms
                        ),
                        llm_ms=0.0,
                        llm_pending=True,
                    ),
                    unsafe_allow_html=True,
                )
            elif current is None:
                st.markdown(
                    '<div class="bs-empty-state">Submit an incoming message on the left to view its translation, language confidence, and AI insights.</div>',
                    unsafe_allow_html=True,
                )
            else:
                _render_stage1_insights(
                    detection=current.detection,
                    original_text=current.original_text,
                    owner_language=current.owner_language,
                    owner_text=current.owner_text,
                    english_text=current.english_text,
                    warnings=current.warnings,
                    converted_text=current.converted_text,
                    converted_note=current.converted_note,
                    translation_confidence=current.translation_confidence,
                    back_translation_chrf=current.back_translation_chrf,
                )

                st.markdown('<div class="bs-section-label">Understanding</div>', unsafe_allow_html=True)
                chips_html = (
                    '<div class="bs-chip-row">'
                    + chip(f"Intent: {current.intent}", variant="teal")
                    + chip(f"Sentiment: {current.sentiment}", variant=_sentiment_variant(current.sentiment))
                    + chip(f"Urgency: {current.urgency}", variant=_urgency_variant(current.urgency))
                    + "</div>"
                )
                st.markdown(chips_html, unsafe_allow_html=True)

                t = current.timings
                total_translate_ms = (
                    t.translate_to_en_ms + t.translate_to_owner_ms + t.translate_replies_ms
                )
                st.markdown('<div class="bs-section-label">Pipeline latency</div>', unsafe_allow_html=True)
                st.markdown(
                    latency_bars(
                        detect_ms=t.detect_ms,
                        translate_ms=total_translate_ms,
                        llm_ms=t.llm_ms,
                        total_ms=t.total_ms,
                    ),
                    unsafe_allow_html=True,
                )

    with right_col:
        with st.container(border=True, key="col_replies"):
            st.markdown('<div class="bs-col-title">Suggested replies</div>', unsafe_allow_html=True)
            current = st.session_state.current_output

            if pending_prepared is not None:
                with st.spinner("Generating reply suggestions..."):
                    output = pipeline.complete_analysis(
                        prepared=pending_prepared,
                        owner_name=owner_name,
                        preferred_tone=preferred_tone,
                        faq_text=faq_text,
                        history=st.session_state.conversation_memory,
                        conversation_id=st.session_state.conversation_id,
                    )

                st.session_state.current_output = output
                st.session_state.last_send_result = None
                default_target_lang = default_reply_language(output)
                st.session_state.selected_suggestion_tone = preferred_tone
                st.session_state.reply_language = default_target_lang
                st.session_state.reply_language_widget = default_target_lang
                _set_programmatic_draft(_find_suggestion_by_tone(output, preferred_tone))
                st.session_state.chat_messages.append(
                    {
                        "role": "customer",
                        "customer_text": output.original_text,
                        "customer_lang": output.detection.language,
                        "english_text": output.english_text,
                        "owner_text": output.owner_text,
                    }
                )
                st.session_state.conversation_memory.append(
                    ConversationTurn(
                        role="customer",
                        original_text=output.original_text,
                        language=output.detection.language,
                        english_text=output.english_text,
                        owner_text=output.owner_text,
                    )
                )
                st.rerun()
            elif current is None:
                st.markdown(
                    '<div class="bs-empty-state">Three AI reply drafts (Formal, Friendly, Short) will appear here so you can review or edit before sending.</div>',
                    unsafe_allow_html=True,
                )
            else:
                is_already_sent = st.session_state.last_send_result is not None
                for suggestion in current.suggestions:
                    is_preferred = suggestion.tone == preferred_tone
                    is_selected = suggestion.tone == st.session_state.selected_suggestion_tone
                    if is_preferred and is_selected:
                        card_chip = chip("Recommended · Selected", variant="teal")
                    elif is_selected:
                        card_chip = chip("Selected", variant="teal")
                    elif is_preferred:
                        card_chip = chip("Recommended", variant="saffron")
                    else:
                        card_chip = ""

                    card_key = f"reply_card_{suggestion.tone}_{'selected' if is_selected else 'normal'}"
                    with st.container(border=True, key=card_key):
                        st.markdown(
                            '<div class="bs-reply-card-head">'
                            f'<span class="bs-reply-tone">{html.escape(suggestion.tone)}</span>'
                            f"{card_chip}"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        lang_cls = " bs-devanagari" if owner_language in ("mr", "hi") else ""
                        st.markdown(
                            f'<div class="bs-reply-body{lang_cls}" lang="{html.escape(owner_language)}">'
                            f"{html.escape(suggestion.owner_text)}</div>",
                            unsafe_allow_html=True,
                        )
                        if owner_language != "en":
                            st.markdown(
                                f'<div class="bs-reply-pivot">English: {html.escape(suggestion.english_text)}</div>',
                                unsafe_allow_html=True,
                            )
                        st.button(
                            f"Use {suggestion.tone}",
                            key=f"use_tone_{suggestion.tone}",
                            on_click=_select_suggestion,
                            args=(suggestion.tone, suggestion.owner_text),
                            disabled=is_already_sent,
                            width="stretch",
                        )

                st.markdown('<div class="bs-section-label">Edit &amp; send</div>', unsafe_allow_html=True)
                draft_editor_key = f"draft_reply_editor_{int(st.session_state.get('draft_revision', 0))}"
                if draft_editor_key not in st.session_state:
                    st.session_state[draft_editor_key] = st.session_state.draft_reply_text
                edited_reply = st.text_area(
                    f"Edit reply ({format_language_label(owner_language)})",
                    key=draft_editor_key,
                    height=84,
                    on_change=_sync_manual_draft_from_widget,
                    args=(draft_editor_key,),
                    disabled=is_already_sent,
                    label_visibility="collapsed",
                )
                st.session_state.draft_reply_text = edited_reply

                selected_reply = st.segmented_control(
                    "Reply in",
                    options=list(LANGUAGE_CODES),
                    format_func=lambda code: _LANG_SEGMENT_LABELS[code],
                    key="reply_language_widget",
                    selection_mode="single",
                    on_change=_guard_segmented_value,
                    args=("reply_language_widget", "reply_language"),
                    disabled=is_already_sent,
                    width="stretch",
                )
                if selected_reply is not None:
                    st.session_state.reply_language = selected_reply
                reply_lang: LanguageCode = st.session_state.reply_language
                target_name = LANG_CODE_TO_NAME[reply_lang]
                send_label = "Reply sent" if is_already_sent else f"Send in {target_name}"

                if st.button(
                    send_label,
                    type="primary",
                    icon=":material/check:" if is_already_sent else ":material/send:",
                    disabled=is_already_sent,
                    width="stretch",
                ):
                    if not edited_reply.strip():
                        st.warning("Reply text cannot be empty.")
                    elif not is_already_sent:
                        with st.spinner(f"Translating reply into {target_name}..."):
                            send_res = pipeline.send_reply(
                                reply_text=edited_reply,
                                owner_language=owner_language,
                                customer_language=reply_lang,
                                customer_is_romanized=(
                                    current.detection.is_romanized
                                    and reply_lang == current.detection.language
                                ),
                                owner_name=owner_name,
                                conversation_id=st.session_state.conversation_id,
                                chosen_reply=st.session_state.selected_suggestion_tone,
                            )
                        st.session_state.last_send_result = send_res
                        _set_programmatic_draft(send_res.owner_text)
                        st.session_state.chat_messages.append(
                            {
                                "role": "owner",
                                "customer_text": send_res.customer_text,
                                "customer_lang": send_res.customer_language,
                                "english_text": send_res.english_text,
                                "owner_text": send_res.owner_text,
                            }
                        )
                        st.session_state.conversation_memory.append(
                            ConversationTurn(
                                role="owner",
                                original_text=send_res.owner_text,
                                language=send_res.owner_language,
                                english_text=send_res.english_text,
                                owner_text=send_res.owner_text,
                            )
                        )
                        st.rerun()

                st.markdown(
                    '<div class="bs-review-note">You review every reply. AI only suggests.</div>',
                    unsafe_allow_html=True,
                )


def _render_translate_tab(pipeline: BhashaSetuPipeline) -> None:
    """Render standalone side-by-side direct translation tab (works without Ollama)."""
    with st.container(border=True, key="translate_controls"):
        ctrl_src, ctrl_tgt = st.columns(2, gap="medium")
        with ctrl_src:
            selected_src = st.segmented_control(
                "Source language",
                options=["auto", *LANGUAGE_CODES],
                format_func=lambda code: _SOURCE_SEGMENT_LABELS[code],
                key="translate_source_lang_widget",
                selection_mode="single",
                on_change=_guard_segmented_value,
                args=("translate_source_lang_widget", "translate_source_lang"),
                width="stretch",
            )
            if selected_src is not None:
                st.session_state.translate_source_lang = selected_src

        with ctrl_tgt:
            selected_tgt = st.segmented_control(
                "Target language",
                options=list(LANGUAGE_CODES),
                format_func=lambda code: _LANG_SEGMENT_LABELS[code],
                key="translate_target_lang_widget",
                selection_mode="single",
                on_change=_guard_segmented_value,
                args=("translate_target_lang_widget", "translate_target_lang"),
                width="stretch",
            )
            if selected_tgt is not None:
                st.session_state.translate_target_lang = selected_tgt

    orig_col, trans_col = st.columns(2, gap="medium")

    with orig_col:
        with st.container(border=True, key="translate_left_card"):
            st.markdown('<div class="bs-col-title">Original text</div>', unsafe_allow_html=True)
            input_text = st.text_area(
                "Source text",
                key="translate_input_text",
                height=240,
                placeholder="Paste any paragraph, bulleted list, or message (up to 500+ words) in Marathi, Hindi, English, or mixed text...",
                label_visibility="collapsed",
            )
            if st.button(
                "Translate",
                key="run_direct_translate",
                type="primary",
                icon=":material/translate:",
                width="stretch",
            ):
                if not input_text.strip():
                    st.warning("Please enter text to translate.")
                else:
                    src_choice = st.session_state.translate_source_lang
                    tgt_choice: LanguageCode = st.session_state.translate_target_lang
                    with st.spinner(f"Translating to {LANG_CODE_TO_NAME[tgt_choice]}..."):
                        res = pipeline.translate_text(
                            text=input_text,
                            source_lang=src_choice,
                            target_lang=tgt_choice,
                        )
                    st.session_state.direct_translation_result = res

    with trans_col:
        with st.container(border=True, key="translate_right_card"):
            st.markdown('<div class="bs-col-title">Translated output</div>', unsafe_allow_html=True)
            direct_res: DirectTranslationResult | None = st.session_state.direct_translation_result

            if direct_res is None:
                st.markdown(
                    '<div class="bs-empty-state">Paste text on the left and click Translate. Works 100% locally without Ollama, preserves paragraphs, bullets, numbers, dates, phones, and names.</div>',
                    unsafe_allow_html=True,
                )
            else:
                target_name = LANG_CODE_TO_NAME[direct_res.target_language]
                effective_direct_conf = (
                    "Medium"
                    if direct_res.is_romanized and direct_res.translation_confidence == "High"
                    else direct_res.translation_confidence
                )
                direct_conf_text = (
                    f"Translation confidence: Approximate ({effective_direct_conf})"
                    if direct_res.is_romanized
                    else f"Translation confidence: {effective_direct_conf}"
                )
                if direct_res.back_translation_chrf is not None:
                    direct_conf_text = f"{direct_conf_text} (chrF {direct_res.back_translation_chrf:.0f})"
                quality_chip = chip(
                    direct_conf_text,
                    variant=_quality_variant(effective_direct_conf),
                    title=(
                        "Heuristic round-trip chrF surface similarity score "
                        "(not a calibrated probability). Romanized inputs are always marked Approximate."
                    ),
                )
                meta_chips = [
                    chip(f"From: {direct_res.source_label}", variant="neutral"),
                    chip(f"To: {target_name}", variant="teal"),
                    quality_chip,
                    chip(
                        f"{direct_res.word_count} words · {direct_res.latency_ms / 1000.0:.2f} s",
                        variant="muted",
                    ),
                ]
                if direct_res.skipped:
                    meta_chips.append(chip("Same language — skipped", variant="amber"))
                if direct_res.needs_clarification:
                    meta_chips.append(chip("Uncertain — rephrase requested", variant="red"))
                st.markdown(
                    f'<div class="bs-chip-row">{"".join(meta_chips)}</div>',
                    unsafe_allow_html=True,
                )

                banner = warning_banner(direct_res.warnings)
                if banner:
                    st.markdown(banner, unsafe_allow_html=True)

                if direct_res.converted_text:
                    conv_note = direct_res.converted_note or "Romanized, converted automatically"
                    st.markdown(
                        '<div class="bs-compare-card" style="margin-bottom: 6px;">'
                        '<div class="bs-compare-block">'
                        f'<div class="bs-compare-label">{html.escape(conv_note)}</div>'
                        f'<div class="bs-compare-text bs-devanagari" lang="{html.escape(direct_res.source_language)}">'
                        f'{html.escape(direct_res.converted_text)}</div>'
                        "</div></div>",
                        unsafe_allow_html=True,
                    )

                lang_cls = (
                    " bs-devanagari"
                    if direct_res.target_language in ("mr", "hi")
                    else ""
                )
                st.markdown(
                    '<div class="bs-compare-card" style="min-height: 205px; max-height: 360px; overflow-y: auto;">'
                    f'<div class="bs-compare-text{lang_cls}" lang="{html.escape(direct_res.target_language)}" '
                    f'style="white-space: pre-wrap;">{html.escape(direct_res.translated_text)}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                _render_copy_button(direct_res.translated_text)


inject_styles()
_init_session_state()

pipeline = load_pipeline()

# --- Sidebar: My Settings ---
with st.sidebar:
    st.markdown(sidebar_brand(), unsafe_allow_html=True)
    st.subheader("My settings", anchor=False)

    st.segmented_control(
        "I read messages in",
        options=list(LANGUAGE_CODES),
        format_func=lambda code: _LANG_SEGMENT_LABELS[code],
        key="owner_language_widget",
        selection_mode="single",
        on_change=_guard_segmented_value,
        args=("owner_language_widget", "owner_language"),
        width="stretch",
    )
    owner_language: LanguageCode = st.session_state.owner_language

    st.segmented_control(
        "Default reply tone",
        options=list(REPLY_TONE_OPTIONS),
        key="preferred_tone_widget",
        selection_mode="single",
        on_change=_on_preferred_tone_change,
        width="stretch",
    )
    preferred_tone: ToneLabel = st.session_state.preferred_tone

    owner_name: str = st.text_input(
        "My signature (optional)",
        key="owner_name",
        placeholder="Optional name or sign-off (leave blank for none)",
    )
    faq_text: str = st.text_area(
        "My notes",
        key="faq_text",
        height=140,
        placeholder=OWNER_NOTES_PLACEHOLDER,
        help="Optional context AI may use (schedule, class timings, event details, fees, address). Leave empty for everyday chats.",
    )

    if st.button(
        "Reset chat",
        icon=":material/refresh:",
        width="stretch",
    ):
        _reset_conversation()
        st.rerun()

    with st.expander("History", expanded=False):
        storage = getattr(pipeline, "storage", None)
        recent_entries: list[dict[str, object]] = []
        history_error = False
        if storage is not None:
            try:
                recent_entries = storage.get_recent_history(limit=15)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load message history: %s", exc)
                history_error = True

        if history_error or storage is None:
            st.caption("History unavailable right now.")
        elif not recent_entries:
            st.caption("No analyzed messages yet.")
        else:
            for entry in recent_entries:
                msg_id = int(entry["message_id"])  # type: ignore[arg-type]
                conv_id = str(entry["conversation_id"])
                time_label = _format_history_timestamp(str(entry.get("timestamp") or ""))
                lang_name = _format_history_lang(str(entry.get("detected_lang") or ""))
                raw_msg = str(entry.get("original_text") or "").strip().replace("\n", " ")
                preview_40 = raw_msg[:40] + ("..." if len(raw_msg) > 40 else "")
                sent_tag = " · Sent" if entry.get("is_sent") else ""
                btn_label = f"{time_label} · {lang_name}{sent_tag}\n{preview_40}"
                if st.button(
                    btn_label,
                    key=f"history_entry_{msg_id}",
                    help=raw_msg,
                    width="stretch",
                ):
                    try:
                        loaded = _load_history_entry_into_state(
                            storage=storage,
                            pipeline=pipeline,
                            message_id=msg_id,
                            conversation_id=conv_id,
                            owner_language=owner_language,
                            preferred_tone=preferred_tone,
                        )
                        if loaded:
                            st.rerun()
                        else:
                            st.warning("This older entry cannot be reloaded.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to reload history entry %s: %s", msg_id, exc)
                        st.warning("Could not reload entry.")

            if st.button(
                "Clear history",
                icon=":material/delete_outline:",
                width="stretch",
            ):
                try:
                    storage.clear_history()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to clear chat history: %s", exc)
                    st.warning("Could not clear history.")

# Live owner-language switching before header & tabs render
_sync_live_owner_language(pipeline, owner_language)


@st.cache_data(ttl=10, show_spinner=False)
def _cached_ollama_available(_llm_client: Any) -> bool:
    """Poll Ollama availability cleanly at most once per 10s across rapid UI reruns."""
    return bool(_llm_client.is_available())


# --- Page Header ---
ollama_ok = _cached_ollama_available(pipeline.llm_client)
st.markdown(
    page_header(
        title="BhashaSetu Workspace",
        subtitle="Offline translation across Marathi, Hindi, and English — with AI insights and reply help",
        ollama_online=ollama_ok,
        model_name=OLLAMA_MODEL_NAME,
    ),
    unsafe_allow_html=True,
)

tab_chat, tab_translate = st.tabs(["Conversation & Replies", "Translate"])

with tab_chat:
    _render_chat_tab(
        pipeline=pipeline,
        owner_language=owner_language,
        preferred_tone=preferred_tone,
        owner_name=owner_name,
        faq_text=faq_text,
    )

with tab_translate:
    _render_translate_tab(pipeline=pipeline)
