"""Unit tests for general-mode LLM prompts, JSON parsing, retry, fallback, and signatures."""

from __future__ import annotations

import json

import httpx
import pytest

from core.llm import (
    OllamaLLMClient,
    _sanitize_owner_reply,
    append_owner_signature,
    extract_json_object,
    find_non_devanagari_letters,
    is_pure_devanagari,
)
from core.schemas import ConversationTurn, LLMAnalysis


def test_extract_json_object_handles_fences_and_prose() -> None:
    raw = (
        'Here is the JSON:\n```json\n'
        '{"intent": "meeting_request", "sentiment": "neutral", "urgency": "low"}\n```'
    )
    assert extract_json_object(raw)["intent"] == "meeting_request"

    prosey = 'Result -> {"ok": true, "n": 2} Thank you!'
    assert extract_json_object(prosey) == {"ok": True, "n": 2}

    with pytest.raises(ValueError):
        extract_json_object("no json braces here")


def test_llm_analysis_normalizes_general_intents_and_aliases() -> None:
    parsed = LLMAnalysis(
        intent="meeting request",  # type: ignore[arg-type]
        sentiment="happy",  # type: ignore[arg-type]
        urgency="urgent",  # type: ignore[arg-type]
        formal_reply="I will confirm the Friday meeting time soon.",
        friendly_reply="I will check and confirm Friday soon!",
        short_reply="Checking Friday availability now.",
    )
    assert parsed.intent == "meeting_request"
    assert parsed.sentiment == "positive"
    assert parsed.urgency == "high"

    gratitude = LLMAnalysis(
        intent="appreciation",  # type: ignore[arg-type]
        sentiment="positive",
        urgency="low",
        formal_reply="Thank you for your kind words.",
        friendly_reply="Thank you so much!",
        short_reply="Thank you!",
    )
    assert gratitude.intent == "thanks"

    unknown_intent = LLMAnalysis(
        intent="some_invented_category",  # type: ignore[arg-type]
        sentiment="neutral",
        urgency="low",
        formal_reply="Thank you for reaching out.",
        friendly_reply="Thanks for messaging!",
        short_reply="Thanks for writing.",
    )
    assert unknown_intent.intent == "general_inquiry"


def test_sanitize_and_signature_enforcement() -> None:
    raw = "Your shop can help. How can I assist you further?"
    sanitized = _sanitize_owner_reply(raw)
    assert "Your shop" not in sanitized
    assert sanitized == "Our shop can help."

    signed_once = append_owner_signature(raw, "Aarav Deshmukh")
    assert signed_once == "Our shop can help. — Aarav Deshmukh"

    already_signed = "I will check soon. - Aarav"
    signed_deduped = append_owner_signature(already_signed, "Aarav Deshmukh")
    assert signed_deduped == "I will check soon. — Aarav Deshmukh"

    no_sig = append_owner_signature("Sure, I can help tomorrow.", "")
    assert no_sig == "Sure, I can help tomorrow."
    assert "Owner" not in no_sig


def test_llm_client_retries_once_on_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    valid_payload = json.dumps(
        {
            "intent": "help_request",
            "sentiment": "neutral",
            "urgency": "medium",
            "formal_reply": "I will help check your laptop issue soon.",
            "friendly_reply": "Sorry your laptop is not turning on! Does the power light turn on?",
            "short_reply": "Happy to help. Does the power light show?",
        }
    )
    responses = iter(["not valid json at all", valid_payload])
    recorded_messages: list[list[dict[str, str]]] = []

    def fake_chat(messages: list[dict[str, str]]) -> str:
        recorded_messages.append(messages)
        return next(responses)

    monkeypatch.setattr(client, "_chat", fake_chat)

    result = client.analyze_and_draft(
        english_message="I need your help, my laptop is not turning on.",
        detected_language_name="Hindi",
        owner_name="Aarav Deshmukh",
        preferred_tone="Friendly",
        faq_text="",
    )

    assert len(recorded_messages) == 2
    assert result.used_fallback is False
    assert result.intent == "help_request"
    assert result.formal_reply.endswith("— Aarav Deshmukh")
    assert result.friendly_reply.endswith("— Aarav Deshmukh")
    assert result.short_reply.endswith("— Aarav Deshmukh")


def test_llm_client_returns_fallback_after_retry_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    calls = 0

    def always_bad(messages: list[dict[str, str]]) -> str:
        nonlocal calls
        calls += 1
        return "{broken_json"

    monkeypatch.setattr(client, "_chat", always_bad)

    result = client.analyze_and_draft(
        english_message="Can we meet tomorrow?",
        detected_language_name="English",
        owner_name="Aarav Deshmukh",
        preferred_tone="Formal",
        faq_text="",
    )

    assert calls == 2
    assert result.used_fallback is True
    assert result.warning is not None
    assert result.formal_reply.endswith("— Aarav Deshmukh")


def test_llm_client_returns_fallback_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()

    def raise_http_error(messages: list[dict[str, str]]) -> str:
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(client, "_chat", raise_http_error)

    result = client.analyze_and_draft(
        english_message="Can we meet tomorrow?",
        detected_language_name="English",
        owner_name="Aarav Deshmukh",
        preferred_tone="Short",
        faq_text="",
    )

    assert result.used_fallback is True
    assert "unavailable" in (result.warning or "").lower()
    assert result.short_reply.endswith("— Aarav Deshmukh")


def test_llm_client_retries_if_replies_contain_devanagari(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    devanagari_payload = json.dumps(
        {
            "intent": "thanks",
            "sentiment": "positive",
            "urgency": "low",
            "formal_reply": "Thank you very much.",
            "friendly_reply": "धन्यवाद!",
            "short_reply": "Thanks!",
        }
    )
    english_payload = json.dumps(
        {
            "intent": "thanks",
            "sentiment": "positive",
            "urgency": "low",
            "formal_reply": "Thank you very much for your kind words.",
            "friendly_reply": "Thank you so much!",
            "short_reply": "Thanks!",
        }
    )
    responses = iter([devanagari_payload, english_payload])
    monkeypatch.setattr(client, "_chat", lambda messages: next(responses))

    result = client.analyze_and_draft(
        english_message="You did a great job, thank you!",
        detected_language_name="Marathi",
        owner_name="Aarav Deshmukh",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert result.used_fallback is False
    assert result.friendly_reply == "Thank you so much! — Aarav Deshmukh"


def test_build_user_prompt_general_vs_notes_and_followup_memory(
    sample_owner_notes: str,
) -> None:
    client = OllamaLLMClient()
    history = [
        ConversationTurn(
            role="customer",
            original_text="Can we meet?",
            language="en",
            english_text="Can we meet?",
        )
    ]

    # Empty owner notes + long standalone message: no Known facts, no previous turns, no shop hours text.
    prompt_general = client._build_user_prompt(
        english_message="I need your help, my laptop is not turning on tomorrow.",
        detected_language_name="Hindi",
        preferred_tone="Friendly",
        faq_text="",
        history=history,
    )
    assert "Today is " in prompt_general
    assert "Tomorrow is " in prompt_general
    assert "Sunday hours" not in prompt_general
    assert "Known facts" not in prompt_general
    assert "Previous turns" not in prompt_general
    assert "3 km" not in prompt_general

    # Short follow-up + relevant notes: includes Known facts and Previous turns.
    prompt_followup = client._build_user_prompt(
        english_message="What about Friday?",
        detected_language_name="English",
        preferred_tone="Friendly",
        faq_text=sample_owner_notes,
        history=history,
    )
    assert "Known facts:" in prompt_followup
    assert "3:00 PM and 5:00 PM" in prompt_followup
    assert "Previous turns:" in prompt_followup

    # Visit slots note only appears when notes explicitly mention visit slots.
    prompt_slots = client._build_user_prompt(
        english_message="Book a home visit slot please.",
        detected_language_name="English",
        preferred_tone="Formal",
        faq_text="Home visit slots: 11 AM - 1 PM within 3 km.",
        history=(),
    )
    assert "visit time slots and distance limit" in prompt_slots


def test_transliterate_to_devanagari_caches_temp_zero_and_handles_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    posted_payloads: list[dict[str, object]] = []

    class DummyResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": self._content}}

    def fake_post(self_client: httpx.Client, url: str, json: dict[str, object] | None = None, **kwargs: object) -> DummyResp:
        assert json is not None
        posted_payloads.append(json)
        return DummyResp("तुम्ही उद्या कधी येणार आहात?")

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    first, online1 = client.transliterate_to_devanagari("tumhi udya kadhi yenar aahat?")
    second, online2 = client.transliterate_to_devanagari("tumhi udya kadhi yenar aahat?")
    assert online1 is True and online2 is True
    assert first == "तुम्ही उद्या कधी येणार आहात?"
    assert second == first
    assert len(posted_payloads) == 1  # cached per message
    assert posted_payloads[0].get("format") is None
    assert posted_payloads[0]["options"]["temperature"] == 0.0  # type: ignore[index]

    def failing_post(self_client: httpx.Client, url: str, **kwargs: object) -> DummyResp:
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.Client, "post", failing_post)
    offline_text, online3 = client.transliterate_to_devanagari("aaj mausam kaisa hai?")
    assert online3 is False
    assert offline_text == ""

    # If first pass mixes Latin/invalid replacement char, retry once for clean Devanagari.
    client_retry = OllamaLLMClient()
    retry_responses = iter(["देलhi से जा\ufffdipur", "दिल्ली से जयपुर"])
    retry_calls = 0

    def mixed_then_clean_post(self_client: httpx.Client, url: str, **kwargs: object) -> DummyResp:
        nonlocal retry_calls
        retry_calls += 1
        return DummyResp(next(retry_responses))

    monkeypatch.setattr(httpx.Client, "post", mixed_then_clean_post)
    cleaned_out, online4 = client_retry.transliterate_to_devanagari("delhi se jaipur")
    assert online4 is True
    assert retry_calls == 2
    assert cleaned_out == "दिल्ली से जयपुर"


def test_devanagari_script_purity_rejects_latin_and_cyrillic_and_allows_digits() -> None:
    assert is_pure_devanagari("रोहन का पार्सल 2450 रुपये, 10:30 बजे!") is True
    assert is_pure_devanagari("सकाळी १० वाजता येऊ का?") is True
    assert is_pure_devanagari("देलhi से जयपुर") is False
    assert is_pure_devanagari("माज्या आТम कार्ड") is False  # Cyrillic Т
    assert "Т" in find_non_devanagari_letters("आТम")
    assert is_pure_devanagari("12345!") is False  # no Devanagari text


def test_transliterate_rejects_after_retries_when_always_impure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    attempts = 0

    class DummyResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": self._content}}

    def always_cyrillic_or_latin(self_client: httpx.Client, url: str, **kwargs: object) -> DummyResp:
        nonlocal attempts
        attempts += 1
        return DummyResp("आТम card")

    monkeypatch.setattr(httpx.Client, "post", always_cyrillic_or_latin)
    out, online = client.transliterate_to_devanagari("ATM card")
    assert online is True
    assert attempts == 3
    assert out == ""


def test_translate_romanized_to_english_caches_retries_untranslated_and_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    posted: list[dict[str, object]] = []
    responses = iter(
        [
            "Majhya kurti hai ready at 6 PM.",
            "My kurtis are ready at 6 PM.",
        ]
    )

    class DummyResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": self._content}}

    def fake_post(self_client: httpx.Client, url: str, json: dict[str, object] | None = None, **kwargs: object) -> DummyResp:
        assert json is not None
        posted.append(json)
        return DummyResp(next(responses))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    first, online1 = client.translate_romanized_to_english("majhya kurti 6 wajta tayar aahet ka?")
    second, online2 = client.translate_romanized_to_english("majhya kurti 6 wajta tayar aahet ka?")
    assert online1 is True and online2 is True
    assert first == "My kurtis are ready at 6 PM."
    assert second == first
    assert len(posted) == 2  # initial + 1 untranslated-word retry, then cached
    assert posted[0].get("format") is None
    assert posted[0]["options"]["temperature"] == 0.0  # type: ignore[index]

    def failing_post(self_client: httpx.Client, url: str, **kwargs: object) -> DummyResp:
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.Client, "post", failing_post)
    off_txt, off_online = client.translate_romanized_to_english("kal milenge")
    assert off_online is False
    assert off_txt == ""


def test_translate_romanized_to_english_passes_language_hint_and_handles_unclear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    seen_prompts: list[str] = []
    responses = iter(["UNCLEAR", "Will you come tomorrow?", "I will meet you tomorrow."])

    class DummyResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": self._content}}

    def fake_post(self_client: httpx.Client, url: str, json: dict[str, object] | None = None, **kwargs: object) -> DummyResp:
        assert json is not None
        seen_prompts.append(str(json["messages"][0]["content"]))  # type: ignore[index]
        return DummyResp(next(responses))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    unclear_out, online = client.translate_romanized_to_english(
        "mala udya sutti ghyaychi aahe",
        detected_language_name="Marathi",
    )
    assert online is True
    assert unclear_out == ""
    assert "Marathi" in seen_prompts[0]

    # Separate cache namespace for Marathi vs Hindi hints.
    mr_txt, _ = client.translate_romanized_to_english("kal bhetu", detected_language_name="Marathi")
    hi_txt, _ = client.translate_romanized_to_english("kal bhetu", detected_language_name="Hindi")
    assert mr_txt == "Will you come tomorrow?"
    assert hi_txt == "I will meet you tomorrow."
    assert len(seen_prompts) == 3


def test_unknown_business_info_rejects_fabricated_open_closed_and_hours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    hallucinated = json.dumps(
        {
            "intent": "general_inquiry",
            "sentiment": "neutral",
            "urgency": "low",
            "formal_reply": "Hello! Our office is closed today.",
            "friendly_reply": "Hi! Our office is open until 5 PM today.",
            "short_reply": "Closed today.",
        }
    )
    grounded_retry = json.dumps(
        {
            "intent": "general_inquiry",
            "sentiment": "neutral",
            "urgency": "low",
            "formal_reply": (
                "Thank you for asking. I do not have today's office status right now, "
                "so please wait while I check and reply shortly."
            ),
            "friendly_reply": "Hello! I will check whether the office is open today and let you know soon.",
            "short_reply": "Please wait; I will confirm today's office status soon.",
        }
    )
    calls = 0

    def fake_chat(messages: list[dict[str, str]]) -> str:
        nonlocal calls
        calls += 1
        return hallucinated if calls == 1 else grounded_retry

    monkeypatch.setattr(client, "_chat", fake_chat)

    res = client.analyze_and_draft(
        english_message="Hello, is your office open today?",
        detected_language_name="Hindi",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert calls == 2
    assert res.used_fallback is False
    assert res.intent == "general_inquiry"
    assert "closed today" not in res.formal_reply.lower()
    assert "5 pm" not in res.friendly_reply.lower()
    assert len({res.formal_reply, res.friendly_reply, res.short_reply}) == 3


def test_validation_rejects_duplicate_tones_role_reversal_and_repetition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OllamaLLMClient()
    bad_payload = json.dumps(
        {
            "intent": "thanks",
            "sentiment": "neutral",
            "urgency": "low",
            "formal_reply": "What is the fee for this course?",
            "friendly_reply": "Please check check check check soon.",
            "short_reply": "Please check check check check soon.",
        }
    )
    monkeypatch.setattr(client, "_chat", lambda messages: bad_payload)

    res = client.analyze_and_draft(
        english_message="How much is the fee for this course?",
        detected_language_name="Hindi",
        owner_name="Neha",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert res.used_fallback is True
    assert res.intent == "general_inquiry"
    assert "what is the fee" not in res.formal_reply.lower()
    assert res.formal_reply != res.friendly_reply != res.short_reply
    assert res.short_reply.endswith("— Neha")


def test_known_facts_supports_grounded_office_hours_reply(
    monkeypatch: pytest.MonkeyPatch,
    sample_owner_notes: str,
) -> None:
    client = OllamaLLMClient()
    grounded = json.dumps(
        {
            "intent": "general_inquiry",
            "sentiment": "neutral",
            "urgency": "low",
            "formal_reply": "Thank you for your inquiry. Our office is open today from 10:00 AM to 7:00 PM.",
            "friendly_reply": "Hello! Yes, we are open today until 7:00 PM.",
            "short_reply": "Open today from 10:00 AM to 7:00 PM.",
        }
    )
    monkeypatch.setattr(client, "_chat", lambda messages: grounded)

    res = client.analyze_and_draft(
        english_message="Hello, is your office open today?",
        detected_language_name="Hindi",
        owner_name="",
        preferred_tone="Friendly",
        faq_text=sample_owner_notes,
    )
    assert res.used_fallback is False
    assert "10:00 AM" in res.formal_reply
    assert "7:00 PM" in res.friendly_reply
    assert len({res.formal_reply, res.friendly_reply, res.short_reply}) == 3


def test_validation_accepts_hedged_phrases_and_rejects_closed_contradiction() -> None:
    from core.llm import _validate_semantic_and_grounding

    hedged = LLMAnalysis(
        intent="general_inquiry",
        sentiment="neutral",
        urgency="low",
        formal_reply="Thank you for asking. I am not sure whether the office is open today, so I will confirm shortly.",
        friendly_reply="Hello! Let me find out if the shop is open today and message you soon.",
        short_reply="Please wait; I will check whether we are open today.",
    )
    assert _validate_semantic_and_grounding(hedged, "Hello, is your office open today?", "") == []

    hedged_when = LLMAnalysis(
        intent="meeting_request",
        sentiment="neutral",
        urgency="medium",
        formal_reply="Thank you for reaching out. Let me check when I am free tomorrow and reply soon.",
        friendly_reply="Hi! I will check my schedule for tomorrow at 4 PM and let you know.",
        short_reply="I will check tomorrow's schedule and confirm soon.",
    )
    assert _validate_semantic_and_grounding(hedged_when, "Can we meet tomorrow at 4?", "") == []

    hedged_dotted_ampm = LLMAnalysis(
        intent="meeting_request",
        sentiment="neutral",
        urgency="medium",
        formal_reply="Thank you for asking. I will check tomorrow's 10 AM availability and let you know shortly.",
        friendly_reply="Hello! Let me check if 10 AM tomorrow works and message you soon.",
        short_reply="I will check 10 AM tomorrow and confirm soon.",
    )
    assert (
        _validate_semantic_and_grounding(
            hedged_dotted_ampm,
            "Can you meet me at 10 a.m. tomorrow morning?",
            "",
        )
        == []
    )

    contradiction = LLMAnalysis(
        intent="general_inquiry",
        sentiment="neutral",
        urgency="low",
        formal_reply="Thank you for asking. Yes, our office is open today.",
        friendly_reply="Hello! Yes, we are open today.",
        short_reply="Open today.",
    )
    issues = _validate_semantic_and_grounding(
        contradiction,
        "Hello, is your office open today?",
        "- [Office Hours] Sunday: Closed",
    )
    assert any("open status" in issue for issue in issues)


def test_validation_rejects_unverified_scheduling_and_contact_role_reversal() -> None:
    from core.llm import _validate_semantic_and_grounding

    bad_schedule = LLMAnalysis(
        intent="meeting_request",
        sentiment="neutral",
        urgency="medium",
        formal_reply="Thank you for asking. I will check the charges and confirm shortly.",
        friendly_reply="Hello! I will check the charges and schedule your tomorrow's 11 AM appointment.",
        short_reply="Please wait; checking 11 AM availability.",
    )
    sched_issues = _validate_semantic_and_grounding(
        bad_schedule,
        "What are your consultation charges and can I schedule for tomorrow at 11 AM?",
        "",
    )
    assert any("appointment" in issue for issue in sched_issues)

    bad_contact_reversal = LLMAnalysis(
        intent="general_inquiry",
        sentiment="neutral",
        urgency="low",
        formal_reply="I don't have your address and contact number right now. Could you please provide them?",
        friendly_reply="Hello! Please share your address so I can help.",
        short_reply="Please share your contact details.",
    )
    reversal_issues = _validate_semantic_and_grounding(
        bad_contact_reversal,
        "Can I get your new address and contact number?",
        "",
    )
    assert any("reversed roles" in issue for issue in reversal_issues)


def test_bare_colon_time_and_offline_warm_up_short_circuit() -> None:
    from core.llm import _validate_semantic_and_grounding

    valid_hm = LLMAnalysis(
        intent="meeting_request",
        sentiment="neutral",
        urgency="low",
        formal_reply="Thank you for reaching out. I will check whether 10:30 AM works and confirm shortly.",
        friendly_reply="Hi! Let me check if 10:30 AM is free and update you soon.",
        short_reply="I will check 10:30 AM and confirm soon.",
    )
    assert (
        _validate_semantic_and_grounding(
            valid_hm,
            "Can we meet at 10:30 tomorrow morning?",
            "",
        )
        == []
    )
    invalid_hm = valid_hm.model_copy(
        update={
            "short_reply": "I will check 10:45 AM and confirm soon.",
        }
    )
    issues = _validate_semantic_and_grounding(
        invalid_hm,
        "Can we meet at 10:30 tomorrow morning?",
        "",
    )
    assert any("10:45am" in issue.lower() for issue in issues)

    client = OllamaLLMClient()
    called_chat = False

    def fail_if_called(*args: object, **kwargs: object) -> str:
        nonlocal called_chat
        called_chat = True
        return "{}"

    client.is_available = lambda: False  # type: ignore[method-assign]
    client._chat = fail_if_called  # type: ignore[method-assign]
    assert client.warm_up() is False
    assert called_chat is False

    # Sanitizer repairs idioms and fragments before NLLB translation.
    raw_frag = "Checking availability now, will check; let you know and get back to you."
    cleaned_frag = _sanitize_owner_reply(raw_frag)
    assert "get back to you" not in cleaned_frag.lower()
    assert "; I will let you know" in cleaned_frag

    # Online warm_up primes the system + few-shot KV-cache prefix with small max_tokens.
    warm_calls: list[tuple[int, int | None]] = []

    def capture_warm_chat(messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        warm_calls.append((len(messages), max_tokens))
        return "{}"

    client.is_available = lambda: True  # type: ignore[method-assign]
    client._chat = capture_warm_chat  # type: ignore[method-assign]
    assert client.warm_up() is True
    assert warm_calls and warm_calls[0][0] >= 7 and warm_calls[0][1] == 24
