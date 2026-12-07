"""Local Ollama LLM client, prompt engineering, and strict JSON validation."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Any, Final

import httpx
from pydantic import ValidationError

from config import (
    FAQ_RETRIEVAL_TOP_K,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL_NAME,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT_SECONDS,
    ToneLabel,
)
from core.rag import notes_mention_visit_slots, retrieve_relevant_notes
from core.schemas import ConversationTurn, IntentType, LLMAnalysis

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_LOWER_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")
_UNTRANSLATED_INDIC_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "hai", "hain", "kya", "nahi", "naahi", "aahe", "aahet", "aahete",
        "ka", "ki", "ke", "se", "mein", "aur", "ani", "aani", "chya",
        "sathi", "saathi", "majha", "majhi", "majhya", "mazha", "mazhi",
        "mazya", "udya", "udyawar", "aaj", "baje", "wajta", "vajta", "wajale",
        "rupaye", "gaya", "gayi", "gaye", "lai", "bhej", "pathva", "pathavla",
        "pichle", "mahine", "mahin", "mahinyacha", "tarikh", "krupaya", "kripya",
        "milni", "karaychi", "karaycha", "sandhyakali", "sakali", "sakale", "dupari",
        "ghyaychi", "ghyaycha", "ghyayche", "sutti", "chhutti", "paus",
        "jevan", "jevanala", "bhetaycha", "bhetayla", "bhetu", "jamel",
        "shakto", "shakta", "shakal", "shaku", "yenar", "yeil", "tumhi",
        "tumhala", "amhi", "kalva", "kalel", "aahat", "padtoy", "peene", "ghari",
        "chhatri", "bhava", "banavle", "dukan", "dukaan", "chalu", "shuru",
        "kiti", "kuthe", "kasa", "kashi", "kase", "tumcha", "tumchi", "tumche",
        "mahiti", "mahit", "patta", "kramank", "sampark", "bheta", "pahije",
        "paahije", "karal", "sangitle", "gelyapasun", "tankichi", "golya",
        "patte", "dabba", "soy", "milail",
    }
)


def count_untranslated_indic_words(text: str) -> int:
    """Count unambiguous untranslated Romanized Hindi/Marathi grammar tokens."""
    tokens = _LOWER_ALPHA_TOKEN_RE.findall(text.lower())
    return sum(1 for tok in tokens if tok in _UNTRANSLATED_INDIC_TOKENS)


def find_non_devanagari_letters(text: str) -> list[str]:
    """Return any non-Devanagari letter characters (e.g. Latin, Cyrillic) or U+FFFD."""
    bad: list[str] = []
    for ch in text:
        if ch == "\ufffd":
            bad.append(ch)
            continue
        if unicodedata.category(ch).startswith("L") and not ("\u0900" <= ch <= "\u097F"):
            bad.append(ch)
    return bad


def is_pure_devanagari(text: str) -> bool:
    """Return True iff text has Devanagari characters and zero non-Devanagari letters."""
    stripped = text.strip()
    if not stripped or not _DEVANAGARI_RE.search(stripped):
        return False
    return not find_non_devanagari_letters(stripped)
_TRAILING_SIGNOFF_RE = re.compile(
    r"(?:\s*(?:—|-|–)\s*[^\n.!?]{1,80}|\s*(?:best\s+regards|regards|thanks|thank\s+you|sincerely),?\s*[^\n]{0,60})$",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s*(?:How\s+(?:can|may)\s+(?:I|we)\s+(?:assist|help)\s+you(?:\s+(?:further|today))?[.?!]*|"
    r"How\s+else\s+can\s+(?:I|we)\s+(?:help|assist)(?:\s+you)?[.?!]*|"
    r"Is\s+there\s+anything\s+else\s+(?:you\s+need(?:\s+to\s+know)?|(?:I|we)\s+can\s+(?:help|assist)\s+with)[.?!]*|"
    r"Please\s+let\s+us\s+know\s+if\s+you\s+need\s+anything\s+else[.?!]*|"
    r"Let\s+me\s+know\s+if\s+you\s+need\s+anything\s+else[.?!]*)\s*$",
    re.IGNORECASE,
)

_FOLLOWUP_ANAPHORA_TOKENS: Final[frozenset[str]] = frozenset(
    {"that", "it", "this", "then", "also", "same", "instead", "more", "details"}
)
_FOLLOWUP_PHRASES: tuple[str, ...] = ("what about", "how about", "same time", "and tomorrow")

_SYSTEM_PROMPT = """You ARE the recipient replying personally to the sender, NOT an AI assistant.
Return ONLY a valid single-line JSON object with exact keys: intent, sentiment, urgency, formal_reply, friendly_reply, short_reply.
Valid intent values: greeting, meeting_request, help_request, general_inquiry, complaint, thanks, acknowledgement.
Valid sentiment values: positive, neutral, negative.
Valid urgency values: low, medium, high.

Strict Rules:
1. ENGLISH & GRAMMAR: Write formal_reply, friendly_reply, and short_reply strictly in plain, complete ASCII English sentences (every sentence must have an explicit subject like "I", "We", "Please", "You", or "Hello"; zero Hindi/Marathi Devanagari script). NEVER start with subjectless fragments ("Checking now,", "Confirming,", "Will reply", "Glad to help!") or idioms ("on hand", "works for me", "feel free", "get back to you"). Write "I will reply to you" or "I will let you know" instead of "get back to you". Always write as the recipient ("I", "my", "we") addressing the sender ("you", "your").
2. ROLE & INTENT ACCURACY: "Msg" is written TO you by the sender. Directly answer the sender's actual request or question; never reverse roles:
   - If the sender asks for YOUR fee, status, timing, or address/contact number, NEVER say you lack "your" details and NEVER ask the sender to provide them. Say you do not have the updated details right here and will check and share them with the sender shortly.
3. ZERO FABRICATION: Rely ONLY on "Known facts" when provided. When "No personal notes provided", or when "Known facts" does not cover a question:
   - NEVER claim an office, shop, or service is open or closed today.
   - NEVER invent timings, hours, fees, prices, discounts, addresses, or dates.
   - NEVER confirm, book, or promise to schedule bookings/appointments/visits ("I am free", "I will book it", "schedule your appointment", "confirm your appointment"); instead offer to check availability for the requested date/time and reply soon.
   - If notes say a day is Closed, NEVER claim it is open on that day.
4. DISTINCT TONES: All three replies MUST be meaningfully different in wording and length:
   - formal_reply: Polite, respectful complete sentence(s) without contractions (12-26 words).
   - friendly_reply: Warm, approachable greeting and clear reassurance phrased differently from formal_reply (10-22 words).
   - short_reply: Brief, complete direct sentence strictly shorter than formal_reply and friendly_reply (5-12 words).
5. THANKS & GREETINGS: For thanks or greetings, reply warmly using complete sentences ("You are very welcome. It was a pleasure to help you.") without unnecessary follow-up questions.
6. INTENT CHOICE & TOMORROW NOTE: Questions about office status, timings, fees, or details are "general_inquiry"; scheduling calls/visits/appointments is "meeting_request". When a Tomorrow note is present, say "tomorrow" and never guess another weekday."""

_FEW_SHOT_MESSAGES: tuple[dict[str, str], ...] = (
    {
        "role": "user",
        "content": (
            "Today is Monday, 07 Dec 2026.\n"
            "Tone: Friendly | Sender Lang: Hindi\n"
            "No personal notes provided.\n"
            "Msg: Hello, is your office open today?"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "intent": "general_inquiry",
                "sentiment": "neutral",
                "urgency": "low",
                "formal_reply": (
                    "Thank you for asking. I do not have today's office status right now, "
                    "so please wait while I check and reply shortly."
                ),
                "friendly_reply": (
                    "Hello! I will check whether the office is open today and let you know soon."
                ),
                "short_reply": "Please wait; I will confirm today's office status soon.",
            },
            separators=(",", ":"),
        ),
    },
    {
        "role": "user",
        "content": (
            "Today is Thursday, 03 Dec 2026.\n"
            "Tone: Friendly | Sender Lang: Marathi\n"
            "Known facts:\n- [Schedule] Weekday morning sessions are open; closed on public holidays\n"
            "Msg: Hello, are morning sessions open on weekdays?"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "intent": "general_inquiry",
                "sentiment": "neutral",
                "urgency": "low",
                "formal_reply": (
                    "Thank you for your inquiry. Weekday morning sessions are open, "
                    "and we remain closed on public holidays."
                ),
                "friendly_reply": (
                    "Hello! Yes, morning sessions are open on weekdays except public holidays."
                ),
                "short_reply": "Yes, weekday morning sessions are open.",
            },
            separators=(",", ":"),
        ),
    },
    {
        "role": "user",
        "content": (
            "Today is Thursday, 03 Dec 2026. Tomorrow is Friday, 04 Dec 2026.\n"
            "Tone: Friendly | Sender Lang: English\n"
            "No personal notes provided.\n"
            "Msg: How much is the course fee and can I book an appointment tomorrow at 4 PM?"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "intent": "meeting_request",
                "sentiment": "neutral",
                "urgency": "medium",
                "formal_reply": (
                    "Thank you for your inquiry. I will check the fee details and tomorrow's "
                    "4 PM availability before confirming with you shortly."
                ),
                "friendly_reply": (
                    "Hello! Please wait while I check the fee and whether tomorrow at 4 PM is available."
                ),
                "short_reply": "Please wait; I will check the fee and 4 PM availability soon.",
            },
            separators=(",", ":"),
        ),
    },
)


def _build_date_context(
    english_message: str,
    now: datetime | None = None,
) -> str:
    """Format local current date/weekday and resolve 'tomorrow' deterministically."""
    current = now if now is not None else datetime.now().astimezone()
    today_line = f"Today is {current.strftime('%A, %d %b %Y')}."
    if "tomorrow" not in english_message.lower():
        return today_line

    tomorrow = current + timedelta(days=1)
    return (
        f"{today_line} Tomorrow is {tomorrow.strftime('%A, %d %b %Y')}; "
        "say 'tomorrow' and do not guess another weekday."
    )


def _should_include_history(
    english_message: str,
    history: Sequence[ConversationTurn],
) -> bool:
    """Include recent memory only when the incoming message is a short follow-up."""
    if not history:
        return False
    lowered = english_message.strip().lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    if len(words) <= 3:
        return True
    if len(words) <= 9 and (
        any(tok in _FOLLOWUP_ANAPHORA_TOKENS for tok in words)
        or any(phrase in lowered for phrase in _FOLLOWUP_PHRASES)
    ):
        return True
    return False


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output."""
    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(candidate[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in LLM response.")


def _sanitize_owner_reply(reply: str) -> str:
    """Enforce owner perspective, subject completion, and strip trailing filler phrases."""
    cleaned = _TRAILING_FILLER_RE.sub("", reply.strip()).strip()
    cleaned = re.sub(r"\bYour\s+(shop|store)\b", r"Our \1", cleaned)
    cleaned = re.sub(r"\byour\s+(shop|store)\b", r"our \1", cleaned)
    cleaned = re.sub(
        r"^(Checking|Confirming|Verifying|Reviewing)\s+now,\s*will\s+",
        lambda m: f"I am {m.group(1).lower()} now and will ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^(Checking|Confirming|Verifying|Reviewing)\s+(?=(?:this|that|the|my|our|today|tomorrow|whether|if|your|[A-Za-z0-9]{2,}))",
        lambda m: f"I am {m.group(1).lower()} ",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned or reply.strip()


def append_owner_signature(reply: str, owner_name: str) -> str:
    """Attach the optional signature cleanly when provided; omit sign-off when blank."""
    signature = owner_name.strip()
    cleaned = _sanitize_owner_reply(reply)

    lowered = cleaned.lower()
    owner_first_token = signature.split()[0].lower() if signature else ""
    if signature and lowered.endswith(signature.lower()):
        cleaned = cleaned[: len(cleaned) - len(signature)].rstrip(" —-–,\n")
    else:
        match = _TRAILING_SIGNOFF_RE.search(cleaned)
        if match:
            tail = match.group(0).lower()
            if (owner_first_token and owner_first_token in tail) or "owner" in tail:
                cleaned = cleaned[: match.start()].rstrip()

    if cleaned and cleaned[-1] not in ".!?":
        cleaned = f"{cleaned}."
    if not signature:
        return cleaned
    return f"{cleaned} — {signature}"


def apply_signature_to_analysis(
    analysis: LLMAnalysis,
    owner_name: str,
) -> LLMAnalysis:
    """Attach the owner signature deterministically to all three reply drafts."""
    return analysis.model_copy(
        update={
            "formal_reply": append_owner_signature(analysis.formal_reply, owner_name),
            "friendly_reply": append_owner_signature(analysis.friendly_reply, owner_name),
            "short_reply": append_owner_signature(analysis.short_reply, owner_name),
        }
    )


def _infer_fallback_intent(english_message: str) -> IntentType:
    """Heuristically classify message intent when LLM output falls back."""
    lowered = english_message.strip().lower()
    if not lowered:
        return "general_inquiry"
    if any(w in lowered for w in ("thank you", "thanks", "grateful", "appreciate")):
        if "?" not in lowered:
            return "thanks"
    if any(w in lowered for w in ("broken", "not working", "not turning on", "error", "issue", "problem", "stopped", "help")):
        if "complaint" in lowered or "late" in lowered or "delay" in lowered or "stuck" in lowered:
            return "complaint"
        return "help_request"
    if any(w in lowered for w in ("not received", "complaint", "bad ", "damaged", "delay", "stuck")):
        return "complaint"
    if any(w in lowered for w in ("meeting", "call", "meet", "reschedule", "appointment", "book", "visit")):
        return "meeting_request"
    if any(w in lowered for w in ("good morning", "good evening", "how are you", "hello", "hi", "namaste")) and "?" not in lowered and len(lowered.split()) <= 6:
        return "greeting"
    return "general_inquiry"


def build_fallback_analysis(
    owner_name: str,
    reason: str,
    english_message: str = "",
) -> LLMAnalysis:
    """Return a deterministic, non-fabricating, tone-distinct fallback analysis."""
    intent = _infer_fallback_intent(english_message)
    lowered = english_message.strip().lower()
    urgency = "medium" if intent in ("help_request", "complaint", "meeting_request") else "low"
    sentiment = "positive" if intent == "thanks" else ("negative" if intent == "complaint" else "neutral")

    is_info_question = "?" in lowered or any(
        k in lowered
        for k in (
            "open", "closed", "timing", "hour", "fee", "price", "cost",
            "available", "free", "appointment", "book", "when", "how much",
            "what time", "address", "schedule",
        )
    )

    if intent == "thanks":
        formal = "You are very welcome. It was a pleasure to help you."
        friendly = "Happy I could help! Please feel free to message me anytime."
        short = "You are welcome!"
    elif intent == "greeting":
        formal = "Hello. Thank you for reaching out today. How may I help you?"
        friendly = "Hi! Nice to hear from you. How can I help today?"
        short = "Hello! How can I help today?"
    elif is_info_question or intent == "meeting_request":
        formal = (
            "Thank you for your inquiry. I will verify those details and "
            "reply to you shortly."
        )
        friendly = (
            "Hello! Thanks for asking. Please wait a moment; I will check "
            "and update you soon."
        )
        short = "Please wait; I will check and reply soon."
    elif intent in ("help_request", "complaint"):
        formal = (
            "Thank you for letting me know about this issue. I have received "
            "your message and will review it shortly."
        )
        friendly = (
            "Hello! Sorry to hear about this issue. Please wait while I check "
            "and assist you soon."
        )
        short = "I have received this and will check soon."
    else:
        formal = (
            "Thank you for your message. I have received your note and will reply shortly."
        )
        friendly = (
            "Hi! Thanks for writing in. I received your message and will reply soon!"
        )
        short = "Thanks for your message. I will reply soon."

    base = LLMAnalysis(
        intent=intent,
        sentiment=sentiment,
        urgency=urgency,
        formal_reply=formal,
        friendly_reply=friendly,
        short_reply=short,
        used_fallback=True,
        warning=reason,
    )
    return apply_signature_to_analysis(base, owner_name)


_PLACEHOLDER_LEAK_RE = re.compile(
    r"(?:<formal|<warm|<concise|no\s+personal\s+notes|known\s+facts:|sender\s+lang:|"
    r"tomorrow\s+note|valid\s+intent\s+values|greeting\|meeting_request)",
    re.IGNORECASE,
)
_BANNED_TOPIC_DRIFT_RE = re.compile(
    r"\b(?:sun\s+rises|weather\s+forecast|been\s+arrested|as\s+an\s+ai\s+assistant)\b",
    re.IGNORECASE,
)
_REPEAT_WORD_RUN_RE = re.compile(r"\b([a-z]{2,})(?:\s+\1){2,}\b", re.IGNORECASE)
_TIME_TOKEN_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?=\W|$)",
    re.IGNORECASE,
)
_BARE_HOUR_PHRASE_RE = re.compile(r"\b(?:until|till|at|from|by)\s+(\d{1,2})(?::(\d{2}))?\b", re.IGNORECASE)
_CURRENCY_TOKEN_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|€)\s*(\d+(?:,\d+)*(?:\.\d+)?)|\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rupees|rs\.?|inr)\b",
    re.IGNORECASE,
)
_HEDGED_CHECK_CLAUSE_RE = re.compile(
    r"\b(?:not\s+sure|unsure|uncertain|don'?t\s+know|do\s+not\s+know|"
    r"check|confirm|verify|see|ask|know|tell\s+you|find\s+out|let\s+you\s+know|"
    r"looking\s+into)\s+(?:whether|if|when)\b[^.?!]*",
    re.IGNORECASE,
)
_UNHEDGED_OPEN_ASSERTION_RE = re.compile(
    r"(?:\b(?:our|my|the)?\s*(?:office|shop|store|clinic|school|center|centre|service|we|it|morning\s+sessions?|sessions?)\s+"
    r"(?:is|are|will\s+be|remain[s]?)\s+(?:currently\s+|now\s+)?open\b|"
    r"\byes,?\s+(?:our|we|the\s+\w+)\s+(?:is|are)\s+open\b|"
    r"\b(?:office|shop|store)\s+open\s+(?:today|now|tomorrow)\b)",
    re.IGNORECASE,
)
_UNHEDGED_CLOSED_ASSERTION_RE = re.compile(
    r"(?:\b(?:our|my|the)?\s*(?:office|shop|store|clinic|school|center|centre|service|we|it|morning\s+sessions?|sessions?)\s+"
    r"(?:is|are|will\s+be|remain[s]?)\s+(?:currently\s+|now\s+)?(?:closed|shut)\b|"
    r"\b(?:office|shop|store)\s+closed\s+(?:today|now|tomorrow)\b|"
    r"\bnot\s+open\s+today\b|\bclosed\s+today\b)",
    re.IGNORECASE,
)
_UNHEDGED_COMMITMENT_RE = re.compile(
    r"\b(?:i\s+am\s+free|i'?m\s+free|i\s+can\s+come|i\s+will\s+come|i'?ll\s+be\s+there|"
    r"works\s+for\s+me|i\s+will\s+(?:book|schedule|confirm|arrange|set\s+up)\s+"
    r"(?:your\s+|an?\s+|the\s+)?(?:[\w']+\s+){0,4}?(?:appointment|meeting|slot|call|visit|session)|"
    r"(?:and\s+)?(?:book|schedule|confirm)\s+(?:your|for)\s+(?:[\w']+\s+){0,4}?(?:appointment|meeting|slot)|"
    r"(?:your\s+)?(?:appointment|meeting|booking|slot)\s+(?:is|has\s+been)\s+(?:booked|scheduled|confirmed)|"
    r"booking\s+your\s+appointment)\b",
    re.IGNORECASE,
)
_ROLE_REVERSAL_QUESTION_RE = re.compile(
    r"\b(?:what\s+is\s+the\s+(?:fee|price|cost|rate|charge|charges)|"
    r"how\s+much\s+is\s+the\s+(?:fee|price|cost)|"
    r"(?:please\s+)?(?:let\s+me\s+know|tell\s+me|share)\s+the\s+(?:fee|price|cost)\b)",
    re.IGNORECASE,
)
_CUSTOMER_ASKS_FEE_RE = re.compile(
    r"\b(?:how\s+much\s+(?:is|does|will|are)|what\s+is\s+the\s+(?:fee|price|cost|charge|charges|rate)|"
    r"fee\s+for|fees\s+for|cost\s+of|price\s+of)\b",
    re.IGNORECASE,
)
_CUSTOMER_ASKS_CONTACT_RE = re.compile(
    r"(?:\b(?:can\s+i\s+get|could\s+i\s+(?:get|have)|what\s+is|share|send|provide)\s+"
    r"(?:your|the)\s+(?:new\s+|updated\s+)?(?:address|contact\s+number|phone\s+number|number|location|email)\b|"
    r"\b(?:your|the)\s+(?:new\s+)?(?:address|contact\s+number|phone\s+number)\b[^.?!]*\?)",
    re.IGNORECASE,
)
_ROLE_REVERSAL_CONTACT_RE = re.compile(
    r"(?:\b(?:don'?t|do\s+not)\s+have\s+your\s+(?:current\s+|new\s+|updated\s+)?(?:address|contact|phone|number)\b|"
    r"\b(?:could\s+you\s+|please\s+)?(?:provide|share|send|give)\s+(?:me\s+)?(?:your\s+(?:address|contact|phone|number)|them)\b)",
    re.IGNORECASE,
)
_NOTES_HOURS_OR_OPEN_RE = re.compile(
    r"\b(?:open|available)\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
    re.IGNORECASE,
)
_NOTES_CLOSED_KEYWORDS_RE = re.compile(
    r"\b(?:closed|holiday|holidays|unavailable|shut)\b",
    re.IGNORECASE,
)
_WEEKDAYS: tuple[str, ...] = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
)


def _normalize_reply_for_compare(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _extract_normalized_times(text: str) -> set[str]:
    found: set[str] = set()
    for hr, mins, ampm in _TIME_TOKEN_RE.findall(text):
        m = mins or "00"
        meridiem = ampm.replace(".", "").lower()
        found.add(f"{int(hr)}:{m}{meridiem}")
        if m == "00":
            found.add(f"{int(hr)}{meridiem}")
    return found


def _extract_currency_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for a, b in _CURRENCY_TOKEN_RE.findall(text):
        raw = (a or b).replace(",", "").strip()
        if raw:
            nums.add(raw)
    return nums


def _validate_semantic_and_grounding(
    analysis: LLMAnalysis,
    english_message: str,
    relevant_notes: str,
) -> list[str]:
    """Validate script purity, distinctness, relevance, and zero factual fabrication."""
    issues: list[str] = []
    replies = [analysis.formal_reply, analysis.friendly_reply, analysis.short_reply]
    labels = ("formal_reply", "friendly_reply", "short_reply")

    msg_lower = english_message.lower()
    notes_lower = relevant_notes.lower()
    has_notes = bool(relevant_notes.strip())

    allowed_times = _extract_normalized_times(f"{english_message}\n{relevant_notes}")
    explicit_bare_hours = {
        str(int(hr))
        for hr in re.findall(r"\bat\s+(\d{1,2})\b", f"{english_message}\n{relevant_notes}", re.IGNORECASE)
    }
    raw_nums = re.findall(r"\b\d+(?:\.\d+)?\b", f"{english_message}\n{relevant_notes}".replace(",", ""))
    allowed_numbers = set(raw_nums)
    for num_tok in raw_nums:
        if num_tok.isdigit():
            allowed_numbers.add(str(int(num_tok)))
    allowed_currency = _extract_currency_numbers(f"{english_message}\n{relevant_notes}")

    notes_has_open_or_hours = bool(_NOTES_HOURS_OR_OPEN_RE.search(notes_lower))
    notes_has_closed = bool(_NOTES_CLOSED_KEYWORDS_RE.search(notes_lower))
    notes_lines = [line.strip().lower() for line in relevant_notes.splitlines() if line.strip()]
    target_days_in_msg_or_notes = [day for day in _WEEKDAYS if day in msg_lower]
    contradictory_closed_days = {
        day
        for day in _WEEKDAYS
        if any(
            day in line and _NOTES_CLOSED_KEYWORDS_RE.search(line) and not _NOTES_HOURS_OR_OPEN_RE.search(line)
            for line in notes_lines
        )
    }

    normalized_bodies: list[str] = []
    for label, reply in zip(labels, replies, strict=True):
        if _DEVANAGARI_RE.search(reply):
            issues.append(f"{label} must be ASCII English without Devanagari script")
        if not _LATIN_ALPHA_RE.search(reply):
            issues.append(f"{label} contains no English words")
        if re.match(r"^(?:checking|confirming|verifying|reviewing)\b", reply.strip(), re.IGNORECASE):
            issues.append(f"{label} starts with a subjectless fragment; use complete 'I will...' sentence")
        if _PLACEHOLDER_LEAK_RE.search(reply):
            issues.append(f"{label} leaked template or prompt instruction text")
        if _BANNED_TOPIC_DRIFT_RE.search(reply) and not _BANNED_TOPIC_DRIFT_RE.search(english_message):
            issues.append(f"{label} drifted to unrelated hallucinated content")

        words = re.findall(r"[a-z0-9']+", reply.lower())
        if _REPEAT_WORD_RUN_RE.search(reply):
            issues.append(f"{label} has degenerate repeated words")
        elif len(words) >= 8 and (len(set(words)) / len(words)) < 0.45:
            issues.append(f"{label} has overly repetitive phrasing")

        normalized_bodies.append(_normalize_reply_for_compare(reply))

        # Check for invented clock times or currency amounts absent from message and notes.
        for hr, mins, ampm in _TIME_TOKEN_RE.findall(reply):
            hr_int = int(hr)
            m = mins or "00"
            meridiem = ampm.replace(".", "").lower()
            norm_t = f"{hr_int}:{m}{meridiem}"
            alt_t = f"{hr_int}{meridiem}" if m == "00" else norm_t
            opp = "pm" if meridiem == "am" else "am"
            opp_t = f"{hr_int}:{m}{opp}"
            opp_alt = f"{hr_int}{opp}" if m == "00" else opp_t
            in_explicit_times = norm_t in allowed_times or alt_t in allowed_times
            in_bare_hr = (
                m == "00"
                and str(hr_int) in explicit_bare_hours
                and opp_t not in allowed_times
                and opp_alt not in allowed_times
            )
            if not (in_explicit_times or in_bare_hr):
                issues.append(f"{label} invented unverified time(s): {alt_t}")
        for hr, _mins in _BARE_HOUR_PHRASE_RE.findall(reply):
            if str(int(hr)) not in allowed_numbers:
                issues.append(f"{label} invented unverified hour '{hr}'")
        reply_currency = _extract_currency_numbers(reply)
        ungrounded_curr = reply_currency - allowed_currency - allowed_numbers
        if ungrounded_curr:
            issues.append(
                f"{label} invented unverified amount(s): {', '.join(sorted(ungrounded_curr))}"
            )

        # Check open/closed assertions against notes existence & polarity.
        unhedged = _HEDGED_CHECK_CLAUSE_RE.sub("", reply)
        claims_open = bool(_UNHEDGED_OPEN_ASSERTION_RE.search(unhedged))
        claims_closed = bool(_UNHEDGED_CLOSED_ASSERTION_RE.search(unhedged))
        if claims_open:
            if not has_notes or not notes_has_open_or_hours:
                issues.append(f"{label} asserted open status without supporting owner notes")
            elif target_days_in_msg_or_notes and any(d in contradictory_closed_days for d in target_days_in_msg_or_notes):
                issues.append(f"{label} claimed open on a day marked Closed in owner notes")
            elif any(d in contradictory_closed_days for d in _WEEKDAYS if d in reply.lower()):
                issues.append(f"{label} claimed open on a day marked Closed in owner notes")
        if claims_closed:
            if not has_notes or not notes_has_closed:
                issues.append(f"{label} asserted closed status without supporting owner notes")

        # When no personal notes exist, do not fabricate unconditional commitments/bookings.
        if not has_notes and _UNHEDGED_COMMITMENT_RE.search(unhedged):
            issues.append(f"{label} confirmed availability/appointment without owner notes")

        # Catch reversed role when customer asked for fee/price/cost or owner's contact/address.
        if _CUSTOMER_ASKS_FEE_RE.search(msg_lower) and _ROLE_REVERSAL_QUESTION_RE.search(reply):
            issues.append(f"{label} reversed roles by asking the sender for the fee/price")
        if (
            _CUSTOMER_ASKS_CONTACT_RE.search(msg_lower)
            and _ROLE_REVERSAL_CONTACT_RE.search(reply)
            and "within 3 km" not in notes_lower
            and "pincode" not in notes_lower
        ):
            issues.append(f"{label} reversed roles by asking the sender for contact/address details")

    # Distinctness across the three tones.
    if (
        normalized_bodies[0] == normalized_bodies[1]
        or normalized_bodies[1] == normalized_bodies[2]
        or normalized_bodies[0] == normalized_bodies[2]
    ):
        issues.append("formal_reply, friendly_reply, and short_reply must not be identical")
    else:
        for i, j in ((0, 1), (1, 2), (0, 2)):
            if SequenceMatcher(None, normalized_bodies[i], normalized_bodies[j]).ratio() >= 0.92:
                issues.append(f"{labels[i]} and {labels[j]} are too similar and must differ clearly")
                break

    if english_message.strip():
        short_len = len(re.findall(r"\w+", analysis.short_reply))
        formal_len = len(re.findall(r"\w+", analysis.formal_reply))
        friendly_len = len(re.findall(r"\w+", analysis.friendly_reply))
        if short_len > 14 and short_len > max(formal_len, friendly_len):
            issues.append("short_reply should be concisely shorter than formal/friendly replies")

        if (
            "?" in english_message
            and analysis.intent in ("thanks", "acknowledgement")
            and not any(w in msg_lower for w in ("thank you", "thanks"))
        ):
            issues.append(f"intent '{analysis.intent}' mismatches an inquisitive question")

    return issues


class OllamaLLMClient:
    """Client for running qwen2.5:3b locally via Ollama's HTTP chat API."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model_name: str = OLLAMA_MODEL_NAME,
        timeout_seconds: float = OLLAMA_TIMEOUT_SECONDS,
        temperature: float = OLLAMA_TEMPERATURE,
        keep_alive: str = OLLAMA_KEEP_ALIVE,
        num_ctx: int = OLLAMA_NUM_CTX,
        num_predict: int = OLLAMA_NUM_PREDICT,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self._client = client
        self._owned_client: httpx.Client | None = None
        self._translit_cache: dict[str, str] = {}
        self._romanized_en_cache: dict[str, str] = {}

    def _post_plain_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens,
            },
        }
        with self._get_client() as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        raw = data.get("message", {}).get("content", "")
        if not isinstance(raw, str):
            return ""
        return raw.strip().strip('"').strip("'").strip()

    def transliterate_to_devanagari(self, romanized_text: str) -> tuple[str, bool]:
        """Convert Romanized Hindi/Marathi/Hinglish to strict Devanagari via Ollama (temp=0, cached).

        Rejects outputs containing Latin, Cyrillic, or any non-Devanagari letters and
        retries up to 2 times. Digits and punctuation are allowed. Returns
        ``("", False)`` when Ollama is unreachable, or ``("", True)`` if purity fails.
        """
        cleaned = romanized_text.strip()
        if not cleaned:
            return "", True
        cached = self._translit_cache.get(cleaned)
        if cached is not None:
            return cached, True

        max_tokens = min(384, max(80, len(cleaned) * 3))
        prompts = [
            (
                "Convert EVERY word in this Romanized Hindi, Marathi, or Hinglish text into pure Devanagari script. "
                "Write foreign/English words phonetically in Devanagari too (never output a-z, A-Z, Cyrillic, or any "
                "non-Devanagari letters). Digits and punctuation are fine. Output ONLY the Devanagari text."
            ),
            (
                "Rewrite the entire message strictly in pure Devanagari script. "
                "Replace every Latin, Cyrillic, or foreign letter with phonetic Devanagari equivalents. "
                "Digits (0-9) and punctuation are allowed. Output ONLY Devanagari text."
            ),
            (
                "CRITICAL: Output ONLY Devanagari Unicode characters, digits (0-9), spaces, and punctuation. "
                "Transliterate any brand, place, or acronym phonetically into Devanagari. Zero non-Devanagari letters."
            ),
        ]

        try:
            for sys_prompt in prompts:
                candidate = self._post_plain_chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": cleaned},
                    ],
                    max_tokens=max_tokens,
                )
                if is_pure_devanagari(candidate):
                    self._translit_cache[cleaned] = candidate
                    return candidate, True
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("Ollama transliteration unavailable (%s).", exc)
            return "", False

        return "", True

    def translate_romanized_to_english(
        self,
        romanized_text: str,
        detected_language_name: str = "",
    ) -> tuple[str, bool]:
        """Translate Romanized Hindi/Marathi/Hinglish directly to plain English (temp=0, cached).

        Returns ``(english_translation, ollama_online)``. If Ollama outputs UNCLEAR or empty,
        returns ``("", True)``; if Ollama is offline, returns ``("", False)`` for graceful fallback.
        """
        cleaned = romanized_text.strip()
        if not cleaned:
            return "", True
        lang_tag = detected_language_name.strip()
        cache_key = f"{lang_tag or 'Romanized'}::{cleaned}"
        cached = self._romanized_en_cache.get(cache_key)
        if cached is not None:
            return cached, True

        max_tokens = min(256, max(64, len(cleaned) * 3))
        lang_clause = (
            f"in Romanized {lang_tag}"
            if lang_tag in ("Marathi", "Hindi")
            else "in Romanized Hindi or Marathi"
        )
        system_prompt = (
            f"Translate this chat message written {lang_clause} faithfully and literally into simple English. "
            "Keep names, numbers, dates, times, URLs, emails, and reference IDs unchanged. "
            "Do not invent unrelated topics (such as weather, sunrise, or greetings) not present in the message. "
            "Output ONLY the English translation."
        )
        try:
            candidate = self._post_plain_chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": cleaned},
                ],
                max_tokens=max_tokens,
            )
            if re.fullmatch(r"unclear[.!?\s]*", candidate, re.IGNORECASE):
                return "", True
            needs_retry = (
                not candidate
                or bool(_DEVANAGARI_RE.search(candidate))
                or not _LATIN_ALPHA_RE.search(candidate)
                or count_untranslated_indic_words(candidate) >= 1
            )
            if needs_retry:
                retry = self._post_plain_chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                f"Translate EVERY {lang_tag or 'Hindi/Marathi'} word accurately into simple, natural English. "
                                "Do not leave Hindi/Marathi words untranslated; keep only personal names, "
                                "numbers, dates, and reference IDs. Output only fluent English."
                            ),
                        },
                        {"role": "user", "content": cleaned},
                    ],
                    max_tokens=max_tokens,
                )
                if re.fullmatch(r"unclear[.!?\s]*", retry, re.IGNORECASE):
                    if not candidate or count_untranslated_indic_words(candidate) >= 1:
                        return "", True
                elif retry and not _DEVANAGARI_RE.search(retry) and _LATIN_ALPHA_RE.search(retry):
                    if (
                        not candidate
                        or bool(_DEVANAGARI_RE.search(candidate))
                        or count_untranslated_indic_words(retry) < count_untranslated_indic_words(candidate)
                    ):
                        candidate = retry
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("Ollama direct Romanized translation unavailable (%s).", exc)
            return "", False

        if (
            candidate
            and not _DEVANAGARI_RE.search(candidate)
            and not re.fullmatch(r"unclear[.!?\s]*", candidate, re.IGNORECASE)
        ):
            self._romanized_en_cache[cache_key] = candidate
            return candidate, True
        return "", True

    def is_available(self) -> bool:
        """Check whether the local Ollama daemon responds and hosts the target model."""
        try:
            with self._get_client() as client:
                response = client.get(f"{self.base_url}/api/tags", timeout=3.0)
                response.raise_for_status()
                models = response.json().get("models", [])
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Ollama health check failed: %s", exc)
            return False

        model_names = {item.get("name", "") for item in models if isinstance(item, dict)}
        base_tag = self.model_name.split(":")[0]
        return self.model_name in model_names or any(
            name.startswith(f"{base_tag}:") for name in model_names
        )

    def warm_up(self) -> bool:
        """Pre-load the Ollama model with identical options so later requests never reload."""
        try:
            self._chat(
                [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": 'Reply with {"status":"ready"}.'},
                ]
            )
            logger.info(
                "Warmed up Ollama model %s (num_ctx=%d).",
                self.model_name,
                self.num_ctx,
            )
            return True
        except (httpx.HTTPError, RuntimeError) as exc:
            logger.info("Ollama warm-up skipped (%s).", exc)
            return False

    def analyze_and_draft(
        self,
        english_message: str,
        detected_language_name: str,
        owner_name: str,
        preferred_tone: ToneLabel,
        faq_text: str,
        history: Sequence[ConversationTurn] = (),
    ) -> LLMAnalysis:
        """Analyze message intent/sentiment/urgency and draft 3 English replies."""
        relevant_notes = retrieve_relevant_notes(
            faq_text,
            english_message,
            top_k=FAQ_RETRIEVAL_TOP_K,
        )
        user_prompt = self._build_user_prompt(
            english_message=english_message,
            detected_language_name=detected_language_name,
            preferred_tone=preferred_tone,
            faq_text=faq_text,
            history=history,
            precomputed_notes=relevant_notes,
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            *_FEW_SHOT_MESSAGES,
            {"role": "user", "content": user_prompt},
        ]

        try:
            raw_reply = self._chat(messages)
        except (httpx.HTTPError, RuntimeError) as exc:
            logger.warning("Ollama unavailable (%s); returning fallback analysis.", exc)
            return build_fallback_analysis(
                owner_name=owner_name,
                reason=(
                    f"Ollama ({self.model_name}) is unavailable at {self.base_url}; "
                    "using safe fallback reply templates."
                ),
                english_message=english_message,
            )

        try:
            return self._parse_and_validate(
                raw_reply,
                owner_name,
                english_message=english_message,
                relevant_notes=relevant_notes,
            )
        except (ValueError, json.JSONDecodeError, ValidationError) as first_err:
            logger.warning("LLM output validation failed (%s); retrying once.", first_err)
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_reply},
                {
                    "role": "user",
                    "content": (
                        f"Your response failed validation: {first_err}. "
                        "Fix all issues: return ONLY valid JSON with keys intent, sentiment, urgency, "
                        "formal_reply, friendly_reply, short_reply in plain complete ASCII English. "
                        "Use ONLY Known facts; if info is missing, politely ask the sender to wait "
                        "while I check and confirm shortly, never invent open/closed status, hours, "
                        "or prices, and make all three tones meaningfully distinct."
                    ),
                },
            ]
            try:
                retry_reply = self._chat(repair_messages)
                return self._parse_and_validate(
                    retry_reply,
                    owner_name,
                    english_message=english_message,
                    relevant_notes=relevant_notes,
                )
            except Exception as second_err:
                logger.error("LLM output retry failed (%s); using fallback.", second_err)
                return build_fallback_analysis(
                    owner_name=owner_name,
                    reason=(
                        "LLM output failed strict validation after retry; "
                        "showing safe non-fabricating fallback templates."
                    ),
                    english_message=english_message,
                )

    def _build_user_prompt(
        self,
        english_message: str,
        detected_language_name: str,
        preferred_tone: ToneLabel,
        faq_text: str,
        history: Sequence[ConversationTurn],
        precomputed_notes: str | None = None,
    ) -> str:
        relevant_notes = (
            precomputed_notes
            if precomputed_notes is not None
            else retrieve_relevant_notes(
                faq_text,
                english_message,
                top_k=FAQ_RETRIEVAL_TOP_K,
            )
        )
        parts = [
            _build_date_context(english_message),
            f"Tone: {preferred_tone} | Sender Lang: {detected_language_name}",
        ]
        if relevant_notes:
            parts.append(f"Known facts:\n{relevant_notes}")
            if notes_mention_visit_slots(faq_text):
                parts.append(
                    "Note: Enforce the visit time slots and distance limit stated in Known facts; "
                    "ask for address or pincode only if needed."
                )
        else:
            parts.append("No personal notes provided.")

        if _should_include_history(english_message, history):
            recent_turns = list(history)[-4:]
            history_block = "\n".join(
                f"- {turn.role.capitalize()}: {turn.english_text}"
                for turn in recent_turns
            )
            parts.append(f"Previous turns:\n{history_block}")

        parts.append(f"Msg: {english_message}")
        return "\n".join(parts)

    def _build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Build /api/chat payload with identical options across warm-up and chat calls."""
        return {
            "model": self.model_name,
            "messages": messages,
            "format": "json",
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }

    def _chat(self, messages: list[dict[str, str]]) -> str:
        payload = self._build_payload(messages)
        with self._get_client() as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

        content = data.get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Empty content returned by Ollama /api/chat.")
        return content

    def _parse_and_validate(
        self,
        raw_text: str,
        owner_name: str,
        english_message: str = "",
        relevant_notes: str = "",
    ) -> LLMAnalysis:
        payload = extract_json_object(raw_text)
        raw_analysis = LLMAnalysis.model_validate(payload)
        analysis = raw_analysis.model_copy(
            update={
                "formal_reply": _sanitize_owner_reply(raw_analysis.formal_reply),
                "friendly_reply": _sanitize_owner_reply(raw_analysis.friendly_reply),
                "short_reply": _sanitize_owner_reply(raw_analysis.short_reply),
            }
        )
        semantic_issues = _validate_semantic_and_grounding(
            analysis,
            english_message=english_message,
            relevant_notes=relevant_notes,
        )
        if semantic_issues:
            raise ValueError("; ".join(semantic_issues))
        return apply_signature_to_analysis(analysis, owner_name)

    def _get_client(self) -> _ClientContext:
        if self._client is not None:
            return _ClientContext(self._client)
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.Client(timeout=self.timeout_seconds)
        return _ClientContext(self._owned_client)


class _ClientContext:
    """Context manager reusing an injected or pooled httpx.Client across Ollama requests."""

    def __init__(self, shared_client: httpx.Client) -> None:
        self._shared = shared_client

    def __enter__(self) -> httpx.Client:
        return self._shared

    def __exit__(self, *args: object) -> None:
        return None
