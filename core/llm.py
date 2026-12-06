"""Local Ollama LLM client, prompt engineering, and strict JSON validation."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timedelta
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
from core.schemas import ConversationTurn, LLMAnalysis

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
        "mazya", "udya", "aaj", "baje", "wajta", "wajale", "rupaye",
        "gaya", "gayi", "gaye", "lai", "bhej", "pathva", "pathavla",
        "pichle", "mahine", "mahin", "tarikh", "krupaya", "kripya",
        "milni", "karaychi", "sandhyakali", "sakali", "dupari",
        "ghyaychi", "ghyaycha", "ghyayche", "sutti", "chhutti", "paus",
        "jevan", "jevanala", "bhetaycha", "yenar", "tumhi", "tumhala",
        "amhi", "kalva", "aahat", "padtoy", "peene", "ghari",
        "chhatri", "bhava", "banavle",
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

_SYSTEM_PROMPT = """You ARE the recipient replying personally to the sender, NOT an AI assistant. Return ONLY compact single-line JSON:
{"intent":"greeting|meeting_request|help_request|general_inquiry|complaint|thanks|acknowledgement","sentiment":"positive|neutral|negative","urgency":"low|medium|high","formal_reply":"<formal English, <=25 words, max 2 short sentences>","friendly_reply":"<warm English, <=25 words, max 2 short sentences>","short_reply":"<concise English, <=12 words>"}

Rules:
1. CRITICAL: Write ALL replies in ASCII English only (zero Hindi/Marathi/Devanagari script). Always reply in first person ("I"/"my"/"we").
2. Handle greetings ("greeting" for hello/good morning/how are you), meetings, help, trips, general questions, complaints, and thanks naturally.
3. Use "Known facts" ONLY when provided. When "No personal notes provided", you do NOT know schedules, addresses, prices, or availability: NEVER say "I am free", "I'll be there", "right away", or "I can't share addresses"—instead say I will check and confirm shortly, or ask one helpful clarifying question. Never invent prices/times or ask for card details/passwords.
4. For thanks or greetings, reply warmly without unnecessary follow-up questions.
5. If "tomorrow" is discussed, use the Tomorrow note and say "tomorrow"—never guess another weekday."""

_FEW_SHOT_MESSAGES: tuple[dict[str, str], ...] = (
    {
        "role": "user",
        "content": (
            "Today is Thursday, 03 Dec 2026. Tomorrow is Friday, 04 Dec 2026.\n"
            "Tone: Friendly | Sender Lang: Mixed: English + Marathi\n"
            "No personal notes provided.\n"
            "Msg: Hi, I want to meet tomorrow. Are you free in the evening?"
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
                    "Hello. I will check my schedule for tomorrow evening and confirm shortly. "
                    "What time works best for you?"
                ),
                "friendly_reply": (
                    "Hi! Let me check my availability for tomorrow evening and confirm soon. "
                    "What time did you have in mind?"
                ),
                "short_reply": "Let me check tomorrow evening and confirm soon. What time works?",
            },
            separators=(",", ":"),
        ),
    },
    {
        "role": "user",
        "content": (
            "Today is Thursday, 03 Dec 2026.\n"
            "Tone: Friendly | Sender Lang: Hindi\n"
            "No personal notes provided.\n"
            "Msg: Can you send me your address?"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "intent": "help_request",
                "sentiment": "neutral",
                "urgency": "low",
                "formal_reply": "Certainly, I will send you my address shortly.",
                "friendly_reply": "Sure, I will share my address with you in a moment!",
                "short_reply": "Sure, I will send the address shortly.",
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
    if len(words) <= 5:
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
    """Enforce owner perspective and strip trailing conversational filler phrases."""
    cleaned = _TRAILING_FILLER_RE.sub("", reply.strip()).strip()
    cleaned = re.sub(r"\bYour\s+(shop|store)\b", r"Our \1", cleaned)
    cleaned = re.sub(r"\byour\s+(shop|store)\b", r"our \1", cleaned)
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


def build_fallback_analysis(owner_name: str, reason: str) -> LLMAnalysis:
    """Return a deterministic safe fallback when Ollama is offline or output fails."""
    base = LLMAnalysis(
        intent="general_inquiry",
        sentiment="neutral",
        urgency="medium",
        formal_reply=(
            "Thank you for your message. I have received your note and will reply shortly."
        ),
        friendly_reply=(
            "Hi! Thanks for writing in. I got your message and will get back to you soon!"
        ),
        short_reply="Thanks for your message. I will get back to you soon.",
        used_fallback=True,
        warning=reason,
    )
    return apply_signature_to_analysis(base, owner_name)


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

        max_tokens = max(200, min(512, len(cleaned) * 3))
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

        max_tokens = max(200, min(512, len(cleaned) * 3))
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
        user_prompt = self._build_user_prompt(
            english_message=english_message,
            detected_language_name=detected_language_name,
            preferred_tone=preferred_tone,
            faq_text=faq_text,
            history=history,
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
            )

        try:
            return self._parse_and_validate(raw_reply, owner_name)
        except (ValueError, json.JSONDecodeError, ValidationError) as first_err:
            logger.warning("LLM JSON validation failed (%s); retrying once.", first_err)
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_reply},
                {
                    "role": "user",
                    "content": (
                        f"Your response failed JSON schema validation: {first_err}. "
                        "Return ONLY a valid JSON object with keys: intent, sentiment, "
                        "urgency, formal_reply, friendly_reply, short_reply."
                    ),
                },
            ]
            try:
                retry_reply = self._chat(repair_messages)
                return self._parse_and_validate(retry_reply, owner_name)
            except Exception as second_err:
                logger.error("LLM JSON retry failed (%s); using fallback.", second_err)
                return build_fallback_analysis(
                    owner_name=owner_name,
                    reason=(
                        "LLM output failed strict JSON validation after retry; "
                        "showing safe fallback templates."
                    ),
                )

    def _build_user_prompt(
        self,
        english_message: str,
        detected_language_name: str,
        preferred_tone: ToneLabel,
        faq_text: str,
        history: Sequence[ConversationTurn],
    ) -> str:
        relevant_notes = retrieve_relevant_notes(
            faq_text,
            english_message,
            top_k=FAQ_RETRIEVAL_TOP_K,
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

    def _parse_and_validate(self, raw_text: str, owner_name: str) -> LLMAnalysis:
        payload = extract_json_object(raw_text)
        analysis = LLMAnalysis.model_validate(payload)
        for reply_field in (
            analysis.formal_reply,
            analysis.friendly_reply,
            analysis.short_reply,
        ):
            if _DEVANAGARI_RE.search(reply_field):
                raise ValueError(
                    "Reply fields must be written strictly in English (ASCII), not Devanagari."
                )
        return apply_signature_to_analysis(analysis, owner_name)

    def _get_client(self) -> _ClientContext:
        return _ClientContext(self._client, self.timeout_seconds)


class _ClientContext:
    """Context manager reusing an injected httpx.Client or creating a short-lived one."""

    def __init__(self, injected: httpx.Client | None, timeout: float) -> None:
        self._injected = injected
        self._timeout = timeout
        self._owned: httpx.Client | None = None

    def __enter__(self) -> httpx.Client:
        if self._injected is not None:
            return self._injected
        self._owned = httpx.Client(timeout=self._timeout)
        return self._owned

    def __exit__(self, *args: object) -> None:
        if self._owned is not None:
            self._owned.close()
