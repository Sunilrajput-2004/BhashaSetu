"""Pydantic v2 data contracts for the BhashaSetu pipeline."""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import LanguageCode, ToneLabel

SentimentType = Literal["positive", "neutral", "negative"]
UrgencyType = Literal["low", "medium", "high"]
TranslationConfidenceLevel = Literal["High", "Medium", "Low"]
IntentType = Literal[
    "greeting",
    "meeting_request",
    "help_request",
    "general_inquiry",
    "complaint",
    "thanks",
    "acknowledgement",
]

ALLOWED_INTENTS: Final[frozenset[str]] = frozenset(
    {
        "greeting",
        "meeting_request",
        "help_request",
        "general_inquiry",
        "complaint",
        "thanks",
        "acknowledgement",
    }
)


class DetectionResult(BaseModel):
    """Output of the hybrid language detection stage."""

    model_config = ConfigDict(frozen=True)

    language: LanguageCode
    language_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_romanized: bool = False
    is_short_message: bool = False
    is_low_confidence: bool = False
    is_mixed: bool = False
    detected_languages: list[LanguageCode] = Field(default_factory=list)
    mixed_label: str | None = None
    method: str
    warnings: list[str] = Field(default_factory=list)


class LLMAnalysis(BaseModel):
    """Strict structured output expected from the local LLM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    intent: IntentType
    sentiment: SentimentType
    urgency: UrgencyType
    formal_reply: str = Field(min_length=1)
    friendly_reply: str = Field(min_length=1)
    short_reply: str = Field(min_length=1)
    used_fallback: bool = False
    warning: str | None = None

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: object) -> str:
        normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in ALLOWED_INTENTS:
            return normalized
        alias_map = {
            "small_talk": "greeting",
            "hello": "greeting",
            "hi": "greeting",
            "meeting": "meeting_request",
            "schedule": "meeting_request",
            "scheduling": "meeting_request",
            "reschedule": "meeting_request",
            "rescheduling": "meeting_request",
            "appointment": "meeting_request",
            "booking": "meeting_request",
            "home_visit_request": "meeting_request",
            "help": "help_request",
            "support": "help_request",
            "assistance": "help_request",
            "request": "help_request",
            "troubleshooting": "help_request",
            "thank_you": "thanks",
            "thank": "thanks",
            "gratitude": "thanks",
            "appreciation": "thanks",
            "praise": "thanks",
            "question": "general_inquiry",
            "inquiry": "general_inquiry",
            "information": "general_inquiry",
            "timing_inquiry": "general_inquiry",
            "price_inquiry": "general_inquiry",
            "trip_inquiry": "general_inquiry",
            "travel_inquiry": "general_inquiry",
            "feedback": "complaint",
            "issue": "complaint",
            "ack": "acknowledgement",
            "confirmation": "acknowledgement",
        }
        return alias_map.get(normalized, "general_inquiry")

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize_sentiment(cls, value: object) -> str:
        text = str(value).strip().lower()
        mapping = {
            "positive": "positive",
            "happy": "positive",
            "satisfied": "positive",
            "neutral": "neutral",
            "mixed": "neutral",
            "negative": "negative",
            "angry": "negative",
            "frustrated": "negative",
            "unhappy": "negative",
        }
        return mapping.get(text, text)

    @field_validator("urgency", mode="before")
    @classmethod
    def _normalize_urgency(cls, value: object) -> str:
        text = str(value).strip().lower()
        mapping = {
            "low": "low",
            "normal": "medium",
            "medium": "medium",
            "moderate": "medium",
            "high": "high",
            "urgent": "high",
            "critical": "high",
        }
        return mapping.get(text, text)


class ReplySuggestion(BaseModel):
    """A single reply option paired with its English pivot and owner-language view."""

    model_config = ConfigDict(frozen=True)

    tone: ToneLabel
    english_text: str
    owner_text: str


class StageTimings(BaseModel):
    """Wall-clock execution latency (in milliseconds) for each pipeline stage."""

    model_config = ConfigDict(frozen=True)

    detect_ms: float = 0.0
    translate_to_en_ms: float = 0.0
    translate_to_owner_ms: float = 0.0
    llm_ms: float = 0.0
    translate_replies_ms: float = 0.0
    total_ms: float = 0.0


class ConversationTurn(BaseModel):
    """A single message turn stored in short-term conversation memory."""

    model_config = ConfigDict(frozen=True)

    role: Literal["customer", "owner"]
    original_text: str
    language: LanguageCode
    english_text: str
    owner_text: str | None = None


class InboundPrepared(BaseModel):
    """Intermediate Stage-1 result after detection and inbound translation."""

    model_config = ConfigDict(frozen=True)

    original_text: str
    detection: DetectionResult
    english_text: str
    owner_text: str
    owner_language: LanguageCode
    converted_text: str | None = None
    converted_note: str | None = None
    needs_clarification: bool = False
    clarification_reason: str | None = None
    translation_confidence: TranslationConfidenceLevel = "High"
    back_translation_chrf: float | None = None
    detect_ms: float = 0.0
    translate_to_en_ms: float = 0.0
    translate_to_owner_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class PipelineOutput(BaseModel):
    """Complete result returned by BhashaSetuPipeline.analyze_message."""

    original_text: str
    detection: DetectionResult
    english_text: str
    owner_text: str
    owner_language: LanguageCode
    owner_name: str = ""
    converted_text: str | None = None
    converted_note: str | None = None
    needs_clarification: bool = False
    translation_confidence: TranslationConfidenceLevel = "High"
    back_translation_chrf: float | None = None
    intent: IntentType
    sentiment: SentimentType
    urgency: UrgencyType
    suggestions: list[ReplySuggestion] = Field(min_length=3, max_length=3)
    warnings: list[str] = Field(default_factory=list)
    timings: StageTimings
    used_llm_fallback: bool = False


class SendResult(BaseModel):
    """Outbound reply packaged for both the customer and the owner reference view."""

    model_config = ConfigDict(frozen=True)

    owner_language: LanguageCode
    customer_language: LanguageCode
    owner_text: str
    english_text: str
    customer_text: str
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class DirectTranslationResult(BaseModel):
    """Standalone translation output used by the Translate tab without LLM calls."""

    model_config = ConfigDict(frozen=True)

    original_text: str
    translated_text: str
    source_language: LanguageCode
    source_label: str
    target_language: LanguageCode
    converted_text: str | None = None
    converted_note: str | None = None
    needs_clarification: bool = False
    translation_confidence: TranslationConfidenceLevel = "High"
    back_translation_chrf: float | None = None
    is_mixed: bool = False
    is_romanized: bool = False
    skipped: bool = False
    word_count: int = 0
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
