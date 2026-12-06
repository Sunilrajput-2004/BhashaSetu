"""Shared pytest fixtures and lightweight mocks for offline unit/integration tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Callable

import pytest

from config import LanguageCode
from core.detect import LanguageDetector
from core.schemas import ConversationTurn, LLMAnalysis
from core.translate import BaseTranslator, TranslationError
from storage.db import ChatStorage


class FakeTranslator(BaseTranslator):
    """Deterministic in-memory translator double replacing heavy NLLB-200 weights."""

    def __init__(
        self,
        fn: Callable[[str, LanguageCode, LanguageCode], str] | None = None,
        fail_with: str | None = None,
        detailed_fn: Callable[[str, LanguageCode, LanguageCode, int | None, int | None], str] | None = None,
    ) -> None:
        self._fn = fn or (lambda text, src, tgt: f"[{src}->{tgt}] {text}")
        self._detailed_fn = detailed_fn
        self.fail_with = fail_with
        self.single_calls: list[tuple[str, LanguageCode, LanguageCode]] = []
        self.detailed_calls: list[
            tuple[str, LanguageCode, LanguageCode, int | None, int | None]
        ] = []
        self.batch_calls: list[tuple[list[str], LanguageCode, LanguageCode]] = []

    def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
        chunk_max_tokens: int | None = None,
    ) -> str:
        self.single_calls.append((text, source_lang, target_lang))
        self.detailed_calls.append((text, source_lang, target_lang, num_beams, chunk_max_tokens))
        if self.fail_with:
            raise TranslationError(self.fail_with)
        if source_lang == target_lang or not text.strip():
            return text.strip()
        if self._detailed_fn is not None:
            return self._detailed_fn(text, source_lang, target_lang, num_beams, chunk_max_tokens)
        return self._fn(text, source_lang, target_lang)

    def translate_batch(
        self,
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
        chunk_max_tokens: int | None = None,
    ) -> list[str]:
        self.batch_calls.append((list(texts), source_lang, target_lang))
        if self.fail_with:
            raise TranslationError(self.fail_with)
        if source_lang == target_lang:
            return [t.strip() for t in texts]
        return [
            (
                self._detailed_fn(t, source_lang, target_lang, num_beams, chunk_max_tokens)
                if self._detailed_fn is not None
                else self._fn(t, source_lang, target_lang)
            )
            if t.strip()
            else ""
            for t in texts
        ]


class SpyLLMClient:
    """Mock LLM client implementing analyze_and_draft without Ollama network calls."""

    def __init__(
        self,
        analysis: LLMAnalysis | None = None,
        translit_result: tuple[str, bool] | None = None,
        translit_fn: Callable[[str], tuple[str, bool]] | None = None,
        direct_en_result: tuple[str, bool] | None = None,
        direct_en_fn: Callable[[str], tuple[str, bool]] | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self.translit_calls: list[str] = []
        self.direct_en_calls: list[str] = []
        self._translit_result = translit_result or ("", True)
        self._translit_fn = translit_fn
        self._direct_en_result = (
            direct_en_result if direct_en_result is not None else ("How are you?", True)
        )
        self._direct_en_fn = direct_en_fn
        self._analysis = analysis or LLMAnalysis(
            intent="meeting_request",
            sentiment="neutral",
            urgency="medium",
            formal_reply="I will check my schedule for tomorrow and confirm soon.",
            friendly_reply="I will check my calendar for tomorrow and let you know!",
            short_reply="I will check tomorrow's schedule and confirm.",
            used_fallback=False,
        )

    def is_available(self) -> bool:
        return True

    def warm_up(self) -> bool:
        return True

    def transliterate_to_devanagari(self, romanized_text: str) -> tuple[str, bool]:
        self.translit_calls.append(romanized_text)
        if self._translit_fn is not None:
            return self._translit_fn(romanized_text)
        return self._translit_result

    def translate_romanized_to_english(
        self,
        romanized_text: str,
        detected_language_name: str = "",
    ) -> tuple[str, bool]:
        self.direct_en_calls.append(romanized_text)
        if self._direct_en_fn is not None:
            return self._direct_en_fn(romanized_text)
        return self._direct_en_result

    def analyze_and_draft(
        self,
        english_message: str,
        detected_language_name: str,
        owner_name: str,
        preferred_tone: str,
        faq_text: str,
        history: Sequence[ConversationTurn] = (),
    ) -> LLMAnalysis:
        self.calls.append(
            {
                "english_message": english_message,
                "detected_language_name": detected_language_name,
                "owner_name": owner_name,
                "preferred_tone": preferred_tone,
                "faq_text": faq_text,
                "history": list(history),
            }
        )
        sig = owner_name.strip()
        suffix = f" — {sig}" if sig else ""
        return self._analysis.model_copy(
            update={
                "formal_reply": f"{self._analysis.formal_reply}{suffix}",
                "friendly_reply": f"{self._analysis.friendly_reply}{suffix}",
                "short_reply": f"{self._analysis.short_reply}{suffix}",
            }
        )


@pytest.fixture(scope="session")
def detector() -> LanguageDetector:
    """Shared real Lingua + rule-based LanguageDetector instance."""
    return LanguageDetector()


@pytest.fixture
def sample_owner_notes() -> str:
    """Optional owner notes used when testing retrieval-grounded replies."""
    return (
        "Office Hours:\n"
        "- Monday to Saturday: 10:00 AM to 7:00 PM\n"
        "- Sunday: 11:00 AM to 4:00 PM\n"
        "Address: Office 12, FC Road, Pune 411004\n"
        "Meeting & Laptop Notes:\n"
        "- Friday calls are available between 3:00 PM and 5:00 PM.\n"
        "- Laptop troubleshooting starts with checking the power adapter and LED indicator.\n"
    )


@pytest.fixture
def tmp_storage(tmp_path: Path) -> ChatStorage:
    """Isolated temporary SQLite database per test."""
    storage = ChatStorage(db_path=tmp_path / "chat_test.db")
    storage.ensure_schema()
    return storage
