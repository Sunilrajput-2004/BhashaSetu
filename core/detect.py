"""Hybrid language detection for Marathi, Hindi, and English.

Combines ``lingua-language-detector`` with Devanagari and Romanized lexical marker
rules because Hindi and Marathi share the Devanagari script and short or Romanized
messages cannot be disambiguated reliably by statistical n-grams alone.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Final

from lingua import Language, LanguageDetector as LinguaDetector, LanguageDetectorBuilder

from config import (
    DEFAULT_FALLBACK_LANGUAGE,
    DETECTION_CONFIDENCE_THRESHOLD,
    LANG_CODE_TO_NAME,
    SHORT_MESSAGE_CHAR_LIMIT,
    SHORT_MESSAGE_WORD_LIMIT,
    LanguageCode,
)
from core.schemas import DetectionResult

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F]+")
_ASCII_TOKEN_RE = re.compile(r"[a-z]+")

_LINGUA_TO_CODE: Final[dict[Language, LanguageCode]] = {
    Language.ENGLISH: "en",
    Language.HINDI: "hi",
    Language.MARATHI: "mr",
}

# Curated high-signal Marathi markers in Devanagari (and the retroflex ळ character).
_MARATHI_DEVANAGARI_MARKERS: Final[dict[str, float]] = {
    "आहे": 1.6,
    "आहेत": 1.6,
    "नाही": 1.0,
    "नाहीत": 1.5,
    "मला": 1.6,
    "तुला": 1.6,
    "तुम्ही": 1.6,
    "तुम्हाला": 1.8,
    "आम्ही": 1.4,
    "आमचे": 1.5,
    "उद्या": 1.7,
    "येईल": 1.6,
    "येता": 1.4,
    "येणार": 1.5,
    "पाहिजे": 1.6,
    "कुठे": 1.6,
    "किती": 1.4,
    "कसे": 1.5,
    "कसा": 1.5,
    "कशी": 1.5,
    "काय": 1.3,
    "झाले": 1.5,
    "झाला": 1.5,
    "मिळेल": 1.6,
    "भेटेल": 1.6,
    "सांगा": 1.5,
    "पाठवा": 1.6,
    "धन्यवाद": 1.1,
    "नमस्कार": 1.0,
    "होय": 1.4,
    "हो": 0.9,
    "शकता": 1.4,
    "करायचे": 1.5,
    "वेळ": 1.2,
    "सकाळी": 1.6,
    "दुपारी": 1.5,
    "संध्याकाळी": 1.6,
    "लागेल": 1.5,
    "कळवा": 1.6,
    "किंमत": 1.2,
    "असते": 1.5,
    "खूप": 1.2,
    "माझा": 1.5,
    "माझी": 1.5,
    "माझे": 1.6,
    "माझ्या": 1.6,
    "तुमचे": 1.6,
    "तुमच्या": 1.6,
    "अद्याप": 1.6,
    "पोहोचले": 1.6,
    "पोहोचला": 1.6,
    "तपासा": 1.5,
    "पाठवले": 1.6,
}

# Curated high-signal Hindi markers in Devanagari.
_HINDI_DEVANAGARI_MARKERS: Final[dict[str, float]] = {
    "है": 1.6,
    "हैं": 1.6,
    "हूँ": 1.6,
    "नहीं": 1.6,
    "मुझे": 1.6,
    "आप": 1.4,
    "आपको": 1.6,
    "आपका": 1.6,
    "आपकी": 1.6,
    "तुम": 1.2,
    "हम": 1.2,
    "कल": 1.3,
    "आएगा": 1.6,
    "आएंगे": 1.6,
    "चाहिए": 1.6,
    "कहाँ": 1.6,
    "कितना": 1.5,
    "कितने": 1.5,
    "कैसे": 1.6,
    "क्या": 1.6,
    "हुआ": 1.5,
    "मिलेगा": 1.6,
    "बताइए": 1.6,
    "भेजिए": 1.6,
    "शुक्रिया": 1.5,
    "हाँ": 1.5,
    "अच्छा": 1.3,
    "ठीक": 1.4,
    "कब": 1.5,
    "खुला": 1.4,
    "खुलती": 1.5,
    "दुकान": 1.4,
    "सकता": 1.4,
    "सकते": 1.5,
    "समय": 1.2,
    "मेरा": 1.4,
    "मेरी": 1.4,
}

# Romanized Marathi and Hindi markers (Latin script).
_ROMANIZED_MARATHI_MARKERS: Final[dict[str, float]] = {
    "mala": 1.6,
    "tula": 1.6,
    "tumhi": 1.6,
    "tumhala": 1.7,
    "amhi": 1.4,
    "aahe": 1.7,
    "ahe": 1.6,
    "aahet": 1.7,
    "naahi": 1.3,
    "nahi": 0.7,
    "udya": 1.7,
    "yeil": 1.7,
    "yeta": 1.6,
    "yenar": 1.6,
    "pahije": 1.6,
    "paahije": 1.6,
    "kuthe": 1.6,
    "kuth": 1.4,
    "kiti": 1.4,
    "kasa": 1.5,
    "kashi": 1.5,
    "kase": 1.5,
    "kay": 1.4,
    "kaay": 1.5,
    "zala": 1.5,
    "jhala": 1.5,
    "milel": 1.6,
    "bhetel": 1.6,
    "sanga": 1.4,
    "sangta": 1.5,
    "pathva": 1.6,
    "dhanyawad": 1.2,
    "hoy": 1.5,
    "ho": 0.9,
    "shakta": 1.4,
    "karaycha": 1.6,
    "milnar": 1.6,
    "sakali": 1.5,
    "dupari": 1.5,
    "sandhyakali": 1.6,
    "kalva": 1.5,
    "hoil": 1.5,
    "dukaan": 0.7,
    "vel": 1.3,
    "chya": 1.7,
    "majha": 1.6,
    "majhi": 1.6,
    "majhya": 1.7,
    "mazha": 1.6,
    "mazhi": 1.6,
    "mazya": 1.7,
    "aali": 1.5,
    "aale": 1.5,
    "aala": 1.5,
    "karavi": 1.6,
    "karaychi": 1.6,
    "karayche": 1.6,
    "karto": 1.6,
    "aahot": 1.7,
    "aami": 1.5,
    "aani": 1.5,
    "ani": 1.2,
    "gelya": 1.4,
    "tarikh": 1.2,
    "ghari": 1.6,
    "ratri": 1.4,
    "paus": 1.5,
    "padtoy": 1.6,
    "jevan": 1.5,
    "jevanala": 1.6,
    "chhatri": 1.5,
    "nako": 1.6,
    "yeto": 1.5,
    "yetoy": 1.6,
    "jato": 1.5,
    "jatoy": 1.6,
    "ghetla": 1.6,
    "ghyaychi": 1.7,
    "ghyaycha": 1.7,
    "ghyayche": 1.7,
    "sutti": 1.5,
    "shakal": 1.6,
    "bhetaycha": 1.6,
    "bhetu": 1.5,
    "baghto": 1.6,
    "sangitle": 1.6,
    "pathavle": 1.6,
    "pathavla": 1.6,
    "boltoy": 1.6,
    "kalel": 1.6,
    "mhanun": 1.6,
    "aata": 1.5,
    "ikde": 1.6,
    "tikde": 1.6,
    "koni": 1.5,
    "kahi": 1.5,
    "kaahi": 1.5,
    "ajun": 1.6,
    "pohochle": 1.6,
    "pohochla": 1.6,
    "kara": 1.3,
}

_ROMANIZED_HINDI_MARKERS: Final[dict[str, float]] = {
    "mujhe": 1.6,
    "aap": 1.4,
    "aapko": 1.6,
    "aapka": 1.6,
    "aapki": 1.6,
    "hai": 1.5,
    "hain": 1.6,
    "hoon": 1.6,
    "hun": 1.4,
    "nahin": 1.6,
    "nahi": 0.8,
    "kaise": 1.6,
    "kaisa": 1.5,
    "kya": 1.6,
    "kal": 1.3,
    "aayega": 1.6,
    "aayenge": 1.6,
    "chahiye": 1.6,
    "kahan": 1.6,
    "kitna": 1.5,
    "kitne": 1.5,
    "milega": 1.6,
    "bataiye": 1.6,
    "batao": 1.5,
    "bhejo": 1.5,
    "bhejiye": 1.6,
    "shukriya": 1.5,
    "haan": 1.5,
    "ha": 0.8,
    "accha": 1.4,
    "achha": 1.4,
    "theek": 1.4,
    "thik": 1.4,
    "kab": 1.5,
    "khula": 1.5,
    "khulti": 1.6,
    "dukan": 1.2,
    "sakta": 1.5,
    "sakte": 1.5,
    "mera": 1.4,
    "meri": 1.4,
    "bhaiya": 1.4,
    "bhaiyya": 1.5,
    "baje": 1.4,
    "aur": 1.5,
    "mein": 1.4,
    "mere": 1.4,
    "bhej": 1.5,
    "dena": 1.4,
    "dijiye": 1.5,
    "tha": 1.4,
    "thi": 1.4,
    "raha": 1.4,
    "rahi": 1.4,
    "rahe": 1.4,
    "chhutti": 1.6,
    "peene": 1.5,
    "bilkul": 1.5,
    "dhanyavaad": 1.4,
    "karenge": 1.6,
    "karunga": 1.6,
    "karo": 1.5,
    "kijiye": 1.6,
    "bhejni": 1.6,
    "bhejna": 1.6,
    "zaroori": 1.6,
    "jaruri": 1.6,
    "samay": 1.4,
    "waqt": 1.5,
    "subah": 1.5,
    "shaam": 1.5,
    "raat": 1.4,
    "abhi": 1.5,
    "pehle": 1.5,
    "pahle": 1.5,
    "kyunki": 1.6,
    "kyuki": 1.6,
    "lekin": 1.5,
    "jaldi": 1.5,
    "zaroor": 1.5,
    "kripya": 1.5,
    "madad": 1.5,
    "jaana": 1.5,
    "aana": 1.5,
    "hoga": 1.5,
    "hogi": 1.5,
    "honge": 1.5,
    "gaya": 1.5,
    "gayi": 1.5,
    "gaye": 1.5,
    "chuka": 1.5,
    "paani": 1.5,
    "khana": 1.4,
    "ghar": 1.4,
    "yaar": 1.4,
    "dost": 1.4,
}


def build_lingua_detector() -> LinguaDetector:
    """Create a Lingua detector restricted to English, Hindi, and Marathi."""
    return (
        LanguageDetectorBuilder.from_languages(
            Language.ENGLISH,
            Language.HINDI,
            Language.MARATHI,
        )
        .with_preloaded_language_models()
        .build()
    )


def _score_tokens(tokens: list[str], markers: dict[str, float]) -> float:
    """Sum unique marker weights present in the token list."""
    seen: set[str] = set()
    score = 0.0
    for token in tokens:
        if token in markers and token not in seen:
            score += markers[token]
            seen.add(token)
    return score


class LanguageDetector:
    """Detects Marathi, Hindi, and English with marker rules and safety warnings."""

    def __init__(self, lingua_detector: Any | None = None) -> None:
        self._lingua = lingua_detector if lingua_detector is not None else build_lingua_detector()

    def detect(self, text: str) -> DetectionResult:
        """Detect language, confidence score, script hints, and user warnings."""
        cleaned = text.strip()
        if not cleaned:
            return self._fallback_result(
                warning="Empty message received; defaulted to English.",
                is_short=True,
            )

        words = _WORD_RE.findall(cleaned)
        compact_len = len(re.sub(r"\s+", "", cleaned))
        is_short = (
            compact_len <= SHORT_MESSAGE_CHAR_LIMIT
            or len(words) <= SHORT_MESSAGE_WORD_LIMIT
        )
        warnings: list[str] = []
        if is_short:
            warnings.append(
                "Very short message — language detection and intent may be uncertain."
            )

        deva_count = len(_DEVANAGARI_RE.findall(cleaned))
        latin_count = len(_LATIN_ALPHA_RE.findall(cleaned))

        if deva_count > 0 and deva_count * 2 >= latin_count:
            result = self._detect_devanagari(cleaned, words, is_short, warnings)
        else:
            result = self._detect_latin(cleaned, is_short, warnings)

        logger.debug(
            "Detected language=%s confidence=%.3f method=%s short=%s romanized=%s",
            result.language,
            result.confidence,
            result.method,
            result.is_short_message,
            result.is_romanized,
        )
        return result

    def _lingua_scores(self, text: str) -> dict[LanguageCode, float]:
        """Return Lingua confidence probabilities keyed by language code."""
        scores: dict[LanguageCode, float] = {"en": 0.0, "hi": 0.0, "mr": 0.0}
        for item in self._lingua.compute_language_confidence_values(text):
            code = _LINGUA_TO_CODE.get(item.language)
            if code is not None:
                scores[code] = float(item.value)
        return scores

    def _detect_devanagari(
        self,
        text: str,
        words: list[str],
        is_short: bool,
        warnings: list[str],
    ) -> DetectionResult:
        """Disambiguate Marathi vs. Hindi in Devanagari using Lingua + marker rules."""
        lingua_scores = self._lingua_scores(text)
        mr_marker = _score_tokens(words, _MARATHI_DEVANAGARI_MARKERS)
        hi_marker = _score_tokens(words, _HINDI_DEVANAGARI_MARKERS)

        # Retroflex 'ळ' (\u0933) is widespread in Marathi and absent in standard Hindi.
        if "\u0933" in text:
            mr_marker += 1.8

        mr_lingua = lingua_scores["mr"]
        hi_lingua = lingua_scores["hi"]
        method = "lingua"

        if mr_marker > hi_marker and mr_marker >= 1.2:
            lang: LanguageCode = "mr"
            confidence = max(mr_lingua, min(0.96, 0.62 + 0.14 * (mr_marker - hi_marker)))
            method = "devanagari_marker"
        elif hi_marker > mr_marker and hi_marker >= 1.2:
            lang = "hi"
            confidence = max(hi_lingua, min(0.96, 0.62 + 0.14 * (hi_marker - mr_marker)))
            method = "devanagari_marker"
        elif mr_lingua >= hi_lingua and mr_lingua > 0.0:
            lang = "mr"
            confidence = mr_lingua
        elif hi_lingua > 0.0:
            lang = "hi"
            confidence = hi_lingua
        else:
            lang = "hi"
            confidence = 0.50
            method = "fallback"

        is_low_confidence = confidence < DETECTION_CONFIDENCE_THRESHOLD
        if is_low_confidence:
            warnings.append(
                f"Low language confidence ({confidence:.0%}) between Marathi and Hindi."
            )

        return DetectionResult(
            language=lang,
            language_name=LANG_CODE_TO_NAME[lang],
            confidence=round(min(max(confidence, 0.0), 1.0), 3),
            is_romanized=False,
            is_short_message=is_short,
            is_low_confidence=is_low_confidence,
            method=method,
            warnings=warnings,
        )

    def _detect_latin(
        self,
        text: str,
        is_short: bool,
        warnings: list[str],
    ) -> DetectionResult:
        """Detect English vs. Romanized Marathi/Hindi in Latin-script messages."""
        ascii_tokens = _ASCII_TOKEN_RE.findall(text.lower())
        mr_score = _score_tokens(ascii_tokens, _ROMANIZED_MARATHI_MARKERS)
        hi_score = _score_tokens(ascii_tokens, _ROMANIZED_HINDI_MARKERS)

        # Question particle "ka" at clause boundaries is strongly Marathi ("yeil ka?").
        if "ka" in ascii_tokens and mr_score > 0:
            mr_score += 0.8

        best_indic_score = max(mr_score, hi_score)
        if best_indic_score >= 1.2:
            lang: LanguageCode = "mr" if mr_score >= hi_score else "hi"
            margin = abs(mr_score - hi_score)
            confidence = min(0.88, 0.58 + 0.08 * best_indic_score + 0.05 * margin)
            warnings.append(
                f"Romanized {LANG_CODE_TO_NAME[lang]} detected — NLLB expects Devanagari "
                "script, so translation quality may be limited."
            )
            is_low_confidence = confidence < DETECTION_CONFIDENCE_THRESHOLD
            if is_low_confidence:
                warnings.append(
                    f"Low language confidence ({confidence:.0%}); please verify detected language."
                )
            return DetectionResult(
                language=lang,
                language_name=LANG_CODE_TO_NAME[lang],
                confidence=round(confidence, 3),
                is_romanized=True,
                is_short_message=is_short,
                is_low_confidence=is_low_confidence,
                method="romanized_marker",
                warnings=warnings,
            )

        lingua_scores = self._lingua_scores(text)
        best_lang = max(lingua_scores, key=lingua_scores.__getitem__)
        confidence = lingua_scores[best_lang]

        if confidence == 0.0:
            return self._fallback_result(
                warning="Could not confidently detect language; defaulted to English.",
                is_short=is_short,
                existing_warnings=warnings,
            )

        is_low_confidence = confidence < DETECTION_CONFIDENCE_THRESHOLD
        if is_low_confidence:
            warnings.append(
                f"Low language confidence ({confidence:.0%}); verify message intent carefully."
            )

        return DetectionResult(
            language=best_lang,
            language_name=LANG_CODE_TO_NAME[best_lang],
            confidence=round(min(max(confidence, 0.0), 1.0), 3),
            is_romanized=False,
            is_short_message=is_short,
            is_low_confidence=is_low_confidence,
            method="lingua",
            warnings=warnings,
        )

    def _fallback_result(
        self,
        warning: str,
        is_short: bool,
        existing_warnings: list[str] | None = None,
    ) -> DetectionResult:
        warnings = list(existing_warnings or [])
        if warning not in warnings:
            warnings.append(warning)
        return DetectionResult(
            language=DEFAULT_FALLBACK_LANGUAGE,
            language_name=LANG_CODE_TO_NAME[DEFAULT_FALLBACK_LANGUAGE],
            confidence=0.30,
            is_romanized=False,
            is_short_message=is_short,
            is_low_confidence=True,
            method="fallback",
            warnings=warnings,
        )
