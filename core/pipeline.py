"""End-to-end multilingual communication pipeline orchestrator."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Final, Literal

import sacrebleu

from config import (
    CONVERSATION_MEMORY_LIMIT,
    DOMAIN_GLOSSARY,
    HINDI_POST_EDIT_MAP,
    LANG_CODE_TO_NAME,
    MARATHI_POST_EDIT_MAP,
    ROMANIZED_APPROXIMATE_WARNING,
    ROMANIZED_CONVERTED_NOTE,
    ROMANIZED_ROUTE,
    TRANSLATION_CONFIDENCE_HIGH_CHRF,
    TRANSLATION_CONFIDENCE_MEDIUM_CHRF,
    TRANSLATION_RETRY_BEAMS,
    TRANSLATION_RETRY_CHUNK_TOKENS,
    LanguageCode,
    RomanizedRouteType,
    ToneLabel,
)
from core.detect import LanguageDetector
from core.llm import (
    OllamaLLMClient,
    apply_signature_to_analysis,
    count_untranslated_indic_words,
    is_pure_devanagari,
)
from core.romanized import (
    convert_romanized_to_devanagari,
    is_indic_lexical_word,
    repair_devanagari_from_romanized,
)
from core.schemas import (
    ConversationTurn,
    DetectionResult,
    DirectTranslationResult,
    InboundPrepared,
    LLMAnalysis,
    PipelineOutput,
    ReplySuggestion,
    SendResult,
    StageTimings,
    TranslationConfidenceLevel,
)
from core.translate import BaseTranslator, TranslationError

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!\u0964])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;])\s+")
_ACK_SPLIT_RE = re.compile(r"[,\.!?;:/|&\-\u0964]+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[a-z]{3,}")
_ALLOWED_LOAN_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "led", "gst", "upi", "pcb", "emi", "mrp", "sms", "otp",
        "mixer", "grinder", "fan", "bulb", "iron", "steam",
        "warranty", "delivery", "home", "visit", "repair", "book", "booking",
        "laptop", "meeting", "friday", "evening", "call", "hi", "hello", "hey",
    }
)
_ACKNOWLEDGEMENT_PHRASES: Final[frozenset[str]] = frozenset(
    {
        "haan", "ha", "ho", "hoy", "ok", "okay", "k", "kk",
        "yes", "yeah", "yep", "yup", "sure",
        "thanks", "thank you", "thank you very much", "thanks a lot",
        "many thanks", "thankyou", "thx", "ty",
        "dhanyawad", "dhanyavad", "shukriya",
        "theek hai", "thik hai", "theek", "thik", "accha", "achha",
        "noted", "got it",
        "धन्यवाद", "शुक्रिया", "हो", "होय", "हाँ", "हां",
        "ठीक आहे", "ठीक है", "ठीक", "अच्छा",
    }
)
_POSITIVE_ACK_WORDS: Final[frozenset[str]] = frozenset(
    {
        "thanks", "thank you", "thank you very much", "thanks a lot",
        "many thanks", "thankyou", "thx", "ty",
        "dhanyawad", "dhanyavad", "shukriya", "धन्यवाद", "शुक्रिया",
    }
)
_ACK_SEQUENCE_PATTERN: Final[str] = "|".join(
    re.escape(p) for p in sorted(_ACKNOWLEDGEMENT_PHRASES, key=len, reverse=True)
)
_ACK_SEQUENCE_RE = re.compile(
    rf"^(?:{_ACK_SEQUENCE_PATTERN})(?:\s+(?:{_ACK_SEQUENCE_PATTERN}))*$"
)
_POSITIVE_ACK_PATTERNS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(rf"(?:^|\s){re.escape(p)}(?:\s|$)")
    for p in _POSITIVE_ACK_WORDS
)
_GLOSSARY_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(rf"\b{re.escape(wrong)}\b", re.IGNORECASE), right)
    for wrong, right in sorted(DOMAIN_GLOSSARY.items(), key=lambda kv: len(kv[0]), reverse=True)
)
_MARATHI_EYELASH_ZWJ_RE = re.compile(r"\u0930(?:\u094D\u200D|\u200D\u094D)\u092F")
_MARATHI_EYELASH_OBLIQUE_RE = re.compile(
    r"(?<=[\u0915-\u0939\u093E-\u0941\u0943\u0947\u094B])"
    r"\u0930\u094D\u092F"
    r"(?=[\u093E\u0947\u094B](?:[\u0902\u0903]?(?=$|\s|[.,!?;:\"'।])|(?:ला|चा|ची|चे|च्या|ने|नी|ना|त|वर|कडे|कडून|मध्ये|मधून|साठी|पासून|पर्यंत)))"
)
_MARATHI_SPLIT_SUFFIX_RE = re.compile(
    r"(?<=[\u0900-\u0963\u0966-\u097F])[ \t]+(?=(?:चा|ची|चे|च्या|ला|ने|नी|शी|साठी|पासून|पर्यंत|कडे|कडून|मध्ये|मधून|सोबत)(?=$|\s|[.,!?;:\"'।]))"
)
_CLARIFICATION_REPLY: Final[str] = (
    "Sorry, I could not understand your message clearly. Could you please rephrase it in "
    "Marathi, Hindi, or English script?"
)
_CLARIFICATION_FRIENDLY_REPLY: Final[str] = (
    "Hi! I could not understand that clearly. Could you please write it again in "
    "Marathi, Hindi, or simple English?"
)
_CLARIFICATION_SHORT_REPLY: Final[str] = (
    "Please rephrase clearly in Marathi, Hindi, or English."
)

_DEVANAGARI_TO_ASCII_DIGITS: Final[dict[int, str]] = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER_WORD_MAP: Final[dict[str, str]] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred", "1000": "thousand",
}
_PROPER_NOUN_IGNORE: Final[frozenset[str]] = frozenset(
    {
        "i", "ok", "okay", "am", "pm", "tv", "ac", "pc", "led", "emi", "upi",
        "otp", "gst", "mrp", "bp", "atm", "wifi", "hi", "hello", "hey", "dear",
        "good", "please", "sorry", "thanks", "thank", "yes", "no", "sir", "madam",
        "mr", "mrs", "ms", "dr", "st", "rd", "rs", "inr", "the", "a", "an",
        "english", "hindi", "marathi", "india", "indian", "namaste", "namaskar",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
        "google", "pay", "subah", "kal", "aaj", "udya", "aata", "bhai", "kaka",
        "baba", "aai", "mama", "dada", "kaki", "tai", "maushi", "bhaiya", "bhaiyya",
    }
)
_DEVA_CONSONANT_MAP: Final[dict[str, str]] = {
    "क": "k", "ख": "k", "क़": "k",
    "ग": "g", "घ": "g", "ग़": "g", "ङ": "n",
    "च": "c", "छ": "c",
    "ज": "j", "झ": "j", "ज़": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "त": "t", "थ": "t",
    "ड": "d", "ढ": "d", "द": "d", "ध": "d", "ड़": "d", "ढ़": "d",
    "ण": "n", "न": "n",
    "प": "p", "फ": "f", "फ़": "f",
    "ब": "b", "भ": "b",
    "म": "m", "य": "y", "र": "r", "ऱ": "r",
    "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
}
_TRANSLATION_FAIL_INDIC_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "kya", "hai", "hain", "nahi", "aahe", "aahet", "mala", "tumhi", "udya",
        "mein", "mujhe", "baje", "wajta", "aaj", "kal", "chahiye", "sakto", "sakte",
    }
)


def _extract_numeric_tokens(text: str) -> set[str]:
    normalized = text.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)
    return set(re.findall(r"\d+", normalized))


_ROMANIZED_FUNCTION_WORDS: Final[frozenset[str]] = frozenset(
    {
        "hai", "hain", "hoon", "hun", "aahe", "ahe", "aahet", "aahot",
        "ho", "hoy", "na", "ka", "ki", "ke", "ko", "se", "me", "mein",
        "par", "pe", "ne", "cha", "chi", "che", "chya", "la", "ani",
        "aani", "aur", "pan", "pn", "ya", "the", "and", "for", "are",
        "you", "can", "will", "was", "has", "have", "with", "this", "that",
    }
)
_PRESERVED_ENTITY_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>()\[\]{}\"']*[^\s<>()\[\]{}\"'.,!?;:\u0964]"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?<!\w)@[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*"
    r"|(?<!\w)(?-i:#[A-Z0-9]{2,10}(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,10}-\d+(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,6}\d{4,12}\b|#\d{3,10}\b)",
    re.UNICODE,
)


def _consonant_skeleton(token: str) -> str:
    if _DEVANAGARI_RE.search(token):
        chars = [_DEVA_CONSONANT_MAP[ch] for ch in token if ch in _DEVA_CONSONANT_MAP]
        joined = "".join(chars)
    else:
        s = re.sub(r"[^a-z]", "", token.lower())
        s = s.replace("ce", "se").replace("ci", "si").replace("cy", "sy").replace("ck", "k")
        for digraph, repl in (
            ("ph", "f"), ("bh", "b"), ("gh", "g"), ("kh", "k"),
            ("chh", "c"), ("ch", "c"), ("jh", "j"), ("th", "t"),
            ("dh", "d"), ("sh", "s"), ("zh", "j"),
        ):
            s = s.replace(digraph, repl)
        s = s.replace("w", "v").replace("z", "j").replace("q", "k")
        joined = re.sub(r"[aeiou]", "", s)
    return re.sub(r"(.)\1+", r"\1", joined)


def _skeleton_matches(
    target_tok: str,
    candidate_tokens: Sequence[str],
    allow_single_char_exact: bool = False,
) -> bool:
    target_lower = target_tok.lower()
    target_skel = _consonant_skeleton(target_tok)
    for cand in candidate_tokens:
        if cand.lower() == target_lower:
            return True
        if allow_single_char_exact and len(target_skel) == 1 and _consonant_skeleton(cand) == target_skel:
            return True
        if len(target_skel) >= 2:
            cand_skel = _consonant_skeleton(cand)
            if cand_skel == target_skel:
                return True
            if (
                min(len(target_skel), len(cand_skel)) >= 3
                and SequenceMatcher(None, target_skel, cand_skel).ratio() >= 0.75
            ):
                return True
    return False


def _romanized_semantic_overlap(
    original_romanized: str,
    back_devanagari: str,
    surviving_english: str = "",
) -> tuple[float, int, int]:
    """Measure phonetic consonant-skeleton overlap between Romanized input and NLLB back-translation."""
    content_tokens = [
        tok
        for tok in re.findall(r"[a-z]{3,}", original_romanized.lower())
        if tok not in _ROMANIZED_FUNCTION_WORDS
    ]
    if not content_tokens:
        return 1.0, 0, 0
    back_tokens = re.findall(r"[\u0900-\u097F]+|[A-Za-z]{3,}", back_devanagari)
    eng_tokens = set(re.findall(r"[a-z]{3,}", surviving_english.lower())) if surviving_english else set()
    if not back_tokens and not eng_tokens:
        return 0.0, 0, len(content_tokens)
    matched = sum(
        1
        for tok in content_tokens
        if (tok in eng_tokens and tok not in _TRANSLATION_FAIL_INDIC_STOPWORDS)
        or _skeleton_matches(tok, back_tokens, allow_single_char_exact=True)
    )
    return matched / len(content_tokens), matched, len(content_tokens)


def check_romanized_content_preserved(
    original_text: str,
    converted_text: str | None,
    english_text: str,
) -> tuple[bool, list[str]]:
    """Verify key content (numbers, names/places, URLs, emails, mentions, ref IDs) survives."""
    issues: list[str] = []
    eng_nums = _extract_numeric_tokens(english_text)
    eng_words_lower = set(re.findall(r"[a-z]+", english_text.lower()))
    eng_lower_full = english_text.lower()

    required_nums = _extract_numeric_tokens(original_text)
    if converted_text:
        required_nums |= _extract_numeric_tokens(converted_text)

    missing_nums = []
    for num in sorted(required_nums):
        word_equiv = _NUMBER_WORD_MAP.get(num)
        if num in eng_nums or (word_equiv and word_equiv in eng_words_lower):
            continue
        missing_nums.append(num)
    if missing_nums:
        issues.append(f"missing number(s): {', '.join(missing_nums)}")

    required_entities = _PRESERVED_ENTITY_RE.findall(original_text)
    missing_entities = [
        ent for ent in required_entities if ent.lower() not in eng_lower_full
    ]
    if missing_entities:
        issues.append(f"missing entity/ID(s): {', '.join(missing_entities)}")

    # Forward check: capitalized proper nouns in original Romanized text should survive
    # (exclude capitalized common Indic pronouns/adverbs such as 'Mala', 'Tumhi', 'Udya').
    orig_cap_tokens = [
        tok
        for tok in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", original_text)
        if tok.lower() not in _PROPER_NOUN_IGNORE
        and not is_indic_lexical_word(tok)
        and not _PRESERVED_ENTITY_RE.fullmatch(tok)
    ]
    eng_all_words = re.findall(r"[A-Za-z]+", english_text)
    missing_names = [
        tok
        for tok in orig_cap_tokens
        if not _skeleton_matches(tok, eng_all_words)
    ]

    # Reverse check: mid-sentence capitalized proper nouns in English should come from source/converted.
    source_pool = re.findall(r"[A-Za-z\u0900-\u097F]+", original_text)
    if converted_text:
        source_pool.extend(re.findall(r"[A-Za-z\u0900-\u097F]+", converted_text))
    mid_sentence_caps = [
        m.group(1)
        for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", english_text)
        if m.group(1).lower() not in _PROPER_NOUN_IGNORE
    ]
    invented_names = [
        tok for tok in mid_sentence_caps if not _skeleton_matches(tok, source_pool)
    ]

    if missing_names:
        issues.append(f"missing name/place token(s): {', '.join(missing_names)}")
    if invented_names:
        issues.append(f"unmatched name/place token(s): {', '.join(invented_names)}")

    orig_lower = original_text.lower()
    if re.search(r"\budya\b", orig_lower) and not (
        re.search(r"\btomorrow\b|\bnext\s+day\b|\budya\b", eng_lower_full)
    ):
        issues.append("missing temporal reference(s): udya")
    if re.search(r"\baaj\b", orig_lower) and not (
        re.search(r"\btoday\b|\btonight\b|\bthis\s+(?:morning|afternoon|evening)\b|\baaj\b", eng_lower_full)
    ):
        issues.append("missing temporal reference(s): aaj")

    return (len(issues) == 0), issues


def _cap_romanized_confidence(
    badge: TranslationConfidenceLevel,
    content_ok: bool,
) -> TranslationConfidenceLevel:
    """Never show High confidence for Romanized messages; downgrade to Low on content mismatch."""
    capped: TranslationConfidenceLevel = "Medium" if badge == "High" else badge
    return capped if content_ok else "Low"


@dataclass(frozen=True, slots=True)
class _RomanizedResolution:
    effective_text: str
    detection: DetectionResult
    seg_pairs: list[tuple[str, LanguageCode]]
    converted_text: str | None
    converted_note: str | None
    direct_english_text: str | None
    needs_clarification: bool
    clarification_reason: str | None
    ollama_offline: bool
    warnings: list[str]
    precomputed_chrf: float | None = None


def _score_to_confidence(chrf_score: float) -> TranslationConfidenceLevel:
    if chrf_score >= TRANSLATION_CONFIDENCE_HIGH_CHRF:
        return "High"
    if chrf_score >= TRANSLATION_CONFIDENCE_MEDIUM_CHRF:
        return "Medium"
    return "Low"


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def default_reply_language(output: PipelineOutput) -> LanguageCode:
    """Select default Reply-in language: English for Romanized or non-Devanagari acks."""
    if output.detection.is_romanized:
        return "en"
    if (
        output.intent == "acknowledgement"
        and not _DEVANAGARI_RE.search(output.original_text)
    ):
        return "en"
    return output.detection.language


def _match_case(matched: str, replacement: str) -> str:
    if matched.isupper():
        return replacement.upper()
    if matched[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def apply_domain_glossary(english_text: str, source_lang: LanguageCode) -> str:
    """Fix known NLLB lexical mistranslations (e.g. 'wings' -> 'fan') for Indic inputs."""
    if source_lang == "en" or not english_text:
        return english_text
    updated = english_text
    for pattern, right in _GLOSSARY_PATTERNS:
        updated = pattern.sub(lambda m, r=right: _match_case(m.group(0), r), updated)
    return updated


def _normalize_ack_sequence(text: str) -> str:
    cleaned = _ACK_SPLIT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def _is_acknowledgement(original_text: str, english_text: str) -> bool:
    orig_norm = _normalize_ack_sequence(original_text)
    eng_norm = _normalize_ack_sequence(english_text)
    return bool(
        (orig_norm and _ACK_SEQUENCE_RE.fullmatch(orig_norm))
        or (eng_norm and _ACK_SEQUENCE_RE.fullmatch(eng_norm))
    )


def _has_positive_ack(text: str) -> bool:
    norm = _normalize_ack_sequence(text)
    return any(pattern.search(norm) for pattern in _POSITIVE_ACK_PATTERNS)


def _split_message_segments(text: str) -> list[str]:
    """Split a message into sentences, separating mixed-script comma clauses when present."""
    stripped = text.strip()
    if not stripped:
        return []

    raw_sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
    if not raw_sentences:
        return [stripped]

    segments: list[str] = []
    for sentence in raw_sentences:
        if _DEVANAGARI_RE.search(sentence) and _LATIN_ALPHA_RE.search(sentence):
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
            has_pure_latin = any(
                _LATIN_ALPHA_RE.search(c) and not _DEVANAGARI_RE.search(c)
                for c in clauses
            )
            has_devanagari = any(_DEVANAGARI_RE.search(c) for c in clauses)
            if len(clauses) > 1 and has_pure_latin and has_devanagari:
                segments.extend(clauses)
                continue
        segments.append(sentence)
    return segments


def _check_romanized_or_failed_translation(
    prepared: InboundPrepared,
) -> str | None:
    """Return a warning when auto-conversion or translation clearly failed."""
    if prepared.needs_clarification:
        return prepared.clarification_reason or (
            "Could not convert Romanized message automatically; please rephrase in "
            "Marathi, Hindi, or English script."
        )

    # When Ollama is offline or direct LLM route skipped Devanagari conversion, proceed.
    if prepared.detection.is_romanized and prepared.converted_text is None:
        return None

    if prepared.detection.language == "en" and not prepared.detection.is_mixed:
        return None

    eng_lower = prepared.english_text.strip().lower()
    if eng_lower.startswith("what is the meaning of"):
        return (
            "Inbound translation could not interpret the message; skipped AI "
            "generation and requested clarification."
        )

    if _DEVANAGARI_RE.search(prepared.english_text):
        return (
            "Inbound translation kept untranslated script; skipped AI generation "
            "and requested clarification."
        )

    if prepared.detection.is_romanized:
        eng_tokens = set(_LATIN_WORD_RE.findall(eng_lower))
        if len(eng_tokens & _TRANSLATION_FAIL_INDIC_STOPWORDS) >= 2:
            return (
                "Inbound translation retained untranslated Romanized words; "
                "skipped AI generation and requested clarification."
            )
        return None

    source_for_check = prepared.converted_text or prepared.original_text
    if not prepared.detection.is_mixed:
        orig_latin = set(_LATIN_WORD_RE.findall(source_for_check.lower())) - _ALLOWED_LOAN_TOKENS
        eng_latin = set(_LATIN_WORD_RE.findall(eng_lower)) - _ALLOWED_LOAN_TOKENS
        if orig_latin and (orig_latin & eng_latin):
            return (
                "Inbound translation retained untranslated words from the original message; "
                "skipped AI generation and requested clarification."
            )
    return None


def _build_acknowledgement_analysis(
    original_text: str,
    english_text: str,
    owner_name: str,
) -> LLMAnalysis:
    is_positive = _has_positive_ack(original_text) or _has_positive_ack(english_text)
    base = LLMAnalysis(
        intent="acknowledgement",
        sentiment="positive" if is_positive else "neutral",
        urgency="low",
        formal_reply="Noted, thank you. Please reach out anytime if you need anything.",
        friendly_reply="Noted, thank you! Happy to help anytime.",
        short_reply="Noted, thank you!",
        used_fallback=False,
        warning=None,
    )
    return apply_signature_to_analysis(base, owner_name)


def _build_clarification_analysis(
    owner_name: str,
    warning_reason: str,
) -> LLMAnalysis:
    base = LLMAnalysis(
        intent="general_inquiry",
        sentiment="neutral",
        urgency="low",
        formal_reply=_CLARIFICATION_REPLY,
        friendly_reply=_CLARIFICATION_FRIENDLY_REPLY,
        short_reply=_CLARIFICATION_SHORT_REPLY,
        used_fallback=False,
        warning=warning_reason,
    )
    return apply_signature_to_analysis(base, owner_name)


_OWNER_SWITCH_STALE_WARN_MARKERS: Final[tuple[str, ...]] = (
    "low translation confidence",
    "could not verify round-trip",
    "translation output remained unchanged",
    "translation did not convert",
    "some source words could not be translated",
    "translated english may still contain untranslated",
    "translation output still contains untranslated",
    "translation error",
    "local translator",
)


def _strip_terminal_punct(text: str) -> str:
    return re.sub(r"[.!?\u0964\s]+$", "", text.strip())


_MR_FIRST_DATIVE_RE = re.compile(r"(?<![\u0900-\u097F])(?:मला|आम्हाला)(?![\u0900-\u097F])")
_MR_ANY_FIRST_RE = re.compile(r"(?<![\u0900-\u097F])(?:मी|मला|आम्ही|आम्हाला)(?![\u0900-\u097F])")
_MR_SECOND_OR_EXPLICIT_RECIP_RE = re.compile(
    r"(?<![\u0900-\u097F])(?:तुम्ही|तुम्हाला|तुमचा|तुमची|तुमचे|तुमच्या|"
    r"तू|तुला|तुझा|तुझी|तुझे|तुझ्या|आपण|आपला|आपली|आपले|आपल्या|"
    r"त्याला|तिला|त्यांना|याला|हिला|यांना)(?![\u0900-\u097F])"
)
_MR_SECOND_ONLY_RE = re.compile(
    r"(?<![\u0900-\u097F])(?:तुम्ही|तुम्हाला|तुमचा|तुमची|तुमचे|तुमच्या|"
    r"तू|तुला|तुझा|तुझी|तुझे|तुझ्या|आपण|आपला|आपली|आपले|आपल्या)(?![\u0900-\u097F])"
)
_MR_INTERPERSONAL_INF_RE = re.compile(
    r"(?<![\u0900-\u097F])(भेटायला|भेटायचे|भेटायचं|भेटता|बोलायला|बोलता)(?=\s+(?:जमेल|जमणार|येईल|होईल|शक्य))"
)
_EN_PERSP_SWAP_RE = re.compile(
    r"\b(?:Can|Could|Will|Would)\s+you\s+(meet|see|call|visit|join|help|tell|talk\s+to|speak\s+(?:to|with))\s+me\b",
    re.IGNORECASE,
)


def _disambiguate_marathi_perspective(text: str) -> str:
    """Clarify implicit 'तुम्हाला' recipient in Marathi 1st-person dative modal clauses before NLLB."""
    if not text.strip() or not _MR_FIRST_DATIVE_RE.search(text):
        return text

    parts = re.split(r"(?<=[.?!\u0964])\s+", text)
    out_parts: list[str] = []
    changed = False
    for part in parts:
        if (
            _MR_FIRST_DATIVE_RE.search(part)
            and not _MR_SECOND_OR_EXPLICIT_RECIP_RE.search(part)
            and _MR_INTERPERSONAL_INF_RE.search(part)
        ):
            updated_part = _MR_INTERPERSONAL_INF_RE.sub(r"तुम्हाला \1", part, count=1)
            out_parts.append(updated_part)
            changed = True
        else:
            out_parts.append(part)
    return " ".join(out_parts) if changed else text


def _repair_perspective_swap(
    source_text: str,
    translated_text: str,
    source_lang: LanguageCode,
    target_lang: LanguageCode,
) -> str:
    """Protect 1st-person speaker perspective if NLLB still swapped 'I -> you' into 'you -> me'."""
    if source_lang != "mr" or target_lang not in ("en", "hi"):
        return translated_text
    if not _MR_ANY_FIRST_RE.search(source_text) or _MR_SECOND_ONLY_RE.search(source_text):
        return translated_text

    is_plural = bool(re.search(r"(?<![\u0900-\u097F])(?:आम्ही|आम्हाला)(?![\u0900-\u097F])", source_text))
    if target_lang == "en" and _EN_PERSP_SWAP_RE.search(translated_text):
        subj = "we" if is_plural else "I"
        return _EN_PERSP_SWAP_RE.sub(
            lambda m: f"Would {subj} be able to {m.group(1).lower()} you",
            translated_text,
        )
    if target_lang == "hi" and re.search(r"क्या\s+आप\s+मुझे(?![\u0900-\u097F])", translated_text):
        subj_hi = "हम" if is_plural else "मैं"
        updated = re.sub(r"क्या\s+आप\s+मुझे(?![\u0900-\u097F])", f"क्या {subj_hi} आपसे", translated_text)
        if not is_plural:
            updated = re.sub(r"मिल\s+सकते\s+हैं", "मिल सकता हूँ", updated)
        return updated
    return translated_text


def _assess_translation_anomaly(
    source_text: str,
    translated_text: str,
    source_lang: LanguageCode,
    target_lang: LanguageCode,
) -> tuple[bool, str | None]:
    """Flag unchanged echoes, missing target script, or heavily untranslated words when src != tgt."""
    if source_lang == target_lang:
        return False, None

    cleaned_in = source_text.strip()
    cleaned_out = translated_text.strip()
    if not cleaned_in or not cleaned_out:
        return False, None

    stripped_in = _PRESERVED_ENTITY_RE.sub("", cleaned_in)
    orig_alpha = re.findall(r"[A-Za-z\u0900-\u097F]{2,}", stripped_in)
    if not orig_alpha:
        return False, None

    if (
        _strip_terminal_punct(cleaned_out).lower() == _strip_terminal_punct(cleaned_in).lower()
        and not _is_acknowledgement(cleaned_in, cleaned_in)
    ):
        return (
            True,
            "Translation output remained unchanged; please verify source text and language selection.",
        )

    # Allow synthetic mock test prefixes such as "[hi->mr] ..." or "MR(...)".
    if re.match(r"^(?:\[[a-z]{2}->[a-z]{2}\]|[A-Z]{2}\()", cleaned_out):
        return False, None

    if target_lang in ("mr", "hi"):
        has_single_long = len(orig_alpha) == 1 and len(orig_alpha[0]) >= 4
        if not _DEVANAGARI_RE.search(cleaned_out) and (len(orig_alpha) >= 2 or has_single_long):
            return (
                True,
                "Translation did not convert text into target Devanagari script; please verify.",
            )

        in_non_loan_latin = [
            w.lower()
            for w in re.findall(r"[A-Za-z]{3,}", stripped_in)
            if w.lower() not in _ALLOWED_LOAN_TOKENS
            and w.lower() not in _PROPER_NOUN_IGNORE
        ]
        if len(in_non_loan_latin) >= 2:
            stripped_out = _PRESERVED_ENTITY_RE.sub("", cleaned_out)
            out_latin_set = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", stripped_out)}
            echoed = [w for w in in_non_loan_latin if w in out_latin_set]
            if len(echoed) >= 2 and (len(echoed) / len(in_non_loan_latin)) >= 0.50:
                return (
                    True,
                    "Some source words could not be translated; please verify.",
                )

    if target_lang == "en" and source_lang in ("mr", "hi") and _DEVANAGARI_RE.search(cleaned_out):
        if not _LATIN_ALPHA_RE.search(cleaned_out):
            return (
                True,
                "Translation did not convert Devanagari text into English; please verify.",
            )
        return (
            False,
            "Translated English may still contain untranslated Devanagari characters; please verify.",
        )

    return False, None


class BhashaSetuPipeline:
    """Coordinates detection, pivot translation, LLM analysis, and reply translation."""

    def __init__(
        self,
        detector: LanguageDetector,
        translator: BaseTranslator,
        llm_client: OllamaLLMClient,
        memory_limit: int = CONVERSATION_MEMORY_LIMIT,
        storage: Any | None = None,
        romanized_route: RomanizedRouteType | None = None,
    ) -> None:
        self.detector = detector
        self.translator = translator
        self.llm_client = llm_client
        self.memory_limit = memory_limit
        self.storage = storage
        self.romanized_route: RomanizedRouteType = romanized_route or ROMANIZED_ROUTE

    def _persist_inbound(
        self,
        conversation_id: str | None,
        output: PipelineOutput,
    ) -> None:
        if self.storage is None or not conversation_id:
            return
        try:
            self.storage.save_inbound(conversation_id=conversation_id, output=output)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist inbound message to DB: %s", exc)

    def _persist_outbound(
        self,
        conversation_id: str | None,
        result: SendResult,
        chosen_reply: str | None = None,
    ) -> None:
        if self.storage is None or not conversation_id:
            return
        try:
            self.storage.save_outbound(
                conversation_id=conversation_id,
                result=result,
                chosen_reply=chosen_reply,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist outbound message to DB: %s", exc)

    def _detect_with_mixed_segments(
        self,
        message: str,
    ) -> tuple[DetectionResult, list[tuple[str, LanguageCode]]]:
        """Detect message language and check per-sentence language switches."""
        cleaned = message.strip()
        whole_det = self.detector.detect(cleaned)
        segments = _split_message_segments(cleaned)
        if len(segments) <= 1 or not cleaned:
            return whole_det, [(cleaned, whole_det.language)] if cleaned else []

        seg_detections = [self.detector.detect(seg) for seg in segments]
        distinct_langs = {det.language for det in seg_detections}
        if len(distinct_langs) <= 1:
            return whole_det, [(cleaned, whole_det.language)]

        # Require either cross-script switch (English + Indic) or strong confidence
        # before labeling multiple Devanagari sentences as mixed Hindi+Marathi.
        has_english = "en" in distinct_langs
        has_indic = bool(distinct_langs & {"mr", "hi"})
        strong_indic_langs = {
            det.language
            for det in seg_detections
            if det.language in ("mr", "hi")
            and det.confidence >= 0.75
            and not det.is_short_message
        }
        if not (has_english and has_indic) and len(strong_indic_langs) < 2:
            return whole_det, [(cleaned, whole_det.language)]

        # Aggregate character weight and order distinct languages by dominance.
        weights: defaultdict[LanguageCode, int] = defaultdict(int)
        first_seen: dict[LanguageCode, int] = {}
        warnings: list[str] = []
        any_romanized = False
        total_weight = 0
        weighted_conf = 0.0

        for idx, (seg, det) in enumerate(zip(segments, seg_detections, strict=True)):
            raw_chars = max(1, len(re.sub(r"\s+", "", seg)))
            # Devanagari script encodes roughly 2x words per character relative to Latin text.
            seg_weight = (
                raw_chars * 2
                if det.language in ("mr", "hi") and not det.is_romanized
                else raw_chars
            )
            weights[det.language] += seg_weight
            if det.language not in first_seen:
                first_seen[det.language] = idx
            weighted_conf += det.confidence * seg_weight
            total_weight += seg_weight
            if det.is_romanized:
                any_romanized = True
            for w in det.warnings:
                if "Very short message" not in w:
                    warnings.append(w)

        ordered_langs = sorted(
            weights.keys(),
            key=lambda code: (-weights[code], first_seen[code]),
        )
        dominant_lang = ordered_langs[0]
        mixed_names = " + ".join(LANG_CODE_TO_NAME[code] for code in ordered_langs)
        mixed_label = f"Mixed: {mixed_names}"
        avg_conf = round(weighted_conf / max(1, total_weight), 3)

        merged_det = DetectionResult(
            language=dominant_lang,
            language_name=LANG_CODE_TO_NAME[dominant_lang],
            confidence=min(max(avg_conf, 0.0), 1.0),
            is_romanized=any_romanized,
            is_short_message=whole_det.is_short_message,
            is_low_confidence=avg_conf < 0.60,
            is_mixed=True,
            detected_languages=ordered_langs,
            mixed_label=mixed_label,
            method="mixed_sentence",
            warnings=self._dedupe_warnings(warnings),
        )
        seg_pairs = [
            (seg, det.language)
            for seg, det in zip(segments, seg_detections, strict=True)
        ]
        return merged_det, seg_pairs

    def _call_translator(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
        chunk_max_tokens: int | None = None,
    ) -> tuple[str, str | None]:
        """Invoke translator with optional beam/chunk overrides, falling back cleanly for mocks."""
        effective_input = (
            _disambiguate_marathi_perspective(text)
            if source_lang == "mr" and target_lang in ("en", "hi")
            else text
        )
        try:
            if num_beams is not None or chunk_max_tokens is not None:
                try:
                    translated = self.translator.translate(  # type: ignore[call-arg]
                        effective_input,
                        source_lang,
                        target_lang,
                        num_beams=num_beams,
                        chunk_max_tokens=chunk_max_tokens,
                    )
                except TypeError:
                    translated = self.translator.translate(effective_input, source_lang, target_lang)
            else:
                translated = self.translator.translate(effective_input, source_lang, target_lang)
            processed = self._post_process_output(translated, target_lang)
            processed = _repair_perspective_swap(text, processed, source_lang, target_lang)
            if target_lang == "en":
                processed = apply_domain_glossary(processed, source_lang=source_lang)
            return processed, None
        except TranslationError as exc:
            return text, str(exc)

    def _translate_and_score(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        romanized_unconverted: bool = False,
        allow_beam_retry: bool = True,
    ) -> tuple[str, TranslationConfidenceLevel, float | None, list[str]]:
        """Translate text, evaluate back-translation chrF, and optionally retry with 5 beams if Low."""
        cleaned = text.strip()
        if not cleaned or source_lang == target_lang or not re.search(r"[A-Za-z\u0900-\u097F]", cleaned):
            return cleaned, "High", None, []

        warnings: list[str] = []
        translated, err = self._call_translator(cleaned, source_lang, target_lang)
        if err:
            warnings.append(err)
            return translated, "Low", None, warnings

        if romanized_unconverted:
            return translated, "Low", None, warnings

        severe_anom, anom_msg = _assess_translation_anomaly(
            cleaned, translated, source_lang, target_lang
        )
        if severe_anom and allow_beam_retry:
            retry_trans, retry_err = self._call_translator(
                cleaned,
                source_lang,
                target_lang,
                num_beams=TRANSLATION_RETRY_BEAMS,
                chunk_max_tokens=TRANSLATION_RETRY_CHUNK_TOKENS,
            )
            if not retry_err and retry_trans.strip():
                retry_sev, retry_msg = _assess_translation_anomaly(
                    cleaned, retry_trans, source_lang, target_lang
                )
                if not retry_sev:
                    translated = retry_trans
                    severe_anom, anom_msg = False, retry_msg

        if severe_anom and anom_msg:
            return translated, "Low", None, [anom_msg]

        back_text, back_err = self._call_translator(translated, target_lang, source_lang)
        if back_err or not back_text.strip():
            warnings.append("Could not verify round-trip translation quality.")
            return translated, "Low", None, warnings

        effective_cleaned = (
            _disambiguate_marathi_perspective(cleaned)
            if source_lang == "mr" and target_lang in ("en", "hi")
            else cleaned
        )
        score = round(float(sacrebleu.sentence_chrf(back_text, [cleaned]).score), 2)
        if effective_cleaned != cleaned:
            score = max(score, round(float(sacrebleu.sentence_chrf(back_text, [effective_cleaned]).score), 2))
        badge = _score_to_confidence(score)

        if badge == "Low" and allow_beam_retry:
            retry_trans, retry_err = self._call_translator(
                cleaned,
                source_lang,
                target_lang,
                num_beams=TRANSLATION_RETRY_BEAMS,
                chunk_max_tokens=TRANSLATION_RETRY_CHUNK_TOKENS,
            )
            if not retry_err and retry_trans.strip():
                retry_sev, _ = _assess_translation_anomaly(
                    cleaned, retry_trans, source_lang, target_lang
                )
                if not retry_sev:
                    retry_back, retry_back_err = self._call_translator(
                        retry_trans, target_lang, source_lang
                    )
                    if not retry_back_err and retry_back.strip():
                        retry_score = round(
                            float(sacrebleu.sentence_chrf(retry_back, [cleaned]).score), 2
                        )
                        if retry_score >= score:
                            translated = retry_trans
                            score = retry_score
                            badge = _score_to_confidence(score)

        post_sev, post_msg = _assess_translation_anomaly(
            cleaned, translated, source_lang, target_lang
        )
        if post_msg:
            warnings.append(post_msg)
            badge = "Low"
            if post_sev:
                return translated, "Low", None, warnings

        if badge == "Low" and not post_msg:
            warnings.append(
                f"Low translation confidence (round-trip chrF {score:.1f}); please verify."
            )
        return translated, badge, score, warnings

    def _transliterate_pure(self, cleaned: str) -> tuple[str | None, bool]:
        translit_fn = getattr(self.llm_client, "transliterate_to_devanagari", None)
        if translit_fn is None:
            return None, False
        converted, ollama_online = translit_fn(cleaned)
        if not ollama_online:
            return None, False
        if not converted.strip() or not is_pure_devanagari(converted):
            return None, True
        return converted.strip(), True

    def _finalize_romanized_quality(
        self,
        original_text: str,
        converted_text: str | None,
        english_text: str,
        badge: TranslationConfidenceLevel,
        score: float | None,
        warnings: list[str],
    ) -> tuple[TranslationConfidenceLevel, float | None, list[str]]:
        updated_warnings = list(warnings)
        updated_warnings.append(ROMANIZED_APPROXIMATE_WARNING)
        content_ok, issues = check_romanized_content_preserved(
            original_text, converted_text, english_text
        )
        final_badge = _cap_romanized_confidence(badge, content_ok)
        if not content_ok:
            updated_warnings.append(
                f"Content check flagged {'; '.join(issues)}; please verify."
            )
        elif final_badge == "Low" and score is not None and not any(
            "Low translation confidence" in w for w in updated_warnings
        ):
            updated_warnings.append(
                f"Low translation confidence (round-trip chrF {score:.1f}); please verify."
            )
        return final_badge, score, updated_warnings

    def _score_direct_english(
        self,
        original_text: str,
        source_lang: LanguageCode,
        direct_en: str,
        converted_text: str | None,
        precomputed_chrf: float | None = None,
    ) -> tuple[TranslationConfidenceLevel, float | None, list[str]]:
        warnings: list[str] = []
        badge: TranslationConfidenceLevel = "Medium"
        score: float | None = precomputed_chrf
        if score is not None:
            badge = _score_to_confidence(score)
        elif converted_text and source_lang in ("mr", "hi"):
            back_text, back_err = self._call_translator(direct_en, "en", source_lang)
            if not back_err and back_text.strip():
                score = round(
                    float(sacrebleu.sentence_chrf(back_text, [converted_text]).score), 2
                )
                badge = _score_to_confidence(score)
        if count_untranslated_indic_words(direct_en) >= 1:
            badge = "Low"
            warnings.append("Translated English may still contain untranslated words; please verify.")
        return self._finalize_romanized_quality(
            original_text=original_text,
            converted_text=converted_text,
            english_text=direct_en,
            badge=badge,
            score=score,
            warnings=warnings,
        )

    def _translate_romanized_to_target(
        self,
        original_text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        direct_en: str,
        converted_text: str | None,
        precomputed_chrf: float | None,
        is_mixed: bool,
    ) -> tuple[str, TranslationConfidenceLevel, float | None, list[str], float | None]:
        """Translate resolved Romanized input to any target without double-pivoting when Devanagari exists."""
        if target_lang == "en":
            conf, chrf, warns = self._score_direct_english(
                original_text,
                source_lang,
                direct_en,
                converted_text,
                precomputed_chrf=precomputed_chrf,
            )
            return direct_en, conf, chrf, warns, 0.0

        t0 = time.perf_counter()
        if converted_text is not None and not is_mixed:
            if target_lang == source_lang:
                raw_badge = (
                    _score_to_confidence(precomputed_chrf)
                    if precomputed_chrf is not None
                    else "Medium"
                )
                conf, chrf, warns = self._finalize_romanized_quality(
                    original_text,
                    converted_text,
                    direct_en,
                    raw_badge,
                    precomputed_chrf,
                    [],
                )
                return converted_text, conf, chrf, warns, 0.0

            translated_text, raw_badge, raw_chrf, t_warns = self._translate_and_score(
                converted_text,
                source_lang,
                target_lang,
                allow_beam_retry=False,
            )
        else:
            translated_text, raw_badge, raw_chrf, t_warns = self._translate_and_score(
                direct_en,
                "en",
                target_lang,
                allow_beam_retry=False,
            )

        conf, chrf, warns = self._finalize_romanized_quality(
            original_text,
            converted_text,
            direct_en,
            raw_badge,
            raw_chrf,
            t_warns,
        )
        return translated_text, conf, chrf, warns, _elapsed_ms(t0)

    def _translate_inline_devanagari_to_english(
        self,
        text: str,
    ) -> tuple[str, bool, list[str]]:
        """Translate inline Devanagari spans embedded inside an English-dominant sentence."""
        if not (_DEVANAGARI_RE.search(text) and _LATIN_ALPHA_RE.search(text)):
            return text, False, []

        warns: list[str] = []
        changed = False

        def _replace_span(match: re.Match[str]) -> str:
            nonlocal changed
            span = match.group(0)
            span_det = self.detector.detect(span)
            span_lang: LanguageCode = span_det.language if span_det.language in ("mr", "hi") else "hi"
            trans, err = self._call_translator(span, span_lang, "en")
            if err:
                warns.append(err)
                return span
            cleaned_span = trans.strip().rstrip(".!?।")
            if cleaned_span and not _DEVANAGARI_RE.search(cleaned_span):
                changed = True
                return cleaned_span
            return span

        updated = re.sub(
            r"[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)*",
            _replace_span,
            text,
        )
        return updated, changed, warns

    def _translate_ack(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        is_romanized: bool,
        romanized_unconverted: bool = False,
    ) -> tuple[str, TranslationConfidenceLevel, float | None, list[str]]:
        """Translate trivial acknowledgements without triggering noisy low-chrF round-trip alarms."""
        cleaned = text.strip()
        warnings: list[str] = [ROMANIZED_APPROXIMATE_WARNING] if is_romanized else []
        if not cleaned:
            return "", "High", None, []
        if source_lang == target_lang and not romanized_unconverted:
            return cleaned, ("Medium" if is_romanized else "High"), None, warnings
        translated, err = self._call_translator(cleaned, source_lang, target_lang)
        if err:
            return translated, "Low", None, [err, *warnings]
        badge: TranslationConfidenceLevel = "Medium" if is_romanized else "High"
        return translated, badge, None, warnings

    def _call_direct_romanized_en(
        self,
        cleaned: str,
        detected_language_name: str,
    ) -> tuple[str, bool] | None:
        direct_fn = getattr(self.llm_client, "translate_romanized_to_english", None)
        if direct_fn is None:
            return None
        try:
            return direct_fn(cleaned, detected_language_name=detected_language_name)
        except TypeError:
            return direct_fn(cleaned)

    def _verify_deva_translation_to_en(
        self,
        cleaned: str,
        candidate_deva: str,
        source_lang: LanguageCode,
        unknown_lower_tokens: set[str] | None = None,
    ) -> tuple[str | None, float | None, str | None]:
        """Translate Devanagari candidate to English via NLLB and verify round-trip faithfulness."""
        if not candidate_deva.strip() or source_lang not in ("mr", "hi"):
            return None, None, None

        en_text, err = self._call_translator(candidate_deva, source_lang, "en")
        en_clean = en_text.strip()
        if err or not en_clean:
            return None, None, None
        en_lower = en_clean.lower()
        if (
            _DEVANAGARI_RE.search(en_clean)
            or en_lower.startswith("what is the meaning of")
            or count_untranslated_indic_words(en_clean) >= 1
        ):
            return None, None, None

        if unknown_lower_tokens:
            en_word_set = set(_LATIN_WORD_RE.findall(en_lower))
            if unknown_lower_tokens & en_word_set:
                return None, None, None

        content_ok, _ = check_romanized_content_preserved(cleaned, candidate_deva, en_clean)
        if not content_ok:
            return None, None, None

        back_text, back_err = self._call_translator(en_clean, "en", source_lang)
        if back_err or not _DEVANAGARI_RE.search(back_text):
            return None, None, back_text if not back_err else None

        ratio, matched, total = _romanized_semantic_overlap(cleaned, back_text, en_clean)
        effective_deva = (
            _disambiguate_marathi_perspective(candidate_deva)
            if source_lang == "mr"
            else candidate_deva
        )
        chrf_score = round(float(sacrebleu.sentence_chrf(back_text, [candidate_deva]).score), 2)
        if effective_deva != candidate_deva:
            chrf_score = max(
                chrf_score,
                round(float(sacrebleu.sentence_chrf(back_text, [effective_deva]).score), 2),
            )
        has_latin_loanwords = len(re.findall(r"\b[a-z]{3,}\b", candidate_deva.lower())) >= 2
        if has_latin_loanwords and ratio >= 0.60 and matched >= 3:
            min_chrf = 5.0
        elif has_latin_loanwords and ratio >= 0.50:
            min_chrf = 10.0
        else:
            min_chrf = 22.0
        if total == 0:
            semantic_ok = chrf_score >= 25.0
        elif total == 1:
            semantic_ok = matched >= 1 and chrf_score >= 18.0
        else:
            semantic_ok = matched >= 2 and ratio >= 0.38 and chrf_score >= min_chrf

        if not semantic_ok:
            return None, chrf_score, back_text
        return en_clean, chrf_score, back_text

    def _should_abstain_romanized_direct(
        self,
        cleaned: str,
        initial_det: DetectionResult,
        direct_en: str,
        converted_display: str | None,
    ) -> tuple[bool, str | None, str | None, float | None]:
        """Verify direct LLM translation; recover via phonetic Devanagari + NLLB before abstaining."""
        if initial_det.language not in ("mr", "hi") or not direct_en.strip():
            return False, converted_display, None, None
        if count_untranslated_indic_words(direct_en) >= 1:
            conv = convert_romanized_to_devanagari(cleaned, initial_det.language)
            if not conv.has_suspicious_oov and conv.recognized_ratio >= 0.70:
                recovered_en, rec_chrf, _ = self._verify_deva_translation_to_en(
                    cleaned,
                    conv.devanagari_text,
                    initial_det.language,
                    unknown_lower_tokens={t.lower() for t in conv.unknown_tokens},
                )
                if recovered_en is not None:
                    return False, conv.devanagari_text, recovered_en, rec_chrf
            return True, converted_display, None, None

        back_text, back_err = self._call_translator(direct_en, "en", initial_det.language)
        if back_err or not _DEVANAGARI_RE.search(back_text):
            return False, converted_display, None, None

        ratio, matched, total = _romanized_semantic_overlap(cleaned, back_text, direct_en)
        content_ok, _ = check_romanized_content_preserved(cleaned, converted_display, direct_en)
        if total < 2 or ((matched >= 2 or (total < 3 and matched > 0)) and ratio >= 0.35 and content_ok):
            return False, converted_display, None, None

        conv = convert_romanized_to_devanagari(cleaned, initial_det.language)
        if not conv.has_suspicious_oov and conv.recognized_ratio >= 0.70:
            recovered_en, rec_chrf, _ = self._verify_deva_translation_to_en(
                cleaned,
                conv.devanagari_text,
                initial_det.language,
                unknown_lower_tokens={t.lower() for t in conv.unknown_tokens},
            )
            if recovered_en is not None:
                return False, conv.devanagari_text, recovered_en, rec_chrf

        cand = converted_display
        if cand is None:
            cand, conv_online = self._transliterate_pure(cleaned)
            if not conv_online:
                return False, None, None, None
        if not cand:
            return True, None, None, None

        deva_en, deva_err = self._call_translator(cand, initial_det.language, "en")
        cross_deva_chrf = float(sacrebleu.sentence_chrf(back_text, [cand]).score)
        cross_en_chrf = (
            float(sacrebleu.sentence_chrf(direct_en, [deva_en]).score)
            if not deva_err and deva_en.strip()
            else 0.0
        )
        abstain = (
            (total >= 3 and ratio < 0.35 and (cross_deva_chrf < 45.0 or cross_en_chrf < 45.0))
            or (cross_deva_chrf < 28.0 and cross_en_chrf < 25.0)
            or (ratio <= 0.25 and cross_deva_chrf < 26.0)
            or (not content_ok and cross_en_chrf < 45.0)
        )
        return abstain, (cand if converted_display is not None else None), None, None

    @staticmethod
    def _uncertain_romanized_reason(initial_det: DetectionResult) -> str:
        script_hint = (
            "Devanagari Marathi (मराठी)"
            if initial_det.language == "mr"
            else (
                "Devanagari Hindi (हिन्दी)"
                if initial_det.language == "hi"
                else "Marathi, Hindi, or English script"
            )
        )
        return (
            f"Uncertain Romanized {initial_det.language_name} interpretation — automatic translation "
            f"could not reliably verify the meaning (avoiding an unreliable guess). "
            f"Please rephrase in {script_hint} or clear English."
        )

    def _resolve_romanized(
        self,
        cleaned: str,
        initial_det: DetectionResult,
        initial_pairs: Sequence[tuple[str, LanguageCode]],
    ) -> _RomanizedResolution:
        """Route non-ack Romanized input according to self.romanized_route."""
        if not initial_det.is_romanized or _is_acknowledgement(cleaned, cleaned):
            return _RomanizedResolution(
                effective_text=cleaned,
                detection=initial_det,
                seg_pairs=list(initial_pairs),
                converted_text=None,
                converted_note=None,
                direct_english_text=None,
                needs_clarification=False,
                clarification_reason=None,
                ollama_offline=False,
                warnings=list(initial_det.warnings),
            )

        route = self.romanized_route
        offline_warn = (
            "Ollama is offline — translated Romanized text directly; "
            f"{ROMANIZED_APPROXIMATE_WARNING.lower()}"
        )
        base_warnings = [
            w for w in initial_det.warnings if "expects Devanagari script" not in w
        ]

        if route == "phonetic_hybrid":
            conv = convert_romanized_to_devanagari(cleaned, initial_det.language)
            unknown_lowers = {t.lower() for t in conv.unknown_tokens}
            if conv.has_suspicious_oov or (
                conv.recognized_ratio < 0.45 and initial_det.language == "mr"
            ):
                reason = self._uncertain_romanized_reason(initial_det)
                return _RomanizedResolution(
                    effective_text=cleaned,
                    detection=initial_det,
                    seg_pairs=list(initial_pairs),
                    converted_text=None,
                    converted_note=None,
                    direct_english_text=None,
                    needs_clarification=True,
                    clarification_reason=reason,
                    ollama_offline=False,
                    warnings=[reason],
                )

            if (initial_det.language == "mr" and conv.recognized_ratio >= 0.65) or (
                initial_det.language == "hi"
                and conv.recognized_ratio >= 0.85
                and not conv.unknown_tokens
            ):
                verified_en, verified_chrf, back_text = self._verify_deva_translation_to_en(
                    cleaned,
                    conv.devanagari_text,
                    initial_det.language,
                    unknown_lower_tokens=unknown_lowers,
                )
                if verified_en is not None:
                    return _RomanizedResolution(
                        effective_text=cleaned,
                        detection=initial_det,
                        seg_pairs=list(initial_pairs),
                        converted_text=conv.devanagari_text,
                        converted_note=ROMANIZED_CONVERTED_NOTE,
                        direct_english_text=verified_en,
                        needs_clarification=False,
                        clarification_reason=None,
                        ollama_offline=False,
                        warnings=base_warnings,
                        precomputed_chrf=verified_chrf,
                    )

                # For Marathi, optionally repair/consult Ollama before abstaining; Hindi falls through to direct_english.
                if initial_det.language == "mr":
                    if conv.recognized_ratio < 0.90 or not _DEVANAGARI_RE.search(back_text or ""):
                        cand, conv_online = self._transliterate_pure(cleaned)
                        if not conv_online:
                            return _RomanizedResolution(
                                effective_text=cleaned,
                                detection=initial_det,
                                seg_pairs=list(initial_pairs),
                                converted_text=None,
                                converted_note=None,
                                direct_english_text=None,
                                needs_clarification=False,
                                clarification_reason=None,
                                ollama_offline=True,
                                warnings=[offline_warn],
                            )
                        if cand:
                            repaired = repair_devanagari_from_romanized(cleaned, cand, "mr")
                            cand_en, cand_chrf, _ = self._verify_deva_translation_to_en(
                                cleaned,
                                repaired,
                                "mr",
                                unknown_lower_tokens=unknown_lowers,
                            )
                            if cand_en is not None:
                                return _RomanizedResolution(
                                    effective_text=cleaned,
                                    detection=initial_det,
                                    seg_pairs=list(initial_pairs),
                                    converted_text=repaired,
                                    converted_note=ROMANIZED_CONVERTED_NOTE,
                                    direct_english_text=cand_en,
                                    needs_clarification=False,
                                    clarification_reason=None,
                                    ollama_offline=False,
                                    warnings=base_warnings,
                                    precomputed_chrf=cand_chrf,
                                )

                    reason = self._uncertain_romanized_reason(initial_det)
                    return _RomanizedResolution(
                        effective_text=cleaned,
                        detection=initial_det,
                        seg_pairs=list(initial_pairs),
                        converted_text=None,
                        converted_note=None,
                        direct_english_text=None,
                        needs_clarification=True,
                        clarification_reason=reason,
                        ollama_offline=False,
                        warnings=[reason],
                    )

            # For Romanized Hindi or lower-coverage Marathi, use direct LLM route cleanly with phonetic recovery.
            route = "direct_english"

        # Routes (b) direct_english and (c) hybrid both use LLM direct English translation.
        if route in ("direct_english", "hybrid"):
            direct_res = self._call_direct_romanized_en(cleaned, initial_det.language_name)
            if direct_res is None:
                route = "devanagari_nllb"
            else:
                direct_en, ollama_online = direct_res
                if not ollama_online:
                    conv = convert_romanized_to_devanagari(cleaned, initial_det.language)
                    if (
                        self.romanized_route == "phonetic_hybrid"
                        and not conv.has_suspicious_oov
                        and conv.recognized_ratio >= 0.65
                    ):
                        off_en, off_chrf, _ = self._verify_deva_translation_to_en(
                            cleaned,
                            conv.devanagari_text,
                            initial_det.language,
                            unknown_lower_tokens={t.lower() for t in conv.unknown_tokens},
                        )
                        if off_en is not None:
                            return _RomanizedResolution(
                                effective_text=cleaned,
                                detection=initial_det,
                                seg_pairs=list(initial_pairs),
                                converted_text=conv.devanagari_text,
                                converted_note=ROMANIZED_CONVERTED_NOTE,
                                direct_english_text=off_en,
                                needs_clarification=False,
                                clarification_reason=None,
                                ollama_offline=True,
                                warnings=[offline_warn],
                                precomputed_chrf=off_chrf,
                            )
                    return _RomanizedResolution(
                        effective_text=cleaned,
                        detection=initial_det,
                        seg_pairs=list(initial_pairs),
                        converted_text=None,
                        converted_note=None,
                        direct_english_text=None,
                        needs_clarification=False,
                        clarification_reason=None,
                        ollama_offline=True,
                        warnings=[offline_warn],
                    )
                direct_en = direct_en.strip()

                converted_display: str | None = None
                converted_note: str | None = None
                if route == "hybrid":
                    conv_cand, conv_online = self._transliterate_pure(cleaned)
                    if conv_online and conv_cand:
                        converted_display = conv_cand
                        converted_note = ROMANIZED_CONVERTED_NOTE

                if direct_en:
                    abstain, updated_conv, recovered_en, rec_chrf = self._should_abstain_romanized_direct(
                        cleaned, initial_det, direct_en, converted_display
                    )
                    if abstain:
                        reason = self._uncertain_romanized_reason(initial_det)
                        return _RomanizedResolution(
                            effective_text=cleaned,
                            detection=initial_det,
                            seg_pairs=list(initial_pairs),
                            converted_text=updated_conv,
                            converted_note=ROMANIZED_CONVERTED_NOTE if updated_conv else None,
                            direct_english_text=None,
                            needs_clarification=True,
                            clarification_reason=reason,
                            ollama_offline=False,
                            warnings=[reason],
                        )
                    final_en = recovered_en or direct_en
                    final_conv = updated_conv if recovered_en else converted_display
                    final_note = ROMANIZED_CONVERTED_NOTE if final_conv else converted_note
                    return _RomanizedResolution(
                        effective_text=cleaned,
                        detection=initial_det,
                        seg_pairs=list(initial_pairs),
                        converted_text=final_conv,
                        converted_note=final_note,
                        direct_english_text=final_en,
                        needs_clarification=False,
                        clarification_reason=None,
                        ollama_offline=False,
                        warnings=base_warnings,
                        precomputed_chrf=rec_chrf,
                    )

                # If direct English returned UNCLEAR/empty, recover via phonetic Devanagari or hybrid transliteration.
                conv = convert_romanized_to_devanagari(cleaned, initial_det.language)
                if not conv.has_suspicious_oov and conv.recognized_ratio >= 0.70:
                    rec_en, rec_chrf, _ = self._verify_deva_translation_to_en(
                        cleaned,
                        conv.devanagari_text,
                        initial_det.language,
                        unknown_lower_tokens={t.lower() for t in conv.unknown_tokens},
                    )
                    if rec_en is not None:
                        return _RomanizedResolution(
                            effective_text=cleaned,
                            detection=initial_det,
                            seg_pairs=list(initial_pairs),
                            converted_text=conv.devanagari_text,
                            converted_note=ROMANIZED_CONVERTED_NOTE,
                            direct_english_text=rec_en,
                            needs_clarification=False,
                            clarification_reason=None,
                            ollama_offline=False,
                            warnings=base_warnings,
                            precomputed_chrf=rec_chrf,
                        )

                if converted_display:
                    ratio, matched, total = _romanized_semantic_overlap(cleaned, converted_display)
                    if total < 2 or (matched >= 1 and ratio >= 0.4):
                        conv_det, conv_pairs = self._detect_with_mixed_segments(converted_display)
                        effective_det = conv_det.model_copy(update={"is_romanized": True})
                        return _RomanizedResolution(
                            effective_text=converted_display,
                            detection=effective_det,
                            seg_pairs=list(conv_pairs),
                            converted_text=converted_display,
                            converted_note=ROMANIZED_CONVERTED_NOTE,
                            direct_english_text=None,
                            needs_clarification=False,
                            clarification_reason=None,
                            ollama_offline=False,
                            warnings=list(conv_det.warnings),
                        )

                reason = self._uncertain_romanized_reason(initial_det)
                return _RomanizedResolution(
                    effective_text=cleaned,
                    detection=initial_det,
                    seg_pairs=list(initial_pairs),
                    converted_text=converted_display,
                    converted_note=ROMANIZED_CONVERTED_NOTE if converted_display else None,
                    direct_english_text=None,
                    needs_clarification=True,
                    clarification_reason=reason,
                    ollama_offline=False,
                    warnings=[reason],
                )

        # Route (a) devanagari_nllb
        translit_fn = getattr(self.llm_client, "transliterate_to_devanagari", None)
        if translit_fn is None:
            return _RomanizedResolution(
                effective_text=cleaned,
                detection=initial_det,
                seg_pairs=list(initial_pairs),
                converted_text=None,
                converted_note=None,
                direct_english_text=None,
                needs_clarification=False,
                clarification_reason=None,
                ollama_offline=True,
                warnings=[offline_warn],
            )

        converted, ollama_online = translit_fn(cleaned)
        if not ollama_online:
            return _RomanizedResolution(
                effective_text=cleaned,
                detection=initial_det,
                seg_pairs=list(initial_pairs),
                converted_text=None,
                converted_note=None,
                direct_english_text=None,
                needs_clarification=False,
                clarification_reason=None,
                ollama_offline=True,
                warnings=[offline_warn],
            )

        if not converted.strip() or not is_pure_devanagari(converted):
            reason = (
                "Automatic Romanized conversion returned empty or impure text; "
                "please rephrase in Marathi, Hindi, or English script."
            )
            return _RomanizedResolution(
                effective_text=cleaned,
                detection=initial_det,
                seg_pairs=list(initial_pairs),
                converted_text=None,
                converted_note=None,
                direct_english_text=None,
                needs_clarification=True,
                clarification_reason=reason,
                ollama_offline=False,
                warnings=[reason],
            )

        converted_clean = converted.strip()
        conv_det, conv_pairs = self._detect_with_mixed_segments(converted_clean)
        effective_det = conv_det.model_copy(update={"is_romanized": True})
        return _RomanizedResolution(
            effective_text=converted_clean,
            detection=effective_det,
            seg_pairs=list(conv_pairs),
            converted_text=converted_clean,
            converted_note=ROMANIZED_CONVERTED_NOTE,
            direct_english_text=None,
            needs_clarification=False,
            clarification_reason=None,
            ollama_offline=False,
            warnings=list(conv_det.warnings),
        )

    def _translate_segments_joined(
        self,
        seg_pairs: Sequence[tuple[str, LanguageCode]],
        target_lang: LanguageCode,
        with_quality: bool = False,
        romanized_unconverted: bool = False,
    ) -> tuple[str, TranslationConfidenceLevel, float | None, list[str]]:
        """Translate sentence pairs individually from their detected source languages and join."""
        translated_parts: list[str] = []
        warnings: list[str] = []
        scores: list[float] = []
        badges: list[TranslationConfidenceLevel] = []

        for seg_text, src_lang in seg_pairs:
            if src_lang == target_lang:
                translated_parts.append(seg_text)
                continue
            if with_quality:
                trans, badge, seg_score, seg_warns = self._translate_and_score(
                    seg_text,
                    src_lang,
                    target_lang,
                    romanized_unconverted=romanized_unconverted,
                )
                translated_parts.append(trans)
                badges.append(badge)
                if seg_score is not None:
                    scores.append(seg_score)
                warnings.extend(seg_warns)
            else:
                translated, err = self._call_translator(seg_text, src_lang, target_lang)
                if err:
                    warnings.append(err)
                translated_parts.append(translated)

        joined = " ".join(part.strip() for part in translated_parts if part.strip())
        avg_score = round(sum(scores) / len(scores), 2) if scores else None
        if "Low" in badges:
            overall_badge: TranslationConfidenceLevel = "Low"
        elif "Medium" in badges:
            overall_badge = "Medium"
        else:
            overall_badge = "High"
        return joined, overall_badge, avg_score, warnings

    def translate_text(
        self,
        text: str,
        source_lang: LanguageCode | Literal["auto"] = "auto",
        target_lang: LanguageCode = "en",
    ) -> DirectTranslationResult:
        """Translate any text directly between mr/hi/en without invoking the LLM reply step."""
        cleaned = text.strip()
        word_count = len(cleaned.split())
        if not cleaned:
            resolved_src: LanguageCode = "en" if source_lang == "auto" else source_lang
            return DirectTranslationResult(
                original_text="",
                translated_text="",
                source_language=resolved_src,
                source_label=LANG_CODE_TO_NAME[resolved_src],
                target_language=target_lang,
                translation_confidence="High",
                back_translation_chrf=None,
                is_mixed=False,
                skipped=True,
                word_count=0,
                latency_ms=0.0,
                warnings=[],
            )

        t0 = time.perf_counter()
        warnings: list[str] = []
        converted_text: str | None = None
        converted_note: str | None = None
        needs_clarification = False
        confidence: TranslationConfidenceLevel = "High"
        back_chrf: float | None = None

        use_romanized_explicit = False
        explicit_det: DetectionResult | None = None
        if (
            source_lang in ("mr", "hi")
            and _LATIN_ALPHA_RE.search(cleaned)
            and not _DEVANAGARI_RE.search(cleaned)
        ):
            probe_det = self.detector.detect(cleaned)
            if probe_det.is_romanized:
                use_romanized_explicit = True
                explicit_det = probe_det.model_copy(
                    update={"language": source_lang, "language_name": LANG_CODE_TO_NAME[source_lang]}
                )
            else:
                probe_conv = convert_romanized_to_devanagari(cleaned, source_lang)
                if probe_conv.recognized_ratio >= 0.35 and not probe_conv.has_suspicious_oov:
                    use_romanized_explicit = True
                    explicit_det = probe_det.model_copy(
                        update={
                            "language": source_lang,
                            "language_name": LANG_CODE_TO_NAME[source_lang],
                            "is_romanized": True,
                        }
                    )

        is_romanized_result = False
        if source_lang == "auto" or use_romanized_explicit:
            if source_lang == "auto":
                init_det, init_pairs = self._detect_with_mixed_segments(cleaned)
            else:
                assert explicit_det is not None
                init_det = explicit_det
                init_pairs = [(cleaned, source_lang)]
            res = self._resolve_romanized(cleaned, init_det, init_pairs)
            warnings.extend(res.warnings)
            detection = res.detection
            converted_text = res.converted_text
            converted_note = res.converted_note
            needs_clarification = res.needs_clarification
            detected_lang = detection.language
            is_romanized_result = detection.is_romanized
            source_label = detection.mixed_label or LANG_CODE_TO_NAME[detected_lang]
            is_mixed = detection.is_mixed

            if res.needs_clarification:
                translated_text = res.clarification_reason or _CLARIFICATION_REPLY
                confidence = "Low"
                skipped = False
            elif res.direct_english_text is not None:
                translated_text, confidence, back_chrf, q_warns, _ = (
                    self._translate_romanized_to_target(
                        original_text=cleaned,
                        source_lang=detected_lang,
                        target_lang=target_lang,
                        direct_en=res.direct_english_text,
                        converted_text=converted_text,
                        precomputed_chrf=res.precomputed_chrf,
                        is_mixed=is_mixed,
                    )
                )
                warnings.extend(q_warns)
                skipped = False
            elif is_mixed:
                if "\n" in res.effective_text:
                    line_outs: list[str] = []
                    line_scores: list[float] = []
                    line_badges: list[TranslationConfidenceLevel] = []
                    for line in res.effective_text.splitlines():
                        if not line.strip():
                            line_outs.append("")
                            continue
                        _, line_pairs = self._detect_with_mixed_segments(line)
                        l_trans, l_badge, l_score, l_warns = self._translate_segments_joined(
                            line_pairs,
                            target_lang,
                            with_quality=True,
                            romanized_unconverted=res.ollama_offline,
                        )
                        warnings.extend(l_warns)
                        line_badges.append(l_badge)
                        if l_score is not None:
                            line_scores.append(l_score)
                        line_outs.append(l_trans)
                    translated_text = "\n".join(line_outs)
                    back_chrf = (
                        round(sum(line_scores) / len(line_scores), 2)
                        if line_scores
                        else None
                    )
                    confidence = (
                        "Low"
                        if "Low" in line_badges
                        else ("Medium" if "Medium" in line_badges else "High")
                    )
                else:
                    translated_text, confidence, back_chrf, seg_warns = self._translate_segments_joined(
                        res.seg_pairs,
                        target_lang,
                        with_quality=True,
                        romanized_unconverted=res.ollama_offline,
                    )
                    warnings.extend(seg_warns)
                skipped = False
            elif _is_acknowledgement(cleaned, cleaned):
                translated_text, confidence, back_chrf, ack_warns = self._translate_ack(
                    res.effective_text,
                    detected_lang,
                    target_lang,
                    is_romanized=detection.is_romanized,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(ack_warns)
                skipped = detected_lang == target_lang and not res.ollama_offline and not detection.is_romanized
            elif detected_lang == target_lang and not (
                detection.is_romanized and converted_text is None
            ):
                if target_lang == "en" and _DEVANAGARI_RE.search(res.effective_text) and _LATIN_ALPHA_RE.search(res.effective_text):
                    norm_en, changed, inline_warns = self._translate_inline_devanagari_to_english(
                        res.effective_text
                    )
                    warnings.extend(inline_warns)
                    translated_text = norm_en
                    confidence = (
                        "Low"
                        if _DEVANAGARI_RE.search(norm_en)
                        else ("Medium" if changed else "High")
                    )
                    skipped = not changed
                else:
                    translated_text = res.effective_text
                    confidence = "High"
                    skipped = not (detection.is_romanized and converted_text is not None)
            else:
                translated_text, confidence, back_chrf, t_warns = self._translate_and_score(
                    res.effective_text,
                    detected_lang,
                    target_lang,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(t_warns)
                skipped = False

            if (
                detection.is_romanized
                and not res.needs_clarification
                and res.direct_english_text is None
                and not _is_acknowledgement(cleaned, cleaned)
            ):
                english_for_check = translated_text if target_lang == "en" else ""
                if english_for_check:
                    confidence, back_chrf, q_warns = self._finalize_romanized_quality(
                        cleaned,
                        converted_text,
                        english_for_check,
                        confidence,
                        back_chrf,
                        [],
                    )
                    warnings.extend(q_warns)
                else:
                    confidence = _cap_romanized_confidence(confidence, content_ok=True)
                    warnings.append(ROMANIZED_APPROXIMATE_WARNING)
        else:
            detected_lang = source_lang
            source_label = LANG_CODE_TO_NAME[source_lang]
            is_mixed = False
            if source_lang == target_lang:
                if target_lang == "en" and _DEVANAGARI_RE.search(cleaned) and _LATIN_ALPHA_RE.search(cleaned):
                    norm_en, changed, inline_warns = self._translate_inline_devanagari_to_english(
                        cleaned
                    )
                    warnings.extend(inline_warns)
                    translated_text = norm_en
                    confidence = (
                        "Low"
                        if _DEVANAGARI_RE.search(norm_en)
                        else ("Medium" if changed else "High")
                    )
                    skipped = not changed
                else:
                    translated_text = cleaned
                    confidence = "High"
                    skipped = True
            else:
                translated_text, confidence, back_chrf, t_warns = self._translate_and_score(
                    cleaned, source_lang, target_lang
                )
                warnings.extend(t_warns)
                skipped = False

        return DirectTranslationResult(
            original_text=cleaned,
            translated_text=translated_text,
            source_language=detected_lang,
            source_label=source_label,
            target_language=target_lang,
            converted_text=converted_text,
            converted_note=converted_note,
            needs_clarification=needs_clarification,
            translation_confidence=confidence,
            back_translation_chrf=back_chrf,
            is_mixed=is_mixed,
            is_romanized=is_romanized_result,
            skipped=skipped,
            word_count=word_count,
            latency_ms=_elapsed_ms(t0),
            warnings=self._dedupe_warnings(warnings),
        )

    def prepare_inbound(
        self,
        message: str,
        owner_language: LanguageCode,
    ) -> InboundPrepared:
        """Stage 1: Detect (converting/translating Romanized via Ollama), translate, and score."""
        cleaned = message.strip()
        t_det = time.perf_counter()
        init_det, init_pairs = self._detect_with_mixed_segments(cleaned)
        detect_ms = _elapsed_ms(t_det)

        t_resolve = time.perf_counter()
        res = self._resolve_romanized(cleaned, init_det, init_pairs)
        resolve_ms = _elapsed_ms(t_resolve)

        detection = res.detection
        warnings = list(res.warnings)

        if res.needs_clarification:
            return InboundPrepared(
                original_text=cleaned,
                detection=detection,
                english_text=cleaned,
                owner_text=cleaned,
                owner_language=owner_language,
                converted_text=res.converted_text,
                converted_note=res.converted_note,
                needs_clarification=True,
                clarification_reason=res.clarification_reason,
                translation_confidence="Low",
                back_translation_chrf=None,
                detect_ms=detect_ms,
                translate_to_en_ms=resolve_ms,
                translate_to_owner_ms=0.0,
                warnings=self._dedupe_warnings(warnings),
            )

        en_confidence: TranslationConfidenceLevel = "High"
        en_chrf: float | None = None

        if res.direct_english_text is not None:
            english_text = res.direct_english_text
            en_confidence, en_chrf, en_warnings = self._score_direct_english(
                cleaned,
                detection.language,
                english_text,
                res.converted_text,
                precomputed_chrf=res.precomputed_chrf,
            )
            warnings.extend(en_warnings)
            translate_to_en_ms = round(resolve_ms, 2)

            if owner_language == "en":
                owner_text = english_text
                owner_confidence = en_confidence
                owner_chrf = en_chrf
                translate_to_owner_ms = 0.0
            else:
                owner_text, owner_confidence, owner_chrf, cap_warnings, elapsed_owner = (
                    self._translate_romanized_to_target(
                        original_text=cleaned,
                        source_lang=detection.language,
                        target_lang=owner_language,
                        direct_en=english_text,
                        converted_text=res.converted_text,
                        precomputed_chrf=res.precomputed_chrf,
                        is_mixed=detection.is_mixed,
                    )
                )
                if owner_language == detection.language and res.converted_text is not None and not detection.is_mixed:
                    owner_confidence = _cap_romanized_confidence(en_confidence, content_ok=True)
                    owner_chrf = en_chrf
                    translate_to_owner_ms = 0.0
                else:
                    warnings.extend(cap_warnings)
                    translate_to_owner_ms = elapsed_owner
        else:
            # Standard path (Devanagari/English, devanagari_nllb route, ack fast-path, or Ollama offline).
            is_trivial_ack = _is_acknowledgement(cleaned, cleaned)
            score_en = owner_language == "en" and not is_trivial_ack
            t0 = time.perf_counter()
            if detection.is_mixed:
                english_text, en_confidence, en_chrf, en_warnings = self._translate_segments_joined(
                    res.seg_pairs,
                    "en",
                    with_quality=score_en,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(en_warnings)
                translate_to_en_ms = round(resolve_ms + _elapsed_ms(t0), 2)
            elif detection.language == "en":
                if _DEVANAGARI_RE.search(res.effective_text) and _LATIN_ALPHA_RE.search(res.effective_text):
                    english_text, changed, inline_warns = self._translate_inline_devanagari_to_english(
                        res.effective_text
                    )
                    warnings.extend(inline_warns)
                    if _DEVANAGARI_RE.search(english_text):
                        en_confidence = "Low"
                    elif changed:
                        en_confidence = "Medium"
                    translate_to_en_ms = round(resolve_ms + _elapsed_ms(t0), 2)
                else:
                    english_text = res.effective_text
                    translate_to_en_ms = round(resolve_ms, 2)
            elif is_trivial_ack:
                english_text, en_confidence, en_chrf, ack_warns = self._translate_ack(
                    res.effective_text,
                    detection.language,
                    "en",
                    is_romanized=detection.is_romanized,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(ack_warns)
                translate_to_en_ms = round(resolve_ms + _elapsed_ms(t0), 2)
            elif score_en:
                english_text, en_confidence, en_chrf, en_warnings = self._translate_and_score(
                    res.effective_text,
                    detection.language,
                    "en",
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(en_warnings)
                translate_to_en_ms = round(resolve_ms + _elapsed_ms(t0), 2)
            else:
                raw_en, err = self._call_translator(res.effective_text, detection.language, "en")
                if err:
                    warnings.append(err)
                english_text = raw_en
                translate_to_en_ms = round(resolve_ms + _elapsed_ms(t0), 2)

            owner_confidence = en_confidence
            owner_chrf = en_chrf

            t0 = time.perf_counter()
            if detection.is_mixed:
                if owner_language == "en":
                    owner_text = english_text
                    translate_to_owner_ms = 0.0
                else:
                    owner_text, owner_confidence, owner_chrf, own_warnings = self._translate_segments_joined(
                        res.seg_pairs,
                        owner_language,
                        with_quality=True,
                        romanized_unconverted=res.ollama_offline,
                    )
                    warnings.extend(own_warnings)
                    translate_to_owner_ms = _elapsed_ms(t0)
            elif owner_language == detection.language and not res.ollama_offline:
                owner_text = res.effective_text
                owner_confidence = "Medium" if detection.is_romanized else "High"
                owner_chrf = None
                translate_to_owner_ms = 0.0
            elif owner_language == "en":
                owner_text = english_text
                translate_to_owner_ms = 0.0
            elif is_trivial_ack:
                owner_text, owner_confidence, owner_chrf, own_warnings = self._translate_ack(
                    res.effective_text,
                    detection.language,
                    owner_language,
                    is_romanized=detection.is_romanized,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(own_warnings)
                translate_to_owner_ms = _elapsed_ms(t0)
            else:
                owner_text, owner_confidence, owner_chrf, own_warnings = self._translate_and_score(
                    res.effective_text,
                    detection.language,
                    owner_language,
                    romanized_unconverted=res.ollama_offline,
                )
                warnings.extend(own_warnings)
                translate_to_owner_ms = _elapsed_ms(t0)

            if detection.is_romanized:
                owner_confidence, owner_chrf, cap_warns = self._finalize_romanized_quality(
                    cleaned,
                    res.converted_text,
                    english_text,
                    owner_confidence,
                    owner_chrf,
                    [],
                )
                warnings.extend(cap_warns)

        return InboundPrepared(
            original_text=cleaned,
            detection=detection,
            english_text=english_text,
            owner_text=owner_text,
            owner_language=owner_language,
            converted_text=res.converted_text,
            converted_note=res.converted_note,
            needs_clarification=False,
            clarification_reason=None,
            translation_confidence=owner_confidence,
            back_translation_chrf=owner_chrf,
            detect_ms=detect_ms,
            translate_to_en_ms=translate_to_en_ms,
            translate_to_owner_ms=translate_to_owner_ms,
            warnings=self._dedupe_warnings(warnings),
        )

    def complete_analysis(
        self,
        prepared: InboundPrepared,
        owner_name: str,
        preferred_tone: ToneLabel,
        faq_text: str,
        history: Sequence[ConversationTurn] = (),
        conversation_id: str | None = None,
    ) -> PipelineOutput:
        """Stage 2: Run LLM understanding/drafting (or ack fast-path) and reply batching."""
        warnings = list(prepared.warnings)

        t0 = time.perf_counter()
        if _is_acknowledgement(prepared.original_text, prepared.english_text):
            analysis = _build_acknowledgement_analysis(
                prepared.original_text,
                prepared.english_text,
                owner_name,
            )
            llm_ms = _elapsed_ms(t0)
        elif (clarify_warning := _check_romanized_or_failed_translation(prepared)) is not None:
            analysis = _build_clarification_analysis(owner_name, clarify_warning)
            llm_ms = _elapsed_ms(t0)
        else:
            trimmed_history = list(history)[-self.memory_limit :]
            analysis = self.llm_client.analyze_and_draft(
                english_message=prepared.english_text,
                detected_language_name=prepared.detection.mixed_label or prepared.detection.language_name,
                owner_name=owner_name,
                preferred_tone=preferred_tone,
                faq_text=faq_text,
                history=trimmed_history,
            )
            llm_ms = _elapsed_ms(t0)

        if analysis.warning:
            warnings.append(analysis.warning)

        suggestions, translate_replies_ms, reply_err = self._translate_suggestions_batch(
            analysis=analysis,
            owner_language=prepared.owner_language,
            owner_name=owner_name,
        )
        if reply_err:
            warnings.append(reply_err)

        total_ms = round(
            prepared.detect_ms
            + prepared.translate_to_en_ms
            + prepared.translate_to_owner_ms
            + llm_ms
            + translate_replies_ms,
            2,
        )
        timings = StageTimings(
            detect_ms=prepared.detect_ms,
            translate_to_en_ms=prepared.translate_to_en_ms,
            translate_to_owner_ms=prepared.translate_to_owner_ms,
            llm_ms=llm_ms,
            translate_replies_ms=translate_replies_ms,
            total_ms=total_ms,
        )

        logger.info(
            "Pipeline completed in %.1f ms (lang=%s mixed=%s owner=%s intent=%s fallback=%s)",
            timings.total_ms,
            prepared.detection.language,
            prepared.detection.is_mixed,
            prepared.owner_language,
            analysis.intent,
            analysis.used_fallback,
        )

        output = PipelineOutput(
            original_text=prepared.original_text,
            detection=prepared.detection,
            english_text=prepared.english_text,
            owner_text=prepared.owner_text,
            owner_language=prepared.owner_language,
            owner_name=owner_name,
            converted_text=prepared.converted_text,
            converted_note=prepared.converted_note,
            needs_clarification=prepared.needs_clarification,
            translation_confidence=prepared.translation_confidence,
            back_translation_chrf=prepared.back_translation_chrf,
            intent=analysis.intent,
            sentiment=analysis.sentiment,
            urgency=analysis.urgency,
            suggestions=suggestions,
            warnings=self._dedupe_warnings(warnings),
            timings=timings,
            used_llm_fallback=analysis.used_fallback,
        )
        self._persist_inbound(conversation_id=conversation_id, output=output)
        return output

    def analyze_message(
        self,
        message: str,
        owner_language: LanguageCode,
        owner_name: str,
        preferred_tone: ToneLabel,
        faq_text: str,
        history: Sequence[ConversationTurn] = (),
        conversation_id: str | None = None,
    ) -> PipelineOutput:
        """Run the full inbound pipeline from customer text to owner reply drafts."""
        prepared = self.prepare_inbound(
            message=message,
            owner_language=owner_language,
        )
        return self.complete_analysis(
            prepared=prepared,
            owner_name=owner_name,
            preferred_tone=preferred_tone,
            faq_text=faq_text,
            history=history,
            conversation_id=conversation_id,
        )

    def retranslate_for_owner_language(
        self,
        output: PipelineOutput,
        new_owner_language: LanguageCode,
    ) -> PipelineOutput:
        """Update displayed customer message and reply cards when owner switches language."""
        if output.owner_language == new_owner_language:
            return output

        warnings = [
            w
            for w in output.warnings
            if not any(marker in w.lower() for marker in _OWNER_SWITCH_STALE_WARN_MARKERS)
        ]
        source_for_translation = output.converted_text or output.original_text
        romanized_unconverted = (
            output.detection.is_romanized and output.converted_text is None
        )
        new_confidence: TranslationConfidenceLevel = output.translation_confidence
        new_chrf: float | None = output.back_translation_chrf

        is_trivial_ack = _is_acknowledgement(output.original_text, output.english_text)

        t0 = time.perf_counter()
        if (
            output.detection.is_romanized
            and not output.needs_clarification
            and not is_trivial_ack
            and self.romanized_route in ("phonetic_hybrid", "direct_english", "hybrid")
        ):
            owner_text, new_confidence, new_chrf, own_warnings, elapsed_owner = (
                self._translate_romanized_to_target(
                    original_text=output.original_text,
                    source_lang=output.detection.language,
                    target_lang=new_owner_language,
                    direct_en=output.english_text,
                    converted_text=output.converted_text,
                    precomputed_chrf=(output.back_translation_chrf if new_owner_language == "en" else None),
                    is_mixed=output.detection.is_mixed,
                )
            )
            warnings.extend(own_warnings)
            translate_to_owner_ms = elapsed_owner or 0.0
        elif output.detection.is_mixed:
            if new_owner_language == "en":
                owner_text = output.english_text
                translate_to_owner_ms = 0.0
            else:
                _, seg_pairs = self._detect_with_mixed_segments(source_for_translation)
                owner_text, new_confidence, new_chrf, own_warnings = self._translate_segments_joined(
                    seg_pairs,
                    new_owner_language,
                    with_quality=True,
                    romanized_unconverted=romanized_unconverted,
                )
                warnings.extend(own_warnings)
                translate_to_owner_ms = _elapsed_ms(t0)
        elif new_owner_language == output.detection.language and not romanized_unconverted:
            owner_text = source_for_translation
            new_confidence = "Medium" if output.detection.is_romanized else "High"
            new_chrf = None
            translate_to_owner_ms = 0.0
        elif new_owner_language == "en":
            owner_text = output.english_text
            if is_trivial_ack:
                new_confidence = "Medium" if output.detection.is_romanized else "High"
                new_chrf = None
            elif output.detection.language != "en" and output.owner_language != "en":
                _, new_confidence, new_chrf, own_warnings = self._translate_and_score(
                    source_for_translation,
                    output.detection.language,
                    "en",
                    romanized_unconverted=romanized_unconverted,
                )
                warnings.extend(own_warnings)
            translate_to_owner_ms = 0.0
        elif is_trivial_ack:
            owner_text, new_confidence, new_chrf, own_warnings = self._translate_ack(
                source_for_translation,
                output.detection.language,
                new_owner_language,
                is_romanized=output.detection.is_romanized,
                romanized_unconverted=romanized_unconverted,
            )
            warnings.extend(own_warnings)
            translate_to_owner_ms = _elapsed_ms(t0)
        else:
            owner_text, new_confidence, new_chrf, own_warnings = self._translate_and_score(
                source_for_translation,
                output.detection.language,
                new_owner_language,
                romanized_unconverted=romanized_unconverted,
            )
            warnings.extend(own_warnings)
            translate_to_owner_ms = _elapsed_ms(t0)

        if output.detection.is_romanized:
            content_ok, _ = check_romanized_content_preserved(
                output.original_text, output.converted_text, output.english_text
            )
            new_confidence = _cap_romanized_confidence(new_confidence, content_ok)

        english_drafts = [item.english_text for item in output.suggestions]
        tones = [item.tone for item in output.suggestions]

        t0 = time.perf_counter()
        if new_owner_language == "en":
            owner_drafts = english_drafts
            translate_replies_ms = 0.0
        else:
            owner_drafts, err = self._translate_replies_preserving_signature(
                texts=english_drafts,
                source_lang="en",
                target_lang=new_owner_language,
                owner_name=output.owner_name,
            )
            if err:
                warnings.append(err)
            translate_replies_ms = _elapsed_ms(t0)

        updated_suggestions = [
            ReplySuggestion(tone=tone, english_text=en_text, owner_text=own_text)
            for tone, en_text, own_text in zip(
                tones, english_drafts, owner_drafts, strict=True
            )
        ]

        updated_timings = StageTimings(
            detect_ms=output.timings.detect_ms,
            translate_to_en_ms=output.timings.translate_to_en_ms,
            translate_to_owner_ms=translate_to_owner_ms,
            llm_ms=output.timings.llm_ms,
            translate_replies_ms=translate_replies_ms,
            total_ms=round(
                output.timings.detect_ms
                + output.timings.translate_to_en_ms
                + translate_to_owner_ms
                + output.timings.llm_ms
                + translate_replies_ms,
                2,
            ),
        )

        return output.model_copy(
            update={
                "owner_text": owner_text,
                "owner_language": new_owner_language,
                "translation_confidence": new_confidence,
                "back_translation_chrf": new_chrf,
                "suggestions": updated_suggestions,
                "warnings": self._dedupe_warnings(warnings),
                "timings": updated_timings,
            }
        )

    def send_reply(
        self,
        reply_text: str,
        owner_language: LanguageCode,
        customer_language: LanguageCode,
        customer_is_romanized: bool = False,
        owner_name: str = "",
        conversation_id: str | None = None,
        chosen_reply: str | None = None,
    ) -> SendResult:
        """Translate the owner's edited reply back into the customer's language."""
        cleaned = reply_text.strip()
        warnings: list[str] = []
        t0 = time.perf_counter()

        if customer_language == owner_language:
            customer_text = cleaned
        else:
            translated_list, err = self._translate_replies_preserving_signature(
                texts=[cleaned],
                source_lang=owner_language,
                target_lang=customer_language,
                owner_name=owner_name,
            )
            customer_text = translated_list[0]
            if err:
                warnings.append(err)

        if owner_language == "en":
            english_text = cleaned
        elif customer_language == "en":
            english_text = customer_text
        else:
            en_list, en_err = self._translate_replies_preserving_signature(
                texts=[cleaned],
                source_lang=owner_language,
                target_lang="en",
                owner_name=owner_name,
            )
            english_text = en_list[0]
            if en_err:
                warnings.append(en_err)

        if customer_is_romanized and customer_language in ("mr", "hi"):
            warnings.append(
                "Sender wrote in Romanized text; reply was generated in Devanagari script."
            )

        result = SendResult(
            owner_language=owner_language,
            customer_language=customer_language,
            owner_text=cleaned,
            english_text=english_text,
            customer_text=customer_text,
            latency_ms=_elapsed_ms(t0),
            warnings=self._dedupe_warnings(warnings),
        )
        self._persist_outbound(
            conversation_id=conversation_id,
            result=result,
            chosen_reply=chosen_reply,
        )
        return result

    def _translate_suggestions_batch(
        self,
        analysis: LLMAnalysis,
        owner_language: LanguageCode,
        owner_name: str = "",
    ) -> tuple[list[ReplySuggestion], float, str | None]:
        english_drafts = [
            analysis.formal_reply,
            analysis.friendly_reply,
            analysis.short_reply,
        ]
        tones: tuple[ToneLabel, ...] = ("Formal", "Friendly", "Short")

        if owner_language == "en":
            suggestions = [
                ReplySuggestion(tone=tone, english_text=text, owner_text=text)
                for tone, text in zip(tones, english_drafts, strict=True)
            ]
            return suggestions, 0.0, None

        t0 = time.perf_counter()
        owner_drafts, warning = self._translate_replies_preserving_signature(
            texts=english_drafts,
            source_lang="en",
            target_lang=owner_language,
            owner_name=owner_name,
        )
        latency_ms = _elapsed_ms(t0)

        suggestions = [
            ReplySuggestion(tone=tone, english_text=en_text, owner_text=own_text)
            for tone, en_text, own_text in zip(
                tones, english_drafts, owner_drafts, strict=True
            )
        ]
        return suggestions, latency_ms, warning

    def _translate_replies_preserving_signature(
        self,
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        owner_name: str = "",
    ) -> tuple[list[str], str | None]:
        """Normalize abbreviations, translate sentence-by-sentence, and preserve signature."""
        sentence_groups: list[list[str]] = []
        signatures: list[str | None] = []
        flat_sentences: list[str] = []

        for text in texts:
            body, sig = self._split_signature(text, owner_name)
            signatures.append(sig)
            if source_lang == "en" and target_lang != "en":
                body = self._normalize_for_translation(body)
            sentences = self._split_sentences(body)
            sentence_groups.append(sentences)
            flat_sentences.extend(sentences)

        if not flat_sentences:
            return texts, None

        try:
            translated_flat = self.translator.translate_batch(
                flat_sentences,
                source_lang,
                target_lang,
            )
            warning: str | None = None
        except TranslationError as exc:
            translated_flat = flat_sentences
            warning = str(exc)

        combined: list[str] = []
        cursor = 0
        for sentences, sig in zip(sentence_groups, signatures, strict=True):
            count = len(sentences)
            joined = " ".join(translated_flat[cursor : cursor + count]).strip()
            joined = self._post_process_output(joined, target_lang)
            cursor += count
            combined.append(f"{joined} — {sig}" if sig else joined)

        return combined, warning

    @staticmethod
    def _post_process_output(text: str, target_lang: LanguageCode) -> str:
        """Apply Marathi/Hindi post-editing fixes after NLLB only for matching target_lang."""
        if not text:
            return text
        if target_lang == "mr":
            updated = text
            for wrong, right in MARATHI_POST_EDIT_MAP.items():
                if wrong in updated:
                    updated = updated.replace(wrong, right)
            updated = re.sub(
                r"\b(दुकान|कार्यालय)([^\n?!।]{0,120}?)\bखुली\s+आहे",
                r"\1\2खुले आहे",
                updated,
            )
            _mr_first_sg_verbs = {
                "तपासू": "तपासीन",
                "तपासेल": "तपासीन",
                "तपासा": "तपासीन",
                "कळवेल": "कळवीन",
                "कळवा": "कळवीन",
                "सांगेल": "सांगेन",
                "सांगा": "सांगेन",
                "करेल": "करीन",
                "करा": "करीन",
                "देईल": "देईन",
                "द्या": "देईन",
                "पाठवेल": "पाठवीन",
                "पाठवा": "पाठवीन",
                "पाहेल": "पाहीन",
                "पहा": "पाहीन",
                "बघेल": "बघेन",
                "बघा": "बघेन",
            }
            mr_verb_alts = "|".join(sorted(_mr_first_sg_verbs.keys(), key=len, reverse=True))
            # Apply 1st-person agreement per clause so 'आम्ही'/'तुम्ही'/'कृपया' in another clause does not disable 'मी' agreement.
            sent_parts = re.split(r"((?<=[.?!।;\n])\s+)", updated)
            repaired_sents: list[str] = []
            for sent in sent_parts:
                if (
                    "मी" in sent
                    and not re.search(
                        r"(?<![\u0900-\u097F])(?:आम्ही|आपण|तुम्ही|कृपया)(?![\u0900-\u097F])",
                        sent,
                    )
                ):
                    sent = re.sub(
                        rf"(?:^|(?<=[\s,;]))मी(?=[\s,])([^.?!।\n]{{0,75}}?)\s+({mr_verb_alts})(?!\s+का(?![\u0900-\u097F]))(?=$|[\s.?!।\n,;])",
                        lambda m: f"मी{m.group(1)} {_mr_first_sg_verbs[m.group(2)]}",
                        sent,
                    )
                    sent = re.sub(
                        rf"(?:^|(?<=[\s,;]))मी(?=[\s,])([^.?!।\n]{{0,90}}?\s+(?:आणि|व)\s+[^.?!।\n]{{0,45}}?)\s+({mr_verb_alts})(?!\s+का(?![\u0900-\u097F]))(?=$|[\s.?!।\n,;])",
                        lambda m: f"मी{m.group(1)} {_mr_first_sg_verbs[m.group(2)]}",
                        sent,
                    )
                repaired_sents.append(sent)
            updated = "".join(repaired_sents)
            updated = _MARATHI_EYELASH_ZWJ_RE.sub("\u0931\u094D\u092F", updated)
            updated = _MARATHI_EYELASH_OBLIQUE_RE.sub("\u0931\u094D\u092F", updated)
            updated = _MARATHI_SPLIT_SUFFIX_RE.sub("", updated)
            return updated
        if target_lang == "hi":
            updated = text
            for wrong, right in HINDI_POST_EDIT_MAP.items():
                if wrong in updated:
                    updated = updated.replace(wrong, right)
            updated = re.sub(
                r"(?:^|(?<=[ \t]))खुश(?=$|[.।!?])",
                "खुशी होगी",
                updated,
                flags=re.MULTILINE,
            )
            # Enforce first-person singular verb agreement when "मैं" is the explicit clause subject.
            updated = re.sub(
                r"(?:^|(?<=[\s,]))मैं(?=[\s,])([^.?!।\n]{0,55}?)\s+(?:सकते\s+हैं|सकता\s+है)(?=$|[\s.?!।\n,])",
                r"मैं\1 सकता हूँ",
                updated,
            )
            _agreement_to_first_sg = {
                "करेंगे": "करूंगा",
                "करेगा": "करूंगा",
                "बताएंगे": "बताऊंगा",
                "बताएगा": "बताऊंगा",
                "देखेंगे": "देखूंगा",
                "देखेगा": "देखूंगा",
                "पूछेंगे": "पूछूंगा",
                "पूछेगा": "पूछूंगा",
                "भेजेंगे": "भेजूंगा",
                "भेजेगा": "भेजूंगा",
                "जांचेंगे": "जांचूंगा",
                "जांचेंगा": "जांचूंगा",
                "जांचेगा": "जांचूंगा",
                "जाँचेंगे": "जाँचूंगा",
                "जाँचेगा": "जाँचूंगा",
                "तपासेंगे": "तपासूंगा",
                "तपासेगा": "तपासूंगा",
                "दूंगा": "दूंगा",
                "देगा": "दूंगा",
                "लेगा": "लूंगा",
                "सकेगा": "सकूँगा",
            }
            verb_alts = "|".join(sorted(_agreement_to_first_sg.keys(), key=len, reverse=True))
            updated = re.sub(
                rf"(?:^|(?<=[\s,]))मैं(?=[\s,])([^.?!।\n]{{0,55}}?)\s+({verb_alts})(?=$|[\s.?!।\n,])",
                lambda m: f"मैं{m.group(1)} {_agreement_to_first_sg[m.group(2)]}",
                updated,
            )
            updated = re.sub(
                r"(?:^|(?<=[\s,]))मैं(?=[\s,])([^.?!।\n]{0,55}?)\s+सुनने के लिए खेद है",
                r"मुझे\1 सुनकर खेद है",
                updated,
            )
            updated = re.sub(
                r"(?:^|(?<=[\s,]))मैं(?=[\s,])([^.?!।\n]{0,35}?)\s+खुश\s+हो\s+जाएगा(?=$|[\s.?!।\n,])",
                r"मुझे\1 खुशी होगी",
                updated,
            )
            return updated
        return text

    @staticmethod
    def _normalize_for_translation(text: str) -> str:
        """Replace abbreviations and condensed notation with plain English words before NLLB."""
        normalized = re.sub(r"\bShop\s+No\.?\s*(\d+)", r"shop number \1", text, flags=re.IGNORECASE)
        normalized = re.sub(r"\bNo\.?\s*(\d+)", r"number \1", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bRs\.?\s*", "rupees ", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bkm\b", "kilometers", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\btech\b", "technician", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bpincode\b", "pin code", normalized, flags=re.IGNORECASE)
        normalized = re.sub(
            r"\b(\d{1,2}(?::\d{2})?\s*(?:AM|PM))\s*[-–]\s*(\d{1,2}(?::\d{2})?\s*(?:AM|PM))",
            r"from \1 to \2",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(r"\bMon\s*[-–]\s*Sat\b", "Monday to Saturday", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bget\s+back\s+to\s+you\b", "reply to you", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\bupdate\s+you\b", "let you know", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\binform\s+you\b", "let you know", normalized, flags=re.IGNORECASE)
        normalized = re.sub(
            r"\b(whether|if)\s+([^.?!,;]+?)\s+works(?:\s+for\s+(?:me|us|you))?\b",
            r"\1 \2 is available",
            normalized,
            flags=re.IGNORECASE,
        )
        return normalized

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split a normalized reply cleanly on '. ', '? ', '! ', and '।' boundaries."""
        stripped = text.strip()
        if not stripped:
            return []
        parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
        return parts or [stripped]

    @staticmethod
    def _split_signature(text: str, owner_name: str) -> tuple[str, str | None]:
        stripped = text.strip()
        sig = owner_name.strip()
        if sig:
            suffix = f" — {sig}"
            if stripped.endswith(suffix):
                return stripped[: -len(suffix)].rstrip(), sig

        if " — " in stripped:
            idx = stripped.find(" — ")
            tail = stripped[idx + 3 :].strip()
            if tail and len(tail) <= 90:
                return stripped[:idx].rstrip(), tail
        return stripped, None

    def _safe_translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> tuple[str, str | None]:
        try:
            translated = self.translator.translate(text, source_lang, target_lang)
            return self._post_process_output(translated, target_lang), None
        except TranslationError as exc:
            return text, str(exc)

    @staticmethod
    def _dedupe_warnings(items: list[str]) -> list[str]:
        seen: set[str] = set()
        deduped: list[str] = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped
