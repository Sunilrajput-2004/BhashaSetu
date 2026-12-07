"""General input normalization, token masking/restoration, chunking, and truncation checks."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

TokenCounter = Callable[[str], int]

_PLACEHOLDER_PREFIX: Final[str] = "XZ"
_PLACEHOLDER_SUFFIX: Final[str] = "Q"
_PLACEHOLDER_RE = re.compile(r"(?:XZ|एक्सझेड)\s*(\d+)\s*(?:Q|क्यू)", re.IGNORECASE)
_DEVANAGARI_DIGITS_RE = re.compile(r"[\u0966-\u096F]")
_DEVANAGARI_TO_ASCII_DIGITS: Final[dict[int, str]] = str.maketrans("०१२३४५६७८९", "0123456789")

_STRUCTURAL_ENTITY_RE = re.compile(
    r"(?P<url>(?:https?://|www\.)[^\s<>()\[\]{}\"']*[^\s<>()\[\]{}\"'.,!?;:\u0964])"
    r"|(?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
    r"|(?P<mention>(?<!\w)@[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*)"
    r"|(?P<emoji>[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF\U0001F1E6-\U0001F1FF]"
    r"(?:[\uFE0F\U0001F3FB-\U0001F3FF]|\u200D[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF])*)"
    r"|(?P<refid>(?<!\w)(?-i:#[A-Z0-9]{2,10}(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,10}-\d+(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,6}\d{4,12}\b|#\d{3,10}\b))"
    r"|(?P<date>\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b"
    r"|\b\d{1,2}[-/](?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:[-/]\d{2,4})?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:,?\s+\d{2,4})?\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{2,4})?\b)"
    r"|(?P<phone>(?:\+\d{1,3}[\s.-]?)(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}(?:[\s.-]?\d{3,6})+"
    r"|\b\d{2,5}-\d{3,8}(?:-\d{2,5})?\b"
    r"|\b\d{10,13}\b)"
    r"|(?P<time>\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:[Aa]\.[Mm]\.|[Pp]\.[Mm]\.|[Aa][Mm]|[Pp][Mm]))?(?=$|\W)|\b\d{1,2}\s*(?:[Aa]\.[Mm]\.|[Pp]\.[Mm]\.|[Aa][Mm]|[Pp][Mm])(?=$|\W))"
    r"|(?P<currency>(?:₹|\$|€|£)\s*\d+(?:,\d+)*(?:\.\d+)?|\b(?:Rs\.?|INR|USD|EUR)\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:₹|Rs\.?|(?:INR|USD|EUR)\b))",
    re.UNICODE | re.IGNORECASE,
)

_NUMBER_OR_NAME_RE = re.compile(
    r"(?P<placeholder>XZ\d+Q)"
    r"|(?P<number>\b\d+(?:,\d+)*(?:\.\d+)?\b)"
    r"|(?P<proper>(?<![A-Za-z0-9_])[A-Z][a-z]{1,}(?:\s+[A-Z][a-z]{1,})*)",
    re.UNICODE,
)

_NON_NAME_TITLE_WORDS: Final[frozenset[str]] = frozenset(
    {
        "Hi", "Hello", "Hey", "Dear", "Please", "Thanks", "Thank", "Sorry",
        "Yes", "No", "Okay", "Ok", "Sure", "Note", "Today", "Tomorrow",
        "Yesterday", "Morning", "Afternoon", "Evening", "Night", "English",
        "Hindi", "Marathi", "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday", "January", "February", "March",
        "April", "May", "June", "July", "August", "September", "October",
        "November", "December", "The", "This", "That", "There", "Here",
        "When", "Where", "What", "Which", "Who", "How", "Why", "Will",
        "Can", "Could", "Would", "Should", "May", "Our", "Your", "We",
    }
)

_BULLET_PREFIX_RE = re.compile(r"^(\s*(?:[-*•●◦▪]|\d+[.)])\s+)(.*)$")
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.?!\u0964])(?<!\bRs\.)(?<!\brs\.)(?<!\bNo\.)(?<!\bno\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bDr\.)(?<!\bSt\.)\s+"
)
_SOFT_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[,;:\u2014\u2013])\s+")
_CONJUNCTION_SPLIT_RE = re.compile(
    r"\s+(?=(?:and|but|so|because|however|therefore|while|although|किंवा|आणि|पण|कारण|और|लेकिन|क्योंकि|इसलिए)\s+)",
    re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_REPEATED_ASCII_RE = re.compile(r"([A-Za-z])\1{2,}")
_REPEATED_PUNCT_RE = re.compile(r"([!?।])\1{2,}")
_REPEATED_MATRA_RE = re.compile(r"([\u093E-\u094C\u0901-\u0903])\1+")


@dataclass(frozen=True, slots=True)
class PreparedTranslationInput:
    """Normalized and token-masked text paired with restoration table."""

    text: str
    tokens: dict[int, str]


@dataclass(frozen=True, slots=True)
class LinePlan:
    """Line-level structure separating optional bullet prefixes from chunked bodies."""

    bullet_prefix: str
    chunks: list[str]
    is_blank: bool = False


def estimate_token_count(text: str) -> int:
    """Conservative multilingual NLLB token estimator used when tokenizer is unavailable."""
    stripped = text.strip()
    if not stripped:
        return 0
    deva_chars = len(_DEVANAGARI_RE.findall(stripped))
    words = len(stripped.split())
    if deva_chars > 0:
        return max(words * 2, len(stripped) // 3)
    return max(int(words * 1.4), len(stripped) // 4)


def _normalize_segment(text: str) -> str:
    """Normalize elongation, ALL CAPS Latin lines, and whitespace outside placeholders."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    out_lines: list[str] = []

    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", raw_line).strip()
        if not line:
            out_lines.append("")
            continue

        # Detect shouting ALL-CAPS lines (ignore placeholders XZ<n>Q and TitleCase names).
        parts = re.split(r"(XZ\d+Q)", line)
        non_placeholder_text = " ".join(part for idx, part in enumerate(parts) if idx % 2 == 0)
        latin_words = [w for w in re.findall(r"[A-Za-z]+", non_placeholder_text) if len(w) >= 2]
        upper_words = [w for w in latin_words if w.isupper()]
        has_all_caps_shouting = (
            len(latin_words) >= 2
            and len(upper_words) >= 2
            and (len(upper_words) / len(latin_words)) >= 0.6
        )

        rebuilt_parts: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                rebuilt_parts.append(part)
                continue
            cleaned_part = _REPEATED_ASCII_RE.sub(r"\1", part)
            cleaned_part = _REPEATED_MATRA_RE.sub(r"\1", cleaned_part)
            cleaned_part = _REPEATED_PUNCT_RE.sub(r"\1", cleaned_part)
            if has_all_caps_shouting:
                cleaned_part = re.sub(
                    r"\b[A-Z]{2,}\b",
                    lambda m: m.group(0).lower(),
                    cleaned_part,
                )
            rebuilt_parts.append(cleaned_part)

        cleaned_line = "".join(rebuilt_parts)
        if has_all_caps_shouting:
            cleaned_line = re.sub(
                r"(^|[.?!]\s+)([a-z])",
                lambda m: m.group(1) + m.group(2).upper(),
                cleaned_line,
            )
        out_lines.append(cleaned_line)

    collapsed = "\n".join(out_lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _is_sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip()
    if not before:
        return True
    if before[-1] in ".?!\u0964\n:-•*":
        return True
    if _BULLET_PREFIX_RE.match(before.split("\n")[-1] + " "):
        return True
    return False


def mask_and_normalize(
    text: str,
    source_lang: str | None = None,
) -> PreparedTranslationInput:
    """Mask entities/numbers/names with XZ<n>Q tokens and normalize casual formatting."""
    tokens: dict[int, str] = {}
    counter = 0

    def next_placeholder(value: str) -> str:
        nonlocal counter
        while True:
            token = f"{_PLACEHOLDER_PREFIX}{counter}{_PLACEHOLDER_SUFFIX}"
            counter += 1
            if token not in text:
                tokens[int(token[len(_PLACEHOLDER_PREFIX) : -len(_PLACEHOLDER_SUFFIX)])] = value
                return token

    # 1. Mask URLs, emails, mentions, emojis, phones, dates, times, currency first.
    step1 = _STRUCTURAL_ENTITY_RE.sub(
        lambda m: next_placeholder(m.group(0)),
        text,
    )

    # 2. Normalize casual spelling, ALL CAPS Latin text, and whitespace cleanly.
    step2 = _normalize_segment(step1)

    # 3. Mask standalone numbers and proper Latin names outside sentence-start stopwords.
    src_is_indic = source_lang in ("mr", "hi")

    def mask_second_pass(m: re.Match[str]) -> str:
        if m.group("placeholder"):
            return m.group(0)
        if m.group("number"):
            return next_placeholder(m.group(0))
        proper = m.group("proper")
        if proper:
            words = proper.split()
            if len(words) == 1 and proper in _NON_NAME_TITLE_WORDS:
                return proper
            if _is_sentence_start(step2, m.start()) and not src_is_indic:
                return proper
            return next_placeholder(proper)
        return m.group(0)

    masked = _NUMBER_OR_NAME_RE.sub(mask_second_pass, step2)
    return PreparedTranslationInput(text=masked, tokens=tokens)


def _format_restored_value(value: str, target_lang: str | None = None) -> str:
    """Normalize Devanagari digits to ASCII when translating into English."""
    if target_lang == "en" and _DEVANAGARI_DIGITS_RE.search(value):
        return value.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    return value


def restore_tokens(
    text: str,
    tokens: dict[int, str],
    target_lang: str | None = None,
) -> str:
    """Restore XZ<n>Q placeholders back into their exact original values."""
    restored = text
    if tokens and restored:
        restored = _PLACEHOLDER_RE.sub(
            lambda m: _format_restored_value(
                tokens[int(m.group(1))], target_lang=target_lang
            )
            if int(m.group(1)) in tokens
            else m.group(0),
            restored,
        )
    if target_lang == "en" and restored and _DEVANAGARI_DIGITS_RE.search(restored):
        restored = restored.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    return restored


def find_missing_token_ids(translated_text: str, tokens: dict[int, str]) -> list[int]:
    """Return token IDs from ``tokens`` whose placeholders did not survive translation."""
    if not tokens:
        return []
    present = {int(m.group(1)) for m in _PLACEHOLDER_RE.finditer(translated_text or "")}
    return [tid for tid in tokens if tid not in present]


def recover_missing_tokens(
    source_masked: str,
    restored_text: str,
    tokens: dict[int, str],
    missing_ids: list[int],
    target_lang: str | None = None,
) -> str:
    """Deterministically re-insert masked entities dropped by seq2seq translation."""
    if not missing_ids or not restored_text:
        return restored_text

    out = restored_text
    source_order = [int(m.group(1)) for m in _PLACEHOLDER_RE.finditer(source_masked)]
    missing_set = set(missing_ids)

    for idx, tid in enumerate(source_order):
        if tid not in missing_set or tid not in tokens:
            continue
        val = _format_restored_value(tokens[tid], target_lang=target_lang)
        if not val or val in out:
            continue

        is_parenthesized = bool(
            re.search(rf"\(\s*XZ{tid}Q\s*\)", source_masked, re.IGNORECASE)
        )
        insert_fragment = f" ({val})" if is_parenthesized else f" {val}"

        # Anchor immediately after the nearest preceding surviving token when available.
        inserted = False
        for prev_tid in reversed(source_order[:idx]):
            prev_val = _format_restored_value(tokens.get(prev_tid, ""), target_lang=target_lang)
            if prev_val and prev_val in out:
                pos = out.find(prev_val) + len(prev_val)
                out = f"{out[:pos]}{insert_fragment}{out[pos:]}"
                inserted = True
                break

        if not inserted:
            # Otherwise insert safely before sentence-ending punctuation.
            tail_match = re.search(r"[.?!\u0964]+$", out.rstrip())
            if tail_match:
                base = out.rstrip()[: tail_match.start()]
                out = f"{base} ({val}){tail_match.group(0)}"
            else:
                out = f"{out.rstrip()} ({val})"

    return out


def _split_long_unit(
    text: str,
    max_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Split an oversized unit using punctuation, conjunctions, and word bounds."""
    stripped = text.strip()
    if not stripped:
        return []
    if count_tokens(stripped) <= max_tokens:
        return [stripped]

    # Try clause punctuation, then conjunctions.
    for splitter in (_SOFT_CLAUSE_BOUNDARY_RE, _CONJUNCTION_SPLIT_RE):
        parts = [p.strip() for p in splitter.split(stripped) if p.strip()]
        if len(parts) > 1:
            packed = _pack_parts(parts, max_tokens, count_tokens, recurse=False)
            if all(count_tokens(item) <= max_tokens for item in packed):
                return packed

    # Fallback: clean word-level split guaranteed within max_tokens.
    words = stripped.split()
    if len(words) <= 1:
        return [stripped]

    chunks: list[str] = []
    current_words: list[str] = []
    for word in words:
        candidate_words = [*current_words, word]
        candidate_str = " ".join(candidate_words)
        if current_words and count_tokens(candidate_str) > max_tokens:
            chunks.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words = candidate_words
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def _pack_parts(
    parts: list[str],
    max_tokens: int,
    count_tokens: TokenCounter,
    recurse: bool = True,
) -> list[str]:
    """Keep sentences separate (only merging tiny <20-token fragments) up to max_tokens."""
    chunks: list[str] = []
    buffer: list[str] = []
    tiny_merge_limit = min(4, max_tokens)

    for part in parts:
        clean_part = part.strip()
        if not clean_part:
            continue
        part_tokens = count_tokens(clean_part)
        if recurse and part_tokens > max_tokens:
            if buffer:
                chunks.append(" ".join(buffer))
                buffer = []
            chunks.extend(_split_long_unit(clean_part, max_tokens, count_tokens))
            continue

        if buffer:
            buf_str = " ".join(buffer)
            if (
                count_tokens(buf_str) < tiny_merge_limit
                and part_tokens < tiny_merge_limit
                and count_tokens(f"{buf_str} {clean_part}") <= max_tokens
            ):
                buffer.append(clean_part)
                continue
            chunks.append(buf_str)
            buffer = [clean_part]
        else:
            buffer = [clean_part]

    if buffer:
        chunks.append(" ".join(buffer))
    return chunks


def split_into_chunks(
    text: str,
    max_tokens: int = 120,
    count_tokens: TokenCounter | None = None,
) -> list[LinePlan]:
    """Split text into line plans preserving blank paragraph breaks, bullets, and chunk limits."""
    counter = count_tokens or estimate_token_count
    lines = text.splitlines()
    plans: list[LinePlan] = []

    for line in lines:
        if not line.strip():
            plans.append(LinePlan(bullet_prefix="", chunks=[], is_blank=True))
            continue

        bullet_match = _BULLET_PREFIX_RE.match(line)
        if bullet_match:
            prefix = bullet_match.group(1)
            body = bullet_match.group(2).strip()
        else:
            prefix = ""
            body = line.strip()

        if not body:
            plans.append(LinePlan(bullet_prefix=prefix, chunks=[], is_blank=False))
            continue

        sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(body) if s.strip()]
        chunks = _pack_parts(sentences or [body], max_tokens=max_tokens, count_tokens=counter)
        plans.append(LinePlan(bullet_prefix=prefix, chunks=chunks, is_blank=False))

    return plans


def rejoin_translated_lines(plans: list[LinePlan], translated_chunks: list[str]) -> str:
    """Reassemble translated chunks back into original paragraphs, newlines, and bullets."""
    cursor = 0
    out_lines: list[str] = []
    for plan in plans:
        if plan.is_blank:
            out_lines.append("")
            continue
        if not plan.chunks:
            out_lines.append(plan.bullet_prefix.rstrip())
            continue
        n_chunks = len(plan.chunks)
        line_body = " ".join(
            part.strip()
            for part in translated_chunks[cursor : cursor + n_chunks]
            if part and part.strip()
        )
        cursor += n_chunks
        out_lines.append(f"{plan.bullet_prefix}{line_body}".strip() if not plan.bullet_prefix else f"{plan.bullet_prefix}{line_body}")

    return "\n".join(out_lines)


def split_chunk_smaller(chunk: str) -> list[str]:
    """Split a chunk cleanly in half for truncation retry."""
    stripped = chunk.strip()
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(stripped) if s.strip()]
    if len(sentences) >= 2:
        mid = len(sentences) // 2
        return [" ".join(sentences[:mid]), " ".join(sentences[mid:])]

    for splitter in (_SOFT_CLAUSE_BOUNDARY_RE, _CONJUNCTION_SPLIT_RE):
        clauses = [c.strip() for c in splitter.split(stripped) if c.strip()]
        if len(clauses) >= 2:
            mid = len(clauses) // 2
            return [" ".join(clauses[:mid]), " ".join(clauses[mid:])]

    words = stripped.split()
    if len(words) < 6:
        return [stripped]
    mid = len(words) // 2
    return [" ".join(words[:mid]), " ".join(words[mid:])]


def looks_truncated(source_chunk: str, translated_chunk: str) -> bool:
    """Detect clipped NLLB output (much shorter than source or ending mid-sentence)."""
    src = source_chunk.strip()
    out = translated_chunk.strip()
    if not src:
        return False
    if not out:
        return True

    src_words = src.split()
    out_words = out.split()
    if len(src_words) < 6:
        return False

    # Output lost an unreasonable proportion of words or dropped a sentence.
    if len(src_words) >= 8 and len(out_words) < max(2, int(len(src_words) * 0.45)):
        return True

    src_sents = [s for s in _SENTENCE_BOUNDARY_RE.split(src) if s.strip()]
    out_sents = [s for s in _SENTENCE_BOUNDARY_RE.split(out) if s.strip()]
    if (
        len(src_sents) >= 2
        and len(out_sents) < len(src_sents)
        and len(out_words) < int(len(src_words) * 0.80)
    ):
        return True

    # Source had clear sentence punctuation, but output ended mid-clause or cut short.
    if src[-1] in ".?!\u0964":
        if out[-1] in ",;:-(" or out.endswith("..."):
            return True
        if (
            len(src_words) >= 14
            and out[-1] not in ".?!\u0964\"')"
            and len(out_words) < int(len(src_words) * 0.65)
        ):
            return True

    return False
