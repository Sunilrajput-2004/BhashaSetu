"""Lightweight keyword retrieval over optional owner notes."""

from __future__ import annotations

import re
from typing import Final

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a", "an", "and", "are", "at", "be", "by", "can", "could", "do", "does",
        "for", "from", "have", "how", "i", "if", "in", "is", "it", "me", "my",
        "of", "on", "or", "our", "please", "tell", "the", "this", "to", "us",
        "we", "what", "when", "where", "which", "will", "with", "you", "your",
    }
)

_ADDRESS_INTENT_WORDS: Final[frozenset[str]] = frozenset(
    {
        "address", "where", "location", "pata", "kuthe", "kahan",
        "directions", "near", "located", "reach", "map",
    }
)
_VISIT_SLOT_KEYWORDS: Final[tuple[str, ...]] = (
    "visit slot",
    "visit slots",
    "home visit",
    "within 3 km",
)
_VISIT_REPAIR_INTENT_WORDS: Final[frozenset[str]] = frozenset(
    {
        "visit", "home", "slot", "slots", "book", "booking", "repair",
        "repairs", "fix", "broken", "stopped", "technician", "check",
        "inspection", "warranty", "night", "evening",
    }
)

# Domain/topic synonyms to match user phrasing with optional owner notes.
_SYNONYMS: Final[dict[str, tuple[str, ...]]] = {
    "open": ("timing", "hour", "monday", "saturday", "available"),
    "opening": ("timing", "hour", "monday", "saturday"),
    "close": ("timing", "hour", "closed", "holiday"),
    "closed": ("timing", "hour", "holiday"),
    "hour": ("timing", "schedule", "available"),
    "time": ("timing", "hour", "schedule", "slot"),
    "morning": ("timing", "hour", "slot"),
    "evening": ("slot", "visit", "available", "timing"),
    "night": ("slot", "visit", "available"),
    "tomorrow": ("timing", "schedule", "available"),
    "today": ("same", "day", "slot", "available"),
    "weekday": ("monday", "saturday", "timing"),
    "sunday": ("sunday", "timing", "weekend"),
    "weekend": ("saturday", "sunday", "timing"),
    "price": ("rate", "rs", "fee", "cost", "charge"),
    "cost": ("price", "rate", "rs", "fee", "charge"),
    "fee": ("price", "rate", "rs", "charge"),
    "charge": ("price", "rate", "rs", "fee"),
    "rupee": ("rs", "price", "rate"),
    "stopped": ("repair", "warranty", "inspection", "issue"),
    "broken": ("repair", "inspection", "warranty", "issue"),
    "check": ("inspection", "visit"),
    "technician": ("visit", "repair", "inspection", "slot"),
    "visit": ("visit", "slot", "km"),
    "book": ("visit", "slot", "schedule", "appointment"),
    "appointment": ("visit", "slot", "schedule", "meeting"),
    "meeting": ("schedule", "available", "slot", "call", "time"),
    "call": ("schedule", "available", "phone", "meeting"),
    "reschedule": ("schedule", "meeting", "available", "time"),
    "schedule": ("timing", "slot", "available", "meeting"),
    "address": ("address", "location", "road", "pincode"),
    "location": ("address", "road", "pincode"),
    "where": ("address", "location", "directions"),
    "pata": ("address", "location"),
    "kuthe": ("address", "location"),
    "kahan": ("address", "location"),
    "phone": ("contact", "phone", "number", "mobile"),
    "number": ("contact", "phone"),
    "contact": ("contact", "phone", "email"),
    "deliver": ("delivery", "free", "km"),
    "delivery": ("delivery", "free", "km"),
    "pay": ("payment", "upi", "cash", "card"),
    "payment": ("payment", "upi", "cash", "card"),
    "upi": ("payment", "upi"),
    "bill": ("gst", "bill", "invoice"),
    "warranty": ("warranty", "month", "year"),
}


def _stem_token(tok: str) -> str:
    """Apply lightweight English plural/inflection stemming (e.g. 'sundays' -> 'sunday')."""
    if len(tok) <= 3:
        return tok
    if len(tok) > 4 and tok.endswith("ies"):
        return f"{tok[:-3]}y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "sses", "xes", "zes")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    return tok


def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) <= 1 or raw in _STOPWORDS:
            continue
        stemmed = _stem_token(raw)
        if raw not in _STOPWORDS:
            tokens.add(raw)
        if len(stemmed) > 1 and stemmed not in _STOPWORDS:
            tokens.add(stemmed)
    return tokens


def _expand_query_tokens(query: str) -> tuple[set[str], set[str]]:
    """Return (direct_tokens, expanded_tokens) from an English query."""
    direct = _tokenize(query)
    expanded: set[str] = set()
    for tok in direct:
        expanded.update(_SYNONYMS.get(tok, ()))
        stemmed = _stem_token(tok)
        expanded.update(_SYNONYMS.get(stemmed, ()))
    expanded -= direct
    return direct, expanded


def _parse_notes_entries(notes_text: str) -> list[str]:
    """Split optional owner notes into concise section-prefixed lines."""
    entries: list[str] = []
    current_section = ""

    for raw_line in notes_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.endswith(":") and not line.startswith("-"):
            current_section = line[:-1].strip()
            continue

        if line.startswith("-"):
            item = line.lstrip("-").strip()
            if current_section:
                entries.append(f"[{current_section}] {item}")
            else:
                entries.append(item)
        else:
            entries.append(line)

    return entries


def notes_mention_visit_slots(notes_text: str) -> bool:
    """Return True only when optional owner notes explicitly define visit slots or km rules."""
    lowered = notes_text.lower()
    return any(keyword in lowered for keyword in _VISIT_SLOT_KEYWORDS)


def retrieve_relevant_notes(
    notes_text: str,
    query: str,
    top_k: int = 2,
) -> str:
    """Return up to top_k relevant owner-note lines, or '' if notes are empty/irrelevant."""
    cleaned_notes = notes_text.strip()
    if not cleaned_notes:
        return ""

    entries = _parse_notes_entries(cleaned_notes)
    if not entries:
        return ""

    direct_tokens, expanded_tokens = _expand_query_tokens(query)
    if not direct_tokens and not expanded_tokens:
        return ""

    wants_address = bool(direct_tokens & _ADDRESS_INTENT_WORDS)
    wants_visit_slots = bool(direct_tokens & _VISIT_REPAIR_INTENT_WORDS)
    has_visit_slots_policy = notes_mention_visit_slots(cleaned_notes)

    scored: list[tuple[float, int, str]] = []
    for idx, entry in enumerate(entries):
        entry_lower = entry.lower()
        is_address_entry = entry_lower.startswith("address:")
        if is_address_entry and not wants_address:
            continue
        if (
            has_visit_slots_policy
            and any(k in entry_lower for k in _VISIT_SLOT_KEYWORDS)
            and not wants_visit_slots
        ):
            continue

        entry_tokens = _tokenize(entry)
        direct_hits = len(direct_tokens & entry_tokens)
        synonym_hits = len(expanded_tokens & entry_tokens)
        score = direct_hits * 2.0 + synonym_hits * 0.75
        if is_address_entry and wants_address:
            score += 3.0
        if score > 0:
            scored.append((score, -idx, entry))

    if not scored:
        return ""

    scored.sort(reverse=True)
    selected = [entry for _, _, entry in scored[: max(1, top_k)]]
    return "\n".join(f"- {entry}" for entry in selected)


def retrieve_relevant_faq(
    faq_text: str,
    query: str,
    top_k: int = 2,
) -> str:
    """Backwards-compatible alias for retrieve_relevant_notes."""
    return retrieve_relevant_notes(faq_text, query, top_k=top_k)
