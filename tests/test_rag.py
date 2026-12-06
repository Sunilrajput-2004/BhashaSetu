"""Unit tests for optional owner-notes retrieval and stemming (core/rag.py)."""

from __future__ import annotations

from core.rag import notes_mention_visit_slots, retrieve_relevant_notes


def test_empty_notes_returns_empty_string() -> None:
    assert retrieve_relevant_notes("", "Can we meet tomorrow?", top_k=2) == ""
    assert retrieve_relevant_notes("   \n ", "What is your address?", top_k=2) == ""


def test_irrelevant_notes_returns_empty_string(sample_owner_notes: str) -> None:
    retrieved = retrieve_relevant_notes(
        sample_owner_notes,
        "Which season is best for a trip to Shimla?",
        top_k=2,
    )
    assert retrieved == ""


def test_stemming_matches_sundays_to_sunday(sample_owner_notes: str) -> None:
    retrieved = retrieve_relevant_notes(
        sample_owner_notes,
        "Are you available on Sundays?",
        top_k=2,
    )
    assert "Sunday: 11:00 AM to 4:00 PM" in retrieved
    assert "FC Road" not in retrieved


def test_address_only_retrieved_when_requested(sample_owner_notes: str) -> None:
    meeting_res = retrieve_relevant_notes(
        sample_owner_notes,
        "Can we reschedule our Friday call?",
        top_k=2,
    )
    assert "FC Road" not in meeting_res
    assert "3:00 PM and 5:00 PM" in meeting_res

    addr_res = retrieve_relevant_notes(
        sample_owner_notes,
        "Can you send me your address?",
        top_k=2,
    )
    assert "FC Road" in addr_res


def test_visit_slot_detection_only_when_present_in_notes(sample_owner_notes: str) -> None:
    assert notes_mention_visit_slots(sample_owner_notes) is False
    visit_notes = "Home visit slots: 11 AM - 1 PM within 3 km."
    assert notes_mention_visit_slots(visit_notes) is True
