"""Tests for dataset integrity and evaluation metric utilities (evaluate.py)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

import evaluate
from config import TEST_SET_PATH
from core.schemas import ALLOWED_INTENTS
from tests.conftest import FakeTranslator, SpyLLMClient


def test_test_set_csv_composition_and_labels() -> None:
    samples = evaluate.load_test_dataset(TEST_SET_PATH)
    assert len(samples) == 40

    counts = Counter((s.true_lang, s.script) for s in samples)
    assert counts[("mr", "devanagari")] == 14
    assert counts[("mr", "roman")] == 6
    assert counts[("hi", "devanagari")] == 10
    assert counts[("hi", "roman")] == 4
    assert counts[("en", "roman")] == 6

    for sample in samples:
        assert sample.true_intent in ALLOWED_INTENTS
        if sample.script == "devanagari":
            assert sample.ref_en.strip() != ""
        else:
            assert sample.ref_en == ""


def test_stratified_intent_selection_covers_all_intents() -> None:
    samples = evaluate.load_test_dataset(TEST_SET_PATH)
    selected_ids = evaluate.select_stratified_intent_indices(samples, target_count=15)
    assert len(selected_ids) == 15

    selected_intents = {s.true_intent for s in samples if s.index in selected_ids}
    assert selected_intents == set(ALLOWED_INTENTS)


def test_run_evaluation_with_mocked_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        evaluate,
        "NLLBTranslator",
        lambda: FakeTranslator(fn=lambda text, src, tgt: "Will you come to the meeting tomorrow?"),
    )
    monkeypatch.setattr(evaluate, "OllamaLLMClient", SpyLLMClient)

    out_dir = tmp_path / "results"
    report = evaluate.run_evaluation(
        csv_path=TEST_SET_PATH,
        output_dir=out_dir,
        skip_llm=False,
        limit=10,
    )

    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()
    assert report["metadata"]["total_rows"] == 10
    assert report["intent"]["skipped"] is False
    assert report["intent"]["evaluated_count"] == 10
    assert report["translation"]["count"] == 10
    assert len(report["translation"]["worst_examples"]) == 5
