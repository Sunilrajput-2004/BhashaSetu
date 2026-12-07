"""Unit tests for text normalization, token masking, chunking, and truncation retry."""

from __future__ import annotations

from typing import Any

import pytest

from config import LanguageCode
from core.detect import LanguageDetector
from core.pipeline import BhashaSetuPipeline
from core.text_prep import (
    estimate_token_count,
    looks_truncated,
    mask_and_normalize,
    rejoin_translated_lines,
    restore_tokens,
    split_into_chunks,
)
from core.translate import NLLBTranslator
from tests.conftest import FakeTranslator, SpyLLMClient


class _DummyTokenizer:
    src_lang = ""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class _DummyModel:
    pass


def test_mask_and_restore_preserves_entities_and_normalizes_input() -> None:
    raw = (
        "PLEASEEE   CONTACT   Rohan Sharma AT +91-98220-12345 OR rohan.sharma@example.com "
        "ON 15/12/2026 AT 4:30 PM FOR ₹1,500!! CHECK HTTPS://EXAMPLE.COM/AAAA @team 🙏"
    )
    prepared = mask_and_normalize(raw, source_lang="en")

    # ALL CAPS normalized, repeated letters/spaces collapsed, URL/email/proper-name untouched via tokens.
    assert "please" in prepared.text.lower()
    assert "pleaseee" not in prepared.text.lower()
    assert "   " not in prepared.text
    assert "+91-98220-12345" not in prepared.text
    assert "rohan.sharma@example.com" not in prepared.text
    assert "15/12/2026" not in prepared.text
    assert "4:30 PM" not in prepared.text
    assert "₹1,500" not in prepared.text
    assert "HTTPS://EXAMPLE.COM/AAAA" not in prepared.text
    assert "@team" not in prepared.text
    assert "🙏" not in prepared.text
    assert "Rohan Sharma" not in prepared.text

    restored = restore_tokens(prepared.text, prepared.tokens)
    for token in (
        "+91-98220-12345",
        "rohan.sharma@example.com",
        "15/12/2026",
        "4:30 PM",
        "₹1,500",
        "HTTPS://EXAMPLE.COM/AAAA",
        "@team",
        "🙏",
        "Rohan Sharma",
    ):
        assert token in restored


def test_chunking_and_rejoin_preserves_paragraphs_bullets_and_500_words() -> None:
    sent = "तुमच्या प्रकल्पाची सर्व कामे वेळेत पूर्ण केली जातील आणि प्रत्येक टप्प्यावर अचूक माहिती दिली जाईल."
    para1 = " ".join([sent] * 30)  # > 400 words
    para2 = "नवीन मुद्दे खालीलप्रमाणे आहेत:\n- पहिला मुद्दा स्पष्ट आहे.\n- दुसरा मुद्दा वेळेत पूर्ण होईल."
    doc = f"{para1}\n\n{para2}"
    assert len(doc.split()) >= 450

    plans = split_into_chunks(doc, max_tokens=120, count_tokens=estimate_token_count)
    all_chunks = [c for p in plans for c in p.chunks]
    assert len(all_chunks) >= 5
    assert all(estimate_token_count(c) <= 120 for c in all_chunks)

    translated_chunks = [f"T({c})" for c in all_chunks]
    rejoined = rejoin_translated_lines(plans, translated_chunks)
    assert "\n\n" in rejoined
    lines = rejoined.splitlines()
    assert lines[1] == ""
    assert lines[3].startswith("- T(")
    assert lines[4].startswith("- T(")


def test_run_on_text_without_punctuation_splits_cleanly() -> None:
    run_on = " and ".join(
        ["this is a long run on message about planning our team schedule together"] * 18
    )
    plans = split_into_chunks(run_on, max_tokens=120, count_tokens=estimate_token_count)
    chunks = [c for p in plans for c in p.chunks]
    assert len(chunks) >= 2
    assert all(estimate_token_count(c) <= 120 for c in chunks)


def test_translator_same_language_skip_and_truncation_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translator = NLLBTranslator(
        chunk_max_tokens=120,
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(),
    )
    nllb_calls: list[list[str]] = []

    def fake_nllb_batch(
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        nllb_calls.append(list(texts))
        outputs: list[str] = []
        for item in texts:
            if len(item.split()) > 12:
                # Simulate clipped NLLB output on oversized chunk -> triggers retry.
                outputs.append("Clipped...")
            else:
                outputs.append(f"[{source_lang}->{target_lang}] {item}")
        return outputs

    monkeypatch.setattr(translator, "_run_nllb_batch", fake_nllb_batch)

    # Same language must skip NLLB completely.
    assert translator.translate("तुम्ही कसे आहात?", "mr", "mr") == "तुम्ही कसे आहात?"
    assert translator.translate_batch(["hello"], "en", "en") == ["hello"]
    assert nllb_calls == []

    # 18-word sentence triggers clipped initial output, then auto-splits and retries cleanly.
    long_sentence = (
        "This first clause describes Monday schedule in detail, "
        "and the second clause confirms Tuesday logistics with team members."
    )
    out = translator.translate(long_sentence, "en", "hi")
    assert len(nllb_calls) >= 2
    assert "Clipped" not in out
    assert "[en->hi]" in out


def test_looks_truncated_heuristics() -> None:
    src = "This detailed paragraph explains the full itinerary for the five day trip carefully."
    assert looks_truncated(src, "This detailed") is True
    assert looks_truncated(src, "This detailed paragraph explains the,") is True
    assert looks_truncated(src, "This detailed paragraph explains the entire itinerary cleanly.") is False


def test_direct_mr_hi_translation_and_translate_tab_without_ollama(
    detector: LanguageDetector,
) -> None:
    class FailingLLM(SpyLLMClient):
        def is_available(self) -> bool:
            return False

        def analyze_and_draft(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM must never be called by translate_text")

    translator = FakeTranslator(fn=lambda text, src, tgt: f"[{src}->{tgt}] {text}")
    pipeline = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=FailingLLM(),  # type: ignore[arg-type]
    )

    # prepare_inbound translates Hindi -> Marathi directly for owner view (NOT via English).
    prep = pipeline.prepare_inbound("क्या आप कल शाम को मिल सकते हैं?", owner_language="mr")
    assert prep.owner_text.startswith("[hi->mr]")

    # Same-language skip in translate_text.
    same = pipeline.translate_text("नमस्कार, कसे आहात?", source_lang="auto", target_lang="mr")
    assert same.skipped is True
    assert same.translated_text == "नमस्कार, कसे आहात?"

    # Direct Hindi -> Marathi via translate_text without calling Ollama.
    direct = pipeline.translate_text(
        "क्या आप कल शाम को मिल सकते हैं?",
        source_lang="auto",
        target_lang="mr",
    )
    assert direct.skipped is False
    assert direct.source_language == "hi"
    assert direct.translated_text.startswith("[hi->mr]")


def test_mask_and_restore_preserves_refids_dates_currencies_mentions_and_emojis() -> None:
    raw = (
        "Order #ORD-4052 and invoice INV-2026-089 (ref TXN987654) for Priya Nair:\n"
        "- Scheduled on 04-Dec-2026 & 18/12/2026 at 10:15 AM ⏰\n"
        "- Paid $250.50 or 1500₹ via www.bhashasetu.in.\n"
        "- Reach out to @rohan_k. for updates!"
    )
    prepared = mask_and_normalize(raw, source_lang="en")

    for secret in (
        "#ORD-4052",
        "INV-2026-089",
        "TXN987654",
        "Priya Nair",
        "04-Dec-2026",
        "18/12/2026",
        "10:15 AM",
        "⏰",
        "$250.50",
        "1500₹",
        "www.bhashasetu.in",
        "@rohan_k",
    ):
        assert secret not in prepared.text, f"{secret!r} was not masked"

    # Trailing punctuation after @mention and URL must remain outside placeholders.
    assert ". for updates!" in prepared.text
    assert ".\n-" in prepared.text

    # Placeholder restoration recovers tokens even when NLLB adds internal spacing.
    spaced = prepared.text.replace("XZ0Q", "XZ 0 Q").replace("XZ1Q", "XZ1 Q")
    restored = restore_tokens(spaced, prepared.tokens)
    for token in (
        "#ORD-4052",
        "INV-2026-089",
        "TXN987654",
        "Priya Nair",
        "04-Dec-2026",
        "18/12/2026",
        "10:15 AM",
        "⏰",
        "$250.50",
        "1500₹",
        "www.bhashasetu.in.",
        "@rohan_k.",
    ):
        assert token in restored


def test_time_punctuation_digit_normalization_and_missing_entity_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prep_time = mask_and_normalize("Please reply before 6 PM.", source_lang="en")
    assert prep_time.text == "Please reply before XZ0Q."
    assert prep_time.tokens == {0: "6 PM"}

    prep_num = mask_and_normalize("शुक्रवारी दुपारी ३ वाजता कॉल ठेवता येईल का?", source_lang="mr")
    assert prep_num.tokens == {0: "३"}
    assert restore_tokens("Can we call Friday at XZ0Q?", prep_num.tokens, target_lang="en") == (
        "Can we call Friday at 3?"
    )

    translator = NLLBTranslator(
        chunk_max_tokens=120,
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(),
    )

    def fake_drop_batch(
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        # Simulate NLLB dropping the parenthesized second reference ID (XZ1Q).
        out: list[str] = []
        for item in texts:
            out.append(item.replace("(XZ1Q)", "").replace("  ", " ").strip())
        return out

    monkeypatch.setattr(translator, "_run_nllb_batch", fake_drop_batch)
    recovered = translator.translate(
        "Order #ORD-4052 (INV-2026-089) will be ready today.",
        "en",
        "mr",
    )
    assert "#ORD-4052" in recovered
    assert "INV-2026-089" in recovered


def test_nllb_prefers_local_cache_before_hub_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """NLLBTranslator loads from local cache without network when available, and falls back on OSError."""
    tok_calls: list[dict[str, object]] = []
    mod_calls: list[dict[str, object]] = []

    class _FakeModel(_DummyModel):
        generation_config = None

        def to(self, device: str) -> "_FakeModel":
            return self

        def eval(self) -> "_FakeModel":
            return self

    def fake_tok(name: str, **kwargs: object) -> _DummyTokenizer:
        tok_calls.append({"name": name, **kwargs})
        return _DummyTokenizer()

    def fake_mod(name: str, **kwargs: object) -> _FakeModel:
        mod_calls.append({"name": name, **kwargs})
        return _FakeModel()

    monkeypatch.setattr("core.translate.AutoTokenizer.from_pretrained", fake_tok)
    monkeypatch.setattr("core.translate.AutoModelForSeq2SeqLM.from_pretrained", fake_mod)

    NLLBTranslator(model_name="facebook/nllb-200-distilled-600M")
    assert tok_calls == [{"name": "facebook/nllb-200-distilled-600M", "local_files_only": True}]
    assert mod_calls[0]["local_files_only"] is True

    # Simulate cache miss on first local_files_only attempt -> single fallback without local_files_only
    tok_calls.clear()
    mod_calls.clear()

    def fake_tok_miss(name: str, **kwargs: object) -> _DummyTokenizer:
        tok_calls.append({"name": name, **kwargs})
        if kwargs.get("local_files_only"):
            raise OSError("not in local cache")
        return _DummyTokenizer()

    monkeypatch.setattr("core.translate.AutoTokenizer.from_pretrained", fake_tok_miss)
    NLLBTranslator(model_name="facebook/nllb-200-distilled-600M")
    assert len(tok_calls) == 2
    assert tok_calls[0].get("local_files_only") is True
    assert "local_files_only" not in tok_calls[1]
    assert "local_files_only" not in mod_calls[0]


def test_indic_clock_hour_before_baje_or_wajta_avoids_invented_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translator = NLLBTranslator(
        chunk_max_tokens=120,
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(),
    )
    seen_inputs: list[str] = []

    def fake_nllb(
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        seen_inputs.extend(texts)
        return ["Can I book an appointment at 3:00 p.m.?" for _ in texts]

    monkeypatch.setattr(translator, "_run_nllb_batch", fake_nllb)
    translated = translator.translate(
        "क्या मैं परसों दोपहर 3 बजे अपॉइंटमेंट ले सकता हूँ?",
        "hi",
        "en",
    )
    assert seen_inputs == ["क्या मैं परसों दोपहर 3 बजे अपॉइंटमेंट ले सकता हूँ?"]
    assert translated == "Can I book an appointment at 3:00 p.m.?"
    assert "(3)" not in translated

    # If NLLB drops the released digit anyway, recovery restores it cleanly.
    def drop_nllb(
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        return ["Will you meet tomorrow evening?"]

    monkeypatch.setattr(translator, "_run_nllb_batch", drop_nllb)
    recovered = translator.translate("क्या कल शाम 5 बजे मिल सकते हैं?", "hi", "en")
    assert "(5)" in recovered


def test_contextual_entity_release_preserves_names_dates_times_and_avoids_xz_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Distinct multi-sentence inputs stay separated in chunks so NLLB retains pronouns across sentences.
    plans = split_into_chunks(
        "My name is Rahul. I want to meet you tomorrow morning at 10.",
        max_tokens=120,
        count_tokens=estimate_token_count,
    )
    assert len(plans) == 1
    assert plans[0].chunks == [
        "My name is Rahul.",
        "I want to meet you tomorrow morning at 10.",
    ]

    # Phonetically transliterated XZ placeholder ('एक्सझेड0क्यू') is still restored cleanly.
    assert (
        restore_tokens("Order एक्सझेड0क्यू confirmed.", {0: "#ORD-4052"}, target_lang="mr")
        == "Order #ORD-4052 confirmed."
    )

    translator = NLLBTranslator(
        chunk_max_tokens=120,
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(),
    )
    seen_chunks: list[str] = []

    def fake_contextual_nllb(
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        seen_chunks.extend(texts)
        out: list[str] = []
        for t in texts:
            if "Rahul" in t and "morning at 10" not in t:
                out.append("माझे नाव राहुल आहे.")
            elif "morning at 10" in t:
                out.append("मला उद्या सकाळी १० वाजता भेटायचं आहे.")
            elif "5:30 PM" in t:
                out.append("ऑर्डर XZ0Q वर 18/12/2026 सायंकाळी साडेपाच वाजता येईल.")
            elif "3" in t and "call" in t:
                out.append("Can I call you tomorrow at 3pm?")
            else:
                out.append(t)
        return out

    monkeypatch.setattr(translator, "_run_nllb_batch", fake_contextual_nllb)

    # Human entities (Rahul, 10, 5:30 PM, 18/12/2026) remain visible to NLLB while #ORD-4052 stays XZ0Q.
    mr_out = translator.translate(
        "My name is Rahul. I want to meet you tomorrow morning at 10.",
        "en",
        "mr",
    )
    assert mr_out == "माझे नाव राहुल आहे. मला उद्या सकाळी १० वाजता भेटायचं आहे."
    assert any("Rahul" in c for c in seen_chunks)
    assert any("morning at 10." in c for c in seen_chunks)

    order_out = translator.translate(
        "Order #ORD-4052 arrives 18/12/2026 at 5:30 PM.",
        "en",
        "mr",
    )
    assert "#ORD-4052" in order_out
    assert "18/12/2026" in order_out
    assert "साडेपाच" in order_out and "(5:30" not in order_out

    # Joined clock forms ('3pm?') must not trigger redundant parenthesized '(3)' suffix.
    call_out = translator.translate("उद्या दुपारी 3 वाजता call करू का?", "mr", "en")
    assert call_out == "Can I call you tomorrow at 3pm?"
    assert "(3)" not in call_out

    # Abbreviations ('Rs.', 'No.') do not split sentences mid-clause, and currency values stay protected.
    currency_plans = split_into_chunks(
        "Order XZ0Q for Rs. 1500 arrives at Shop No. 4 tomorrow.",
        max_tokens=120,
        count_tokens=estimate_token_count,
    )
    assert len(currency_plans) == 1
    assert currency_plans[0].chunks == ["Order XZ0Q for Rs. 1500 arrives at Shop No. 4 tomorrow."]
    seen_chunks.clear()
    cur_out = translator.translate("Order #ORD-4052 for Rs. 1500 will arrive on 18/12/2026.", "en", "hi")
    assert "#ORD-4052" in cur_out
    assert "Rs. 1500" in cur_out
    assert any("XZ1Q" in c for c in seen_chunks)

    # Whole-hour clock times whose ':00' NLLB drops (e.g. '10:00 AM' -> 'सकाळी १०') must not append '(10:00 AM)'.
    from core.translate import _numeric_entity_survived

    assert _numeric_entity_survived("10:00 AM", "आज सकाळी १० ते संध्याकाळी ६ वाजेपर्यंत कार्यालय खुले आहे.") is True
    assert _numeric_entity_survived("6:00 PM", "आज सकाळी १० ते संध्याकाळी ६ वाजेपर्यंत कार्यालय खुले आहे.") is True
    assert _numeric_entity_survived("10:30 AM", "आज सकाळी १० वाजेपर्यंत कार्यालय खुले आहे.") is False
