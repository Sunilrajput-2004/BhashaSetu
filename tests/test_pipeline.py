"""Integration and guard tests for BhashaSetuPipeline (core/pipeline.py)."""

from __future__ import annotations

import sqlite3

from config import LanguageCode
from core.detect import LanguageDetector
from core.pipeline import (
    BhashaSetuPipeline,
    apply_domain_glossary,
    check_romanized_content_preserved,
    default_reply_language,
)
from core.schemas import PipelineOutput, SendResult
from storage.db import ChatStorage
from tests.conftest import FakeTranslator, SpyLLMClient


def test_acknowledgement_fast_path_handles_multi_phrase_acks(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(
        fn=lambda text, src, tgt: "Okay, thank you." if tgt == "en" else text
    )
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    for msg, expected_sentiment in (
        ("haan, ok, thanks", "positive"),
        ("धन्यवाद, ठीक आहे", "positive"),
        ("ok", "neutral"),
        ("thanks", "positive"),
    ):
        out = pipeline.analyze_message(
            message=msg,
            owner_language="en",
            owner_name="Aarav",
            preferred_tone="Friendly",
            faq_text="",
        )
        assert out.intent == "acknowledgement"
        assert out.sentiment == expected_sentiment
        assert "Noted, thank you" in out.suggestions[0].owner_text
        assert out.suggestions[0].owner_text.endswith("— Aarav")

    assert len(llm.calls) == 0


def test_praise_with_thanks_is_not_treated_as_plain_ack(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(
        fn=lambda text, src, tgt: "Your work was great, thank you!" if tgt == "en" else text
    )
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    pipeline.analyze_message(
        message="तुमचं काम खूप छान झालं, धन्यवाद!",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert len(llm.calls) == 1


def test_romanized_routes_direct_hybrid_and_devanagari_nllb(
    detector: LanguageDetector,
) -> None:
    def mr_translator(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en":
            return "Will you be able to come tomorrow?"
        if src == "en" and tgt == "mr":
            return "मला उद्या येता येईल का?"
        return text

    translator = FakeTranslator(fn=mr_translator)
    llm = SpyLLMClient(
        translit_result=("मला उद्या येता येईल का?", True),
        direct_en_result=("Will you be able to come tomorrow?", True),
    )

    # 1. Explicit direct_english route: skips Devanagari conversion, caps confidence at Medium.
    pipe_direct = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        romanized_route="direct_english",
    )
    out_direct = pipe_direct.analyze_message(
        message="mala udya yeta yeil ka?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_direct.needs_clarification is False
    assert out_direct.converted_text is None
    assert out_direct.english_text == "Will you be able to come tomorrow?"
    assert out_direct.translation_confidence == "Medium"  # Never High for Romanized
    assert "Romanized text, meaning may be approximate." in out_direct.warnings
    assert default_reply_language(out_direct) == "en"
    assert len(llm.direct_en_calls) == 1
    assert len(llm.translit_calls) == 0

    # Switching owner language on direct_english translates English -> Marathi cleanly via NLLB.
    switched_mr = pipe_direct.retranslate_for_owner_language(out_direct, new_owner_language="mr")
    assert switched_mr.owner_language == "mr"
    assert switched_mr.owner_text == "मला उद्या येता येईल का?"
    assert switched_mr.translation_confidence in ("Medium", "Low")

    # 2. Hybrid route: uses direct English + displays pure Devanagari conversion.
    pipe_hybrid = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        romanized_route="hybrid",
    )
    direct_tab = pipe_hybrid.translate_text(
        text="tumhi kase aahat?",
        source_lang="auto",
        target_lang="en",
    )
    assert direct_tab.is_romanized is True
    assert direct_tab.converted_text == "मला उद्या येता येईल का?"
    assert direct_tab.converted_note == "Romanized, converted automatically"
    assert direct_tab.translation_confidence in ("Medium", "Low")
    assert "Romanized text, meaning may be approximate." in direct_tab.warnings

    # 3. Legacy devanagari_nllb route switch still works and caps badge <= Medium.
    pipe_deva = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        romanized_route="devanagari_nllb",
    )
    out_deva = pipe_deva.analyze_message(
        message="mala udya yeta yeil ka?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_deva.converted_text == "मला उद्या येता येईल का?"
    assert out_deva.translation_confidence == "Medium"

    # Acknowledgements bypass both direct_en and transliteration calls.
    before_direct_calls = len(llm.direct_en_calls)
    before_translit_calls = len(llm.translit_calls)
    ack = pipe_direct.analyze_message(
        message="haan, ok, thanks",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert ack.intent == "acknowledgement"
    assert len(llm.direct_en_calls) == before_direct_calls
    assert len(llm.translit_calls) == before_translit_calls


def test_romanized_empty_or_impure_conversion_requests_rephrase(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(fn=lambda text, src, tgt: text)
    for bad_conversion in ("", "still latin words", "माज्या आТम"):
        llm = SpyLLMClient(translit_result=(bad_conversion, True))
        pipeline = BhashaSetuPipeline(
            detector=detector,
            translator=translator,
            llm_client=llm,  # type: ignore[arg-type]
            romanized_route="devanagari_nllb",
        )

        out = pipeline.analyze_message(
            message="tumhi kasa aahat",
            owner_language="en",
            owner_name="Aarav",
            preferred_tone="Friendly",
            faq_text="",
        )
        assert out.needs_clarification is True
        assert out.intent == "general_inquiry"
        assert "could not understand" in out.suggestions[0].owner_text.lower()
        assert all(s.owner_text.endswith("— Aarav") for s in out.suggestions)
        assert len(llm.calls) == 0


def test_romanized_ollama_offline_translates_directly_with_warning(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(
        fn=lambda text, src, tgt: "How are you?" if tgt == "en" else text
    )
    llm = SpyLLMClient(translit_result=("", False), direct_en_result=("", False))
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    out = pipeline.analyze_message(
        message="tumhi kasa aahat",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out.needs_clarification is False
    assert out.converted_text is None
    assert out.translation_confidence == "Low"
    assert any("approximate" in w.lower() or "ollama" in w.lower() for w in out.warnings)

    direct = pipeline.translate_text(
        text="tumhi kasa aahat",
        source_lang="auto",
        target_lang="en",
    )
    assert direct.converted_text is None
    assert direct.translation_confidence == "Low"
    assert any("approximate" in w.lower() or "ollama" in w.lower() for w in direct.warnings)


def test_romanized_content_survival_check_and_badge_downgrade(
    detector: LanguageDetector,
) -> None:
    ok_true, issues_none = check_romanized_content_preserved(
        "Rohan ka parcel 2450 rupaye mein Pune gaya.",
        "रोहन का पार्सल २४५० रुपये में पुणे गया।",
        "Rohan's parcel went to Pune for 2450 rupees.",
    )
    assert ok_true is True and issues_none == []

    # Dropped number & hallucinated city must downgrade Medium -> Low.
    translator = FakeTranslator(fn=lambda text, src, tgt: text)
    llm_dropped = SpyLLMClient(
        direct_en_result=("Her parcel went to Banaras today.", True),
    )
    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm_dropped,  # type: ignore[arg-type]
        romanized_route="direct_english",
    )
    out = pipe.analyze_message(
        message="Rohan ka parcel aaj 2450 rupaye mein Pune bhej do.",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out.translation_confidence == "Low"
    assert any("content check flagged" in w.lower() for w in out.warnings)


def test_mixed_language_splits_detects_translates_and_marks_mixed(
    detector: LanguageDetector,
) -> None:
    def mixed_translator(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en":
            return "I would like to meet tomorrow."
        if src == "en" and tgt == "hi":
            return f"HI({text})"
        if src == "mr" and tgt == "hi":
            return "मैं कल मिलना चाहता हूँ।"
        return text

    translator = FakeTranslator(fn=mixed_translator)
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    out = pipeline.analyze_message(
        message="Hi, मला उद्या भेटायचं आहे. Are you free in the evening?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )

    assert out.detection.is_mixed is True
    assert set(out.detection.detected_languages) == {"en", "mr"}
    assert out.detection.mixed_label is not None
    assert "Mixed:" in out.detection.mixed_label
    assert "English" in out.detection.mixed_label
    assert "Marathi" in out.detection.mixed_label
    assert out.detection.language == "mr"
    assert default_reply_language(out) == "mr"
    assert out.english_text == "Hi, I would like to meet tomorrow. Are you free in the evening?"
    assert len(llm.calls) == 1
    assert "I would like to meet tomorrow" in str(llm.calls[0]["english_message"])

    # Only the Marathi segment was translated -> EN (not the English sentences).
    assert any(call[1] == "mr" and call[2] == "en" for call in translator.single_calls)
    assert not any(call[1] == "en" and call[2] == "en" for call in translator.single_calls)

    # Sending with default reply language ("mr") translates into Marathi cleanly.
    friendly = next(s for s in out.suggestions if s.tone == "Friendly")
    send_mr = pipeline.send_reply(
        reply_text=friendly.owner_text,
        owner_language="en",
        customer_language=default_reply_language(out),
        customer_is_romanized=False,
        owner_name="Aarav",
    )
    assert send_mr.customer_language == "mr"
    assert any(batch[1] == "en" and batch[2] == "mr" for batch in translator.batch_calls)

    # Switching live owner language translates each segment from its own language cleanly.
    switched = pipeline.retranslate_for_owner_language(out, new_owner_language="hi")
    assert switched.owner_language == "hi"
    assert "मैं कल मिलना चाहता हूँ।" in switched.owner_text
    assert "HI(Are you free in the evening?)" in switched.owner_text


def test_default_reply_language_for_romanized_and_acks(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(fn=lambda text, src, tgt: "Okay, thank you." if tgt == "en" else text)
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    ack_roman = pipeline.analyze_message(
        message="haan, ok, thanks",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert default_reply_language(ack_roman) == "en"

    roman_msg = pipeline.analyze_message(
        message="tumhi kasa aahat",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert default_reply_language(roman_msg) == "en"

    ack_deva = pipeline.analyze_message(
        message="धन्यवाद, ठीक आहे",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert default_reply_language(ack_deva) == "mr"


def test_hindi_post_processing_applied_only_for_hi() -> None:
    assert (
        BhashaSetuPipeline._post_process_output(
            "निश्चित रूप से, मैं एक पल में आप के साथ अपने पते साझा करेंगे!",
            "hi",
        )
        == "निश्चित रूप से, मैं एक पल में आप के साथ अपने पते साझा करूंगा!"
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "मैं अपने लैपटॉप के साथ आपकी मदद करेंगे.",
            "hi",
        )
        == "मैं अपने लैपटॉप के साथ आपकी मदद करूंगा."
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "ध्यान दिया, धन्यवाद! किसी भी समय मदद करने के लिए खुश.",
            "hi",
        )
        == "ठीक है, धन्यवाद! किसी भी समय मदद करने के लिए खुशी होगी."
    )
    assert (
        BhashaSetuPipeline._post_process_output("मदद करने के लिए खुश हूँ।", "hi")
        == "मदद करने के लिए खुश हूँ।"
    )
    assert BhashaSetuPipeline._post_process_output("ध्यान दिया", "mr") == "ध्यान दिया"


def test_domain_glossary_fixes_nllb_wings_error_only_for_indic() -> None:
    assert (
        apply_domain_glossary("My wings is not working properly.", source_lang="hi")
        == "My fan is not working properly."
    )
    assert (
        apply_domain_glossary("Wings are noisy today.", source_lang="mr")
        == "Fan are noisy today."
    )
    assert (
        apply_domain_glossary("The bird has white wings.", source_lang="en")
        == "The bird has white wings."
    )


def test_marathi_post_processing_applied_only_for_mr(
    detector: LanguageDetector,
) -> None:
    def marathi_nllb_quirk(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en":
            return "Can you meet tomorrow?"
        if src == "en" and tgt == "mr":
            return "आमची दुकान सकाळी १० वाजता उघडली जाते."
        return text

    translator = FakeTranslator(fn=marathi_nllb_quirk)
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    out_mr = pipeline.analyze_message(
        message="तुम्ही उद्या मीटिंगला येऊ शकाल का?",
        owner_language="mr",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    mr_reply = out_mr.suggestions[0].owner_text
    assert "आमचे दुकान" in mr_reply
    assert "आमची दुकान" not in mr_reply
    assert "उघडते" in mr_reply
    assert BhashaSetuPipeline._post_process_output("आमची दुकान", "hi") == "आमची दुकान"

    # General Marathi oblique eyelash-ra and suffix space fixes (leaving tatsama stems & particles intact).
    assert (
        BhashaSetuPipeline._post_process_output("दुसर्या दुकाना ची मित्रा ला गरज आहे.", "mr")
        == "दुसऱ्या दुकानाची मित्राला गरज आहे."
    )
    assert (
        BhashaSetuPipeline._post_process_output("दुसर\u200d्या दिवशी कार्यशाळा आणि सूर्य", "mr")
        == "दुसऱ्या दिवशी कार्यशाळा आणि सूर्य"
    )
    assert (
        BhashaSetuPipeline._post_process_output("सर्व ठीक आहे ना?", "mr")
        == "सर्व ठीक आहे ना?"
    )


def test_back_translation_confidence_and_low_chrf_retry(
    detector: LanguageDetector,
) -> None:
    src_mr = "तुम्ही उद्या दुपारी शाळेच्या बैठकीला वेळेवर येऊ शकाल का?"

    def improving_fn(
        text: str,
        src: LanguageCode,
        tgt: LanguageCode,
        num_beams: int | None,
        chunk_max_tokens: int | None,
    ) -> str:
        if src == "mr" and tgt == "en":
            if num_beams == 5:
                return "Can you come on time to tomorrow afternoon's school meeting?"
            return "zzzz wrong"
        if src == "en" and tgt == "mr":
            if "school meeting" in text:
                return src_mr
            return "काहीही वेगळे"
        return text

    translator_improved = FakeTranslator(detailed_fn=improving_fn)
    llm = SpyLLMClient()
    pipeline_improved = BhashaSetuPipeline(
        detector=detector,
        translator=translator_improved,
        llm_client=llm,  # type: ignore[arg-type]
    )
    improved = pipeline_improved.translate_text(text=src_mr, source_lang="mr", target_lang="en")
    assert improved.translation_confidence == "High"
    assert improved.back_translation_chrf is not None and improved.back_translation_chrf >= 55.0
    assert any(
        call[1] == "mr" and call[2] == "en" and call[3] == 5 and call[4] == 60
        for call in translator_improved.detailed_calls
    )

    # When retry still yields chrF < 30, keep Low confidence badge and surface warning.
    def still_low_fn(
        text: str,
        src: LanguageCode,
        tgt: LanguageCode,
        num_beams: int | None,
        chunk_max_tokens: int | None,
    ) -> str:
        if src == "mr" and tgt == "en":
            return "unrelated output"
        if src == "en" and tgt == "mr":
            return "अजिबात वेगळा मजकूर"
        return text

    translator_low = FakeTranslator(detailed_fn=still_low_fn)
    pipeline_low = BhashaSetuPipeline(
        detector=detector,
        translator=translator_low,
        llm_client=llm,  # type: ignore[arg-type]
    )
    low_res = pipeline_low.translate_text(text=src_mr, source_lang="mr", target_lang="en")
    assert low_res.translation_confidence == "Low"
    assert low_res.back_translation_chrf is not None and low_res.back_translation_chrf < 30.0
    assert any("confidence" in w.lower() or "review" in w.lower() for w in low_res.warnings)


def test_send_reply_normalizes_splits_sentences_and_preserves_signature(
    detector: LanguageDetector,
) -> None:
    translator = FakeTranslator(fn=lambda text, src, tgt: f"MR({text})")
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    res = pipeline.send_reply(
        reply_text="Visit Shop No. 4, Rs. 200 within 3 km. Share your pincode? — Aarav",
        owner_language="en",
        customer_language="mr",
        customer_is_romanized=False,
        owner_name="Aarav",
    )

    assert len(translator.batch_calls) == 1
    sent_sentences, src_lang, tgt_lang = translator.batch_calls[0]
    assert src_lang == "en"
    assert tgt_lang == "mr"
    assert len(sent_sentences) == 2
    assert "shop number 4" in sent_sentences[0]
    assert "rupees 200" in sent_sentences[0]
    assert "3 kilometers" in sent_sentences[0]
    assert "pin code" in sent_sentences[1]
    assert res.customer_text.endswith("— Aarav")


def test_storage_failure_does_not_break_pipeline(
    detector: LanguageDetector,
) -> None:
    class FailingStorage:
        def save_inbound(self, conversation_id: str, output: PipelineOutput) -> int:
            raise sqlite3.OperationalError("simulated disk full")

        def save_outbound(
            self,
            conversation_id: str,
            result: SendResult,
            chosen_reply: str | None = None,
        ) -> bool:
            raise sqlite3.OperationalError("simulated read-only db")

    translator = FakeTranslator(fn=lambda text, src, tgt: text)
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        storage=FailingStorage(),
    )

    out = pipeline.analyze_message(
        message="Can we reschedule our call to Friday?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
        conversation_id="conv-fail-1",
    )
    assert out.intent == "meeting_request"

    send_res = pipeline.send_reply(
        reply_text="Sure, Friday works well. — Aarav",
        owner_language="en",
        customer_language="en",
        owner_name="Aarav",
        conversation_id="conv-fail-1",
        chosen_reply="Friendly",
    )
    assert "Friday works well" in send_res.customer_text


def test_pipeline_persists_round_trip_to_sqlite(
    detector: LanguageDetector,
    tmp_storage: ChatStorage,
) -> None:
    translator = FakeTranslator(
        fn=lambda text, src, tgt: "Will you come to the meeting tomorrow?" if tgt == "en" else text
    )
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        storage=tmp_storage,
    )

    pipeline.analyze_message(
        message="तुम्ही उद्या मीटिंगला येऊ शकाल का?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
        conversation_id="conv-db-1",
    )
    pipeline.send_reply(
        reply_text="I will check tomorrow's schedule and confirm. — Aarav",
        owner_language="en",
        customer_language="mr",
        owner_name="Aarav",
        conversation_id="conv-db-1",
        chosen_reply="Friendly",
    )

    recent = tmp_storage.get_recent_history(limit=10)
    assert len(recent) == 1
    assert recent[0]["conversation_id"] == "conv-db-1"
    assert recent[0]["is_sent"] == 1


def test_romanized_hallucinated_marathi_abstains_instead_of_inventing_meaning(
    detector: LanguageDetector,
) -> None:
    def hallucination_check_translator(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "en" and tgt == "mr" and "sun rises" in text.lower():
            return "दररोज सूर्य उगवतो."
        if src == "mr" and tgt == "en" and "उद्योग" in text:
            return "I want to buy a factory rug."
        return text

    translator = FakeTranslator(fn=hallucination_check_translator)
    llm = SpyLLMClient(
        translit_result=("मला उद्योग सुत्ती घ्यायची आहे", True),
        direct_en_result=("The sun rises every day.", True),
    )
    pipeline = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=llm,  # type: ignore[arg-type]
        romanized_route="direct_english",
    )

    out = pipeline.analyze_message(
        message="mala udya sutti ghyaychi aahe",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out.needs_clarification is True
    assert out.translation_confidence == "Low"
    assert "sun rises" not in out.english_text.lower()
    assert "sun rises" not in out.owner_text.lower()
    assert any("rephrase" in w.lower() or "uncertain" in w.lower() for w in out.warnings)
    assert len(llm.calls) == 0

    direct = pipeline.translate_text(
        text="mala udya sutti ghyaychi aahe",
        source_lang="auto",
        target_lang="en",
    )
    assert direct.needs_clarification is True
    assert direct.translation_confidence == "Low"
    assert "sun rises" not in direct.translated_text.lower()

    # Even if a single shared time word ('aaj'/'today') overlaps, low overlap + divergent NLLB abstains.
    def weather_hallucination_translator(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "en" and tgt == "mr" and "weather" in text.lower():
            return "आज हवामान कसे आहे?"
        if src == "mr" and tgt == "en" and "जेवणाला" in text:
            return "How is the food cooked today?"
        return text

    weather_pipe = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=weather_hallucination_translator),
        llm_client=SpyLLMClient(  # type: ignore[arg-type]
            translit_result=("जेवणाला काय बनवले आहे आज?", True),
            direct_en_result=("How is the weather today?", True),
        ),
        romanized_route="direct_english",
    )
    weather_out = weather_pipe.analyze_message(
        message="jevanala kay banavle aahe aaj?",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert weather_out.needs_clarification is True
    assert "weather" not in weather_out.owner_text.lower()


def test_acknowledgement_skips_low_chrf_noise_and_same_lang_owner_is_high(
    detector: LanguageDetector,
) -> None:
    def ack_translator(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "hi" and tgt == "en":
            return "Okay, thank you."
        if src == "en" and tgt == "hi":
            return "यह ठीक है, धन्यवाद।"
        if src == "mr" and tgt == "en":
            return "bad pivot"
        if src == "en" and tgt == "mr":
            return "अजिबात वेगळे"
        return text

    translator = FakeTranslator(fn=ack_translator)
    llm = SpyLLMClient()
    pipeline = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]

    ack = pipeline.analyze_message(
        message="haan, ok, thanks",
        owner_language="en",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert ack.translation_confidence == "Medium"
    assert ack.back_translation_chrf is None
    assert not any("round-trip chrF" in w for w in ack.warnings)

    # Same-language Devanagari Marathi owner view must report High regardless of unused pivot.
    same_owner = pipeline.analyze_message(
        message="तुम्ही उद्या मीटिंगला येऊ शकाल का?",
        owner_language="mr",
        owner_name="Aarav",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert same_owner.owner_language == "mr"
    assert same_owner.translation_confidence == "High"
    assert same_owner.back_translation_chrf is None

    # Switching from English back to Marathi restores High confidence cleanly.
    en_owner = pipeline.retranslate_for_owner_language(same_owner, "en")
    assert en_owner.translation_confidence == "Low"
    back_to_mr = pipeline.retranslate_for_owner_language(en_owner, "mr")
    assert back_to_mr.translation_confidence == "High"
    assert back_to_mr.back_translation_chrf is None


def test_check_romanized_content_preserved_flags_dropped_url_email_or_refid() -> None:
    ok_all, issues_none = check_romanized_content_preserved(
        "Order #ORD-4052 mail rohan@example.com or visit https://example.com @team",
        None,
        "Order #ORD-4052 email rohan@example.com or visit https://example.com @team",
    )
    assert ok_all is True and issues_none == []

    bad_ref, ref_issues = check_romanized_content_preserved(
        "Order #ORD-4052 status check at https://example.com",
        None,
        "Order status check today",
    )
    assert bad_ref is False
    assert any("missing entity/id" in issue.lower() for issue in ref_issues)


def test_multilingual_reply_regression_hindi_marathi_english_and_romanized_tones(
    detector: LanguageDetector,
) -> None:
    def multi_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "hi" and tgt == "en":
            return "Hello, is your office open today?"
        if src == "mr" and tgt == "en":
            if "वेक्स्मी" in text:
                return "Are you at Waxmy?"
            return "Can you come to the meeting tomorrow?"
        if tgt == "hi":
            if "verify those details" in text:
                return "पूछताछ के लिए धन्यवाद। मैं विवरणों की पुष्टि करके जल्द ही जवाब दूंगा।"
            if "wait a little while" in text:
                return "नमस्ते! पूछने के लिए धन्यवाद। मैं जांच कर आपको जल्द बताऊंगा।"
            if "check and reply soon" in text:
                return "कृपया प्रतीक्षा करें; मैं जांच कर जल्द जवाब दूंगा।"
            return f"HI: {text}"
        if tgt == "mr":
            if "arrested" in text.lower():
                return "तुम्हाला ऑफिसमध्ये अटक करण्यात आली आहे का?"
            if "could not understand" in text.lower():
                return "माफ करा, मला तुमचा संदेश नीट समजला नाही. कृपया मराठी, हिंदी किंवा इंग्रजीत लिहा."
            if "didn't quite" in text.lower() or "could not understand that" in text.lower():
                return "नमस्कार! मला ते नीट समजले नाही. कृपया मराठी, हिंदी किंवा सोप्या इंग्रजीत पुन्हा लिहा."
            if "rephrase clearly" in text.lower():
                return "कृपया मराठी, हिंदी किंवा इंग्रजीत स्पष्ट लिहा."
            return f"MR: {text}"
        return text

    translator = FakeTranslator(fn=multi_tr)
    # 1. Unknown business info in Hindi with real OllamaLLMClient validation catching ungrounded output -> safe Hindi tones.
    from core.llm import OllamaLLMClient

    real_validating_llm = OllamaLLMClient()
    bad_hi_json = (
        '{"intent":"general_inquiry","sentiment":"neutral","urgency":"low",'
        '"formal_reply":"No, our office is closed today.",'
        '"friendly_reply":"Sorry, the office is closed today.",'
        '"short_reply":"Closed today."}'
    )
    real_validating_llm._chat = lambda messages: bad_hi_json  # type: ignore[method-assign]
    pipe_hi = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=real_validating_llm,
    )
    out_hi = pipe_hi.analyze_message(
        message="नमस्ते, क्या आपका ऑफिस आज खुला है?",
        owner_language="hi",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_hi.detection.language == "hi"
    assert out_hi.intent == "general_inquiry"
    assert out_hi.used_llm_fallback is True
    assert all("closed" not in s.english_text.lower() for s in out_hi.suggestions)
    assert len({s.owner_text for s in out_hi.suggestions}) == 3
    assert [s.tone for s in out_hi.suggestions] == ["Formal", "Friendly", "Short"]

    # 2. Hindi grammar post-edit fixes singular subject + plural verb & awkward literal phrasing.
    assert (
        BhashaSetuPipeline._post_process_output(
            "मैं आपकी सहायता कर सकते हैं। मैं मदद के लिए खुश हो जाएगा।",
            "hi",
        )
        == "मैं आपकी सहायता कर सकता हूँ। मुझे मदद के लिए खुशी होगी।"
    )

    # 3. Marathi meetup + English booking/fee + Romanized Marathi abstention all produce 3 distinct tones.
    spy_llm = SpyLLMClient()
    pipe_spy = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=spy_llm,  # type: ignore[arg-type]
    )
    out_mr = pipe_spy.analyze_message(
        message="तुम्ही उद्या मीटिंगला येऊ शकाल का?",
        owner_language="mr",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert len({s.owner_text for s in out_mr.suggestions}) == 3

    out_en = pipe_spy.analyze_message(
        message="Hi, can I book an appointment tomorrow at 4 PM and what is the fee?",
        owner_language="en",
        owner_name="",
        preferred_tone="Formal",
        faq_text="",
    )
    assert out_en.owner_language == "en"
    assert len({s.owner_text for s in out_en.suggestions}) == 3

    out_roman_mr = BhashaSetuPipeline(
        detector=detector,
        translator=translator,
        llm_client=SpyLLMClient(
            direct_en_result=("Have you been arrested at the office?", True),
            translit_result=("तुम्ही उद्या वेक्स्मी अहत का?", True),
        ),  # type: ignore[arg-type]
    ).analyze_message(
        message="tumhi udya office madhe aahat ka?",
        owner_language="mr",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_roman_mr.needs_clarification is True
    assert len({s.owner_text for s in out_roman_mr.suggestions}) == 3
    assert len({s.english_text for s in out_roman_mr.suggestions}) == 3


def test_hindi_3rd_person_singular_agreement_and_romanized_temporal_abstention(
    detector: LanguageDetector,
) -> None:
    # 1. General Hindi 1st-person agreement fixes 3rd-person singular slips without altering 3rd-person subjects.
    assert (
        BhashaSetuPipeline._post_process_output(
            "मैं परीक्षण की लागत की जाँच करेगा और जल्द बताऊंगा।",
            "hi",
        )
        == "मैं परीक्षण की लागत की जाँच करूंगा और जल्द बताऊंगा।"
    )
    assert BhashaSetuPipeline._post_process_output("वह इसकी जाँच करेगा।", "hi") == "वह इसकी जाँच करेगा।"

    # 2. Romanized Marathi hallucination dropping temporal 'udya' abstains instead of serving wrong meaning.
    def mr_mismatch_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "en" and tgt == "mr":
            return "शुल्क किती आहे आणि देय केव्हा आहे?"
        if src == "mr" and tgt == "en":
            return "How much is the fee and when do you visit the industry?"
        return text

    pipe_temporal = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=mr_mismatch_tr),
        llm_client=SpyLLMClient(
            direct_en_result=("How much are the fees and when is the payment due?", True),
            translit_result=("फीस किती आहे आणि उद्योग भेट येल क?", True),
        ),  # type: ignore[arg-type]
    )
    out_temporal = pipe_temporal.analyze_message(
        message="fees kiti aahe ani udya bheta yeil ka?",
        owner_language="mr",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_temporal.needs_clarification is True
    assert "payment due" not in out_temporal.english_text.lower()

    # 3. Untranslated Indic token leakage in direct_en ('dukan') also triggers abstention cleanly.
    pipe_leak = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=mr_mismatch_tr),
        llm_client=SpyLLMClient(
            direct_en_result=("Namaste, is dukan maajel hoyos tod?", True),
            translit_result=("नमसकर , आज दुकन चलू आहे क?", True),
        ),  # type: ignore[arg-type]
    )
    out_leak = pipe_leak.analyze_message(
        message="namaskar, aaj dukan chalu aahe ka?",
        owner_language="mr",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    assert out_leak.needs_clarification is True


def test_phonetic_hybrid_romanized_marathi_translation_and_safe_abstention(
    detector: LanguageDetector,
) -> None:
    from core.romanized import (
        convert_romanized_to_devanagari,
        is_plausible_indic_token,
        repair_devanagari_from_romanized,
    )

    conv1 = convert_romanized_to_devanagari("Mala udya sakali 10 vajta bhetayla jamel ka?", "mr")
    assert conv1.devanagari_text == "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"
    assert conv1.recognized_ratio == 1.0
    assert conv1.has_suspicious_oov is False

    conv_disambig = convert_romanized_to_devanagari("aaj office band aahe ka chalu aahe?", "mr")
    assert "आहे की चालू" in conv_disambig.devanagari_text

    assert is_plausible_indic_token("bhetayla") is True
    assert is_plausible_indic_token("xyzzy") is False
    assert (
        repair_devanagari_from_romanized(
            "Mala udya sakali 10 vajta bhetayla jamel ka?",
            "मला उद्या सकले 10 वज्ता भेटायला जमेल क?",
            "mr",
        )
        == "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"
    )

    def mr_phonetic_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en":
            if "भेटायला जमेल" in text:
                return "Can you meet me at 10 a.m. tomorrow morning?"
            if "पुण्याला" in text or "Pune" in text:
                return "Are you coming to Pune on 15/12/2026?"
            if "office" in text and "meeting" in text:
                return "There is a meeting in the office today, please check."
        if src == "en" and tgt == "mr":
            if "10 a.m." in text:
                return "तुम्ही मला उद्या सकाळी १० वाजता भेटू शकता का?"
            if "15/12/2026" in text:
                return "तुम्ही 15/12/2026 रोजी पुण्याला येणार आहात का?"
            if "meeting in the office" in text:
                return "आज कार्यालयात बैठक आहे, कृपया तपासा."
        return text

    llm = SpyLLMClient()
    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=mr_phonetic_tr),
        llm_client=llm,  # type: ignore[arg-type]
    )

    # Clear Romanized Marathi translates via NLLB with proper speaker perspective (no Ollama calls).
    res = pipe.translate_text(
        "Mala udya sakali 10 vajta bhetayla jamel ka?",
        source_lang="auto",
        target_lang="en",
    )
    assert res.needs_clarification is False
    assert res.translated_text == "Would I be able to meet you at 10 a.m. tomorrow morning?"
    assert res.translation_confidence in ("Medium", "Low")
    assert len(llm.direct_en_calls) == 0
    assert len(llm.translit_calls) == 0

    # Sentence-initial capitalized Indic words ('Tumhi') must not trigger false missing-name failures.
    res_date = pipe.translate_text(
        "Tumhi 15/12/2026 la Pune madhe yenar aahat ka?",
        source_lang="auto",
        target_lang="en",
    )
    assert res_date.needs_clarification is False
    assert "15/12/2026" in res_date.translated_text
    assert "Pune" in res_date.translated_text

    # Code-mixed Romanized Marathi + English loanwords succeeds even when back-translation uses Devanagari nouns.
    res_mixed = pipe.translate_text(
        "Aaj office madhe meeting aahe, please check kara.",
        source_lang="auto",
        target_lang="en",
    )
    assert res_mixed.needs_clarification is False
    assert "meeting in the office today" in res_mixed.translated_text.lower()

    # Genuine gibberish / OOV tokens safely abstain without fabrication.
    gibberish = pipe.translate_text("tumhi xyzzy blarg karal ka?", source_lang="auto", target_lang="en")
    assert gibberish.needs_clarification is True
    assert gibberish.translation_confidence == "Low"


def test_marathi_natural_grammar_agreement_and_dotted_decimal_time() -> None:
    assert (
        BhashaSetuPipeline._post_process_output(
            "आमची दुकान रविवारी बंद आहे आणि सकाळी ९.३० ते संध्याकाळी ६.३०पर्यंत खुली आहे.",
            "mr",
        )
        == "आमचे दुकान रविवारी बंद आहे आणि सकाळी ९.३० ते संध्याकाळी ६.३०पर्यंत खुले आहे."
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "मी आज कार्यालय खुले आहे की नाही हे तपासू आणि लवकरच तुम्हाला कळवीन.",
            "mr",
        )
        == "मी आज कार्यालय खुले आहे की नाही हे तपासीन आणि लवकरच तुम्हाला कळवीन."
    )
    # Must preserve genuine feminine nouns and plural/question forms untouched.
    assert BhashaSetuPipeline._post_process_output("ही खिडकी खुली आहे.", "mr") == "ही खिडकी खुली आहे."
    assert BhashaSetuPipeline._post_process_output("आम्ही लवकरच तपासू.", "mr") == "आम्ही लवकरच तपासू."
    assert BhashaSetuPipeline._post_process_output("मी तपासू का?", "mr") == "मी तपासू का?"


def test_explicit_source_romanized_and_direct_indic_no_double_pivot(
    detector: LanguageDetector,
) -> None:
    def direct_indic_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "mr" and tgt == "en" and "भेटायला जमेल" in text:
            return "Can you meet me at 10 a.m. tomorrow morning?"
        if src == "en" and tgt == "mr" and "10 a.m." in text:
            return "तुम्ही मला उद्या सकाळी १० वाजता भेटू शकता का?"
        if src == "mr" and tgt == "hi" and "भेटायला जमेल" in text:
            return "क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"
        if src == "hi" and tgt == "mr" and "कल सुबह 10 बजे" in text:
            return "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"
        if src == "en" and tgt == "hi":
            if "meet me" in text.lower():
                raise AssertionError("Should translate converted Devanagari mr->hi directly, not pivot through English")
            return f"HI({text})"
        return text

    llm = SpyLLMClient()
    tr = FakeTranslator(fn=direct_indic_tr)
    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=tr,
        llm_client=llm,  # type: ignore[arg-type]
    )

    # Explicit Source: Marathi + Target: Hindi converts Romanized first and translates mr->hi directly.
    res_hi = pipe.translate_text(
        "Mala udya sakali 10 vajta bhetayla jamel ka?",
        source_lang="mr",
        target_lang="hi",
    )
    assert res_hi.needs_clarification is False
    assert res_hi.is_romanized is True
    assert res_hi.converted_text == "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"
    assert res_hi.translated_text == "क्या मैं आपसे कल सुबह 10 बजे मिल सकता हूँ?"
    assert res_hi.translation_confidence == "Medium"
    assert any(c[1] == "mr" and c[2] == "hi" for c in tr.single_calls)
    assert not any(c[1] == "en" and c[2] == "hi" for c in tr.single_calls)

    # Romanized Marathi -> Marathi uses direct Devanagari conversion (not skipped raw Latin, not en->mr).
    res_mr = pipe.translate_text(
        "Mala udya sakali 10 vajta bhetayla jamel ka?",
        source_lang="mr",
        target_lang="mr",
    )
    assert res_mr.skipped is False
    assert res_mr.is_romanized is True
    assert res_mr.translated_text == "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"
    assert res_mr.translation_confidence == "Medium"

    # Switching live owner language clears stale chrF warnings and translates mr->hi directly.
    out_en = pipe.analyze_message(
        message="Mala udya sakali 10 vajta bhetayla jamel ka?",
        owner_language="en",
        owner_name="",
        preferred_tone="Friendly",
        faq_text="",
    )
    out_with_stale = out_en.model_copy(
        update={
            "warnings": [
                *out_en.warnings,
                "Low translation confidence (round-trip chrF 12.0); please verify.",
            ]
        }
    )
    switched_hi = pipe.retranslate_for_owner_language(out_with_stale, new_owner_language="hi")
    assert switched_hi.owner_text == "क्या मैं आपसे कल सुबह 10 बजे मिल सकता हूँ?"
    assert not any("chrF 12.0" in w for w in switched_hi.warnings)
    switched_mr = pipe.retranslate_for_owner_language(switched_hi, new_owner_language="mr")
    assert switched_mr.owner_text == "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"


def test_unchanged_and_wrong_script_outputs_never_get_high_confidence(
    detector: LanguageDetector,
) -> None:
    def broken_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if "partially" in text.lower() and tgt == "mr":
            return "जसे की Qwert zxcvbn."
        if "partially" in text.lower() and tgt == "en":
            return text
        return text

    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=broken_tr),
        llm_client=SpyLLMClient(),  # type: ignore[arg-type]
    )

    echoed = pipe.translate_text("Asdfgh qwert zxcvbn.", source_lang="mr", target_lang="hi")
    assert echoed.translation_confidence == "Low"
    assert echoed.back_translation_chrf is None
    assert any("unchanged" in w.lower() or "verify" in w.lower() for w in echoed.warnings)

    partial = pipe.translate_text("partially Qwert zxcvbn.", source_lang="en", target_lang="mr")
    assert partial.translation_confidence == "Low"
    assert partial.back_translation_chrf is None
    assert any("could not be translated" in w.lower() for w in partial.warnings)


def test_inline_devanagari_in_english_sentence_is_normalized(
    detector: LanguageDetector,
) -> None:
    def inline_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if text.strip() == "पुणे" and tgt == "en":
            return "Pune"
        return text

    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=inline_tr),
        llm_client=SpyLLMClient(),  # type: ignore[arg-type]
    )
    res = pipe.translate_text("I am going to पुणे tomorrow at 5 PM.", source_lang="auto", target_lang="en")
    assert res.translated_text == "I am going to Pune tomorrow at 5 PM."
    assert res.skipped is False
    assert res.translation_confidence == "Medium"


def test_marathi_perspective_preservation_and_swap_repair(
    detector: LanguageDetector,
) -> None:
    from core.pipeline import _disambiguate_marathi_perspective, _repair_perspective_swap

    # Interpersonal dative 1st-person modal clarifies implicit 'तुम्हाला' without hardcoding a single sentence.
    assert (
        _disambiguate_marathi_perspective("मला उद्या सकाळी 10 वाजता भेटायला जमेल का?")
        == "मला उद्या सकाळी 10 वाजता तुम्हाला भेटायला जमेल का?"
    )
    assert (
        _disambiguate_marathi_perspective("आम्हाला उद्या सकाळी 10 वाजता भेटायला जमेल का?")
        == "आम्हाला उद्या सकाळी 10 वाजता तुम्हाला भेटायला जमेल का?"
    )
    # 2nd-person source sentences must stay untouched.
    unchanged_2p = "तुम्ही मला या उत्पादनाची किंमत सांगू शकता का?"
    assert _disambiguate_marathi_perspective(unchanged_2p) == unchanged_2p
    assert (
        _repair_perspective_swap(unchanged_2p, "Can you tell me the price?", "mr", "en")
        == "Can you tell me the price?"
    )
    # Perspective guard flips accidental 'you -> me' outputs back to 'I/we -> you'.
    assert (
        _repair_perspective_swap(
            "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?",
            "Can you meet me at 10 a.m. tomorrow morning?",
            "mr",
            "en",
        )
        == "Would I be able to meet you at 10 a.m. tomorrow morning?"
    )
    assert (
        _repair_perspective_swap(
            "मला उद्या सकाळी 10 वाजता भेटायला जमेल का?",
            "क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?",
            "mr",
            "hi",
        )
        == "क्या मैं आपसे कल सुबह 10 बजे मिल सकता हूँ?"
    )


def test_marathi_and_hindi_naturalness_reply_agreement() -> None:
    assert (
        BhashaSetuPipeline._post_process_output(
            "नमस्कार! मी उद्या सकाळी १० वाजता चेक करेन.",
            "mr",
        )
        == "नमस्कार! मी उद्या सकाळी १० वाजता तपासीन."
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "मी उद्या सकाळी १० वाजता उपलब्धता तपासेल आणि लवकरच तुम्हाला कळवा.",
            "mr",
        )
        == "मी उद्या सकाळी १० वाजता उपलब्धता तपासीन आणि लवकरच तुम्हाला कळवीन."
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "धन्यवाद. मी उद्या सकाळी १० वाजता तपासा आणि तुम्हाला लवकरच कळवीन.",
            "mr",
        )
        == "धन्यवाद. मी उद्या सकाळी १० वाजता तपासीन आणि तुम्हाला लवकरच कळवीन."
    )
    # Multi-sentence input with 'आम्ही' in another sentence must still fix 'मी ... तपासेल' + 'माझा वेळापत्रक'.
    assert (
        BhashaSetuPipeline._post_process_output(
            "नमस्कार! मी उद्या सकाळी १० वाजता माझा वेळापत्रक तपासेल. आणि लवकरच आम्ही ठरवू.",
            "mr",
        )
        == "नमस्कार! मी उद्या सकाळी १० वाजता माझे वेळापत्रक तपासीन. आणि लवकरच आम्ही ठरवू."
    )
    assert (
        BhashaSetuPipeline._post_process_output(
            "कृपया प्रतीक्षा करा; मी उद्या सकाळी १० वाजता माझी उपलब्धता तपासेल.",
            "mr",
        )
        == "कृपया प्रतीक्षा करा; मी उद्या सकाळी १० वाजता माझी उपलब्धता तपासीन."
    )
    # Preserve valid 2nd-person, 1st-plural, and question sentences intact.
    assert BhashaSetuPipeline._post_process_output("तुम्ही तपासा आणि कळवा.", "mr") == "तुम्ही तपासा आणि कळवा."
    assert BhashaSetuPipeline._post_process_output("मी तपासू का?", "mr") == "मी तपासू का?"

    norm = BhashaSetuPipeline._normalize_for_translation(
        "I will check whether 10 AM tomorrow works and get back to you soon."
    )
    assert "is available" in norm
    assert "reply to you" in norm


def test_romanized_product_loanwords_and_hindi_direct_nllb(
    detector: LanguageDetector,
) -> None:
    from core.romanized import convert_romanized_to_devanagari

    conv_prod = convert_romanized_to_devanagari("Tumhi mala product chi price sangu shakta ka?", "mr")
    assert conv_prod.devanagari_text == "तुम्ही मला product ची price सांगू शकता का?"
    assert conv_prod.recognized_ratio == 1.0
    assert conv_prod.unknown_tokens == []

    conv_late = convert_romanized_to_devanagari("Mi aaj thoda ushira yenar aahe.", "mr")
    assert conv_late.devanagari_text == "मी आज थोडा उशिरा येणार आहे."
    assert conv_late.recognized_ratio == 1.0

    conv_hi = convert_romanized_to_devanagari("Mujhe aapse kuch zaroori baat karni hai.", "hi")
    assert conv_hi.devanagari_text == "मुझे आपसे कुछ ज़रूरी बात करनी है."
    assert conv_hi.recognized_ratio == 1.0

    def hi_tr(text: str, src: LanguageCode, tgt: LanguageCode) -> str:
        if src == "hi" and tgt == "en":
            return "When can you come tomorrow?"
        if src == "en" and tgt == "hi":
            return "आप कल कब आ सकते हो?"
        return text

    llm = SpyLLMClient()
    pipe = BhashaSetuPipeline(
        detector=detector,
        translator=FakeTranslator(fn=hi_tr),
        llm_client=llm,  # type: ignore[arg-type]
    )
    res_hi = pipe.translate_text("Aap kal kab aa sakte ho?", source_lang="auto", target_lang="en")
    assert res_hi.needs_clarification is False
    assert res_hi.translated_text == "When can you come tomorrow?"
    assert len(llm.direct_en_calls) == 0
