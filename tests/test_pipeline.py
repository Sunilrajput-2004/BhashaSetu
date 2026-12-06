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

    # 1. Default route (direct_english): skips Devanagari conversion, caps confidence at Medium.
    pipe_direct = BhashaSetuPipeline(detector=detector, translator=translator, llm_client=llm)  # type: ignore[arg-type]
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
