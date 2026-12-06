"""Unit tests for hybrid Devanagari + Romanized language detection."""

from __future__ import annotations

from core.detect import LanguageDetector


def test_detect_marathi_devanagari(detector: LanguageDetector) -> None:
    res = detector.detect("तुम्ही उद्या मीटिंगला येऊ शकाल का?")
    assert res.language == "mr"
    assert res.is_romanized is False
    assert res.confidence >= 0.6


def test_detect_marathi_thanks(detector: LanguageDetector) -> None:
    res = detector.detect("तुमचं काम खूप छान झालं, धन्यवाद!")
    assert res.language == "mr"
    assert res.is_romanized is False


def test_detect_hindi_devanagari(detector: LanguageDetector) -> None:
    res = detector.detect("मुझे आपकी मदद चाहिए, मेरा लैपटॉप चालू नहीं हो रहा।")
    assert res.language == "hi"
    assert res.is_romanized is False
    assert res.confidence >= 0.6


def test_detect_english(detector: LanguageDetector) -> None:
    res = detector.detect("Can we reschedule our call to Friday?")
    assert res.language == "en"
    assert res.is_romanized is False
    assert res.confidence >= 0.6


def test_detect_romanized_marathi(detector: LanguageDetector) -> None:
    res = detector.detect("tumhi kasa aahat")
    assert res.language == "mr"
    assert res.is_romanized is True
    assert any("Romanized" in w for w in res.warnings)


def test_detect_romanized_hindi(detector: LanguageDetector) -> None:
    res = detector.detect("namaste, kaise hain aap?")
    assert res.language == "hi"
    assert res.is_romanized is True
    assert any("Romanized" in w for w in res.warnings)


def test_detect_very_short_romanized_hindi(detector: LanguageDetector) -> None:
    res = detector.detect("haan")
    assert res.language == "hi"
    assert res.is_short_message is True
    assert any("short" in w.lower() for w in res.warnings)


def test_detect_short_english_ok(detector: LanguageDetector) -> None:
    res = detector.detect("ok")
    assert res.language == "en"
    assert res.is_short_message is True


def test_detect_empty_defaults_to_english_with_warning(detector: LanguageDetector) -> None:
    res = detector.detect("   ")
    assert res.language == "en"
    assert res.confidence == 0.3
    assert res.is_low_confidence is True
    assert res.method == "fallback"
    assert res.is_short_message is True
    assert res.warnings


def test_detect_romanized_everyday_hindi_and_marathi_expressions(
    detector: LanguageDetector,
) -> None:
    mr_rain = detector.detect("bhava, chhatri ghe, paus padtoy")
    assert mr_rain.language == "mr"
    assert mr_rain.is_romanized is True

    mr_home = detector.detect("ratri 9 nantar ghari yeto")
    assert mr_home.language == "mr"
    assert mr_home.is_romanized is True

    hi_leave = detector.detect("kal ek din ki chhutti le sakte hain kya?")
    assert hi_leave.language == "hi"
    assert hi_leave.is_romanized is True

    hi_water = detector.detect("peene ka paani zaroori hai, bilkul laana")
    assert hi_water.language == "hi"
    assert hi_water.is_romanized is True

    en_clean = detector.detect("Please share the invoice #ORD-4052 by tomorrow evening.")
    assert en_clean.language == "en"
    assert en_clean.is_romanized is False

    mr_parcel = detector.detect("माझे पार्सल अद्याप पोहोचले नाही, कृपया तपासा.")
    assert mr_parcel.language == "mr"
    assert mr_parcel.is_romanized is False
