"""Central configuration constants and language mappings for BhashaSetu."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

LanguageCode = Literal["mr", "hi", "en"]
ToneLabel = Literal["Formal", "Friendly", "Short"]
RomanizedRouteType = Literal["phonetic_hybrid", "devanagari_nllb", "direct_english", "hybrid"]

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
FAQ_PATH: Final[Path] = DATA_DIR / "faq.txt"
TEST_SET_PATH: Final[Path] = DATA_DIR / "test_set.csv"
ROMANIZED_EVAL_PATH: Final[Path] = DATA_DIR / "romanized_eval.csv"
DB_PATH: Final[Path] = DATA_DIR / "chat.db"
RESULTS_DIR: Final[Path] = PROJECT_ROOT / "results"


@dataclass(frozen=True, slots=True)
class LanguageConfig:
    """Metadata and translator codes for a supported language."""

    code: LanguageCode
    name: str
    native_name: str
    nllb_code: str


SUPPORTED_LANGUAGES: Final[dict[LanguageCode, LanguageConfig]] = {
    "en": LanguageConfig(
        code="en",
        name="English",
        native_name="English",
        nllb_code="eng_Latn",
    ),
    "hi": LanguageConfig(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        nllb_code="hin_Deva",
    ),
    "mr": LanguageConfig(
        code="mr",
        name="Marathi",
        native_name="मराठी",
        nllb_code="mar_Deva",
    ),
}

LANGUAGE_CODES: Final[tuple[LanguageCode, ...]] = ("en", "hi", "mr")
LANG_CODE_TO_NLLB: Final[dict[LanguageCode, str]] = {
    code: cfg.nllb_code for code, cfg in SUPPORTED_LANGUAGES.items()
}
LANG_CODE_TO_NAME: Final[dict[LanguageCode, str]] = {
    code: cfg.name for code, cfg in SUPPORTED_LANGUAGES.items()
}

# Model configuration (overridable via environment variables for testing/tuning)
NLLB_MODEL_NAME: Final[str] = os.getenv(
    "BHASHASETU_NLLB_MODEL",
    "facebook/nllb-200-distilled-600M",
)
OLLAMA_BASE_URL: Final[str] = os.getenv(
    "BHASHASETU_OLLAMA_URL",
    "http://localhost:11434",
)
OLLAMA_MODEL_NAME: Final[str] = os.getenv(
    "BHASHASETU_OLLAMA_MODEL",
    "qwen2.5:3b",
)
OLLAMA_TIMEOUT_SECONDS: Final[float] = float(
    os.getenv("BHASHASETU_OLLAMA_TIMEOUT", "120.0")
)
OLLAMA_KEEP_ALIVE: Final[str] = os.getenv("BHASHASETU_OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_NUM_CTX: Final[int] = int(os.getenv("BHASHASETU_OLLAMA_NUM_CTX", "1536"))
OLLAMA_NUM_PREDICT: Final[int] = int(os.getenv("BHASHASETU_OLLAMA_NUM_PREDICT", "220"))
OLLAMA_TEMPERATURE: Final[float] = float(
    os.getenv("BHASHASETU_OLLAMA_TEMPERATURE", "0.0")
)
FAQ_RETRIEVAL_TOP_K: Final[int] = 2

# Pipeline thresholds and performance controls
DETECTION_CONFIDENCE_THRESHOLD: Final[float] = 0.60
SHORT_MESSAGE_CHAR_LIMIT: Final[int] = 8
SHORT_MESSAGE_WORD_LIMIT: Final[int] = 2
DEFAULT_FALLBACK_LANGUAGE: Final[LanguageCode] = "en"
CONVERSATION_MEMORY_LIMIT: Final[int] = 6

MAX_TRANSLATION_INPUT_LENGTH: Final[int] = 512
MAX_TRANSLATION_NEW_TOKENS: Final[int] = 512
TRANSLATION_CHUNK_MAX_TOKENS: Final[int] = 120
TRANSLATION_RETRY_CHUNK_TOKENS: Final[int] = 60
TRANSLATION_RETRY_BEAMS: Final[int] = 5
TRANSLATION_NUM_BEAMS: Final[int] = int(os.getenv("BHASHASETU_NLLB_BEAMS", "2"))
TRANSLATION_CACHE_SIZE: Final[int] = 512
TRANSLATION_CONFIDENCE_HIGH_CHRF: Final[float] = 55.0
TRANSLATION_CONFIDENCE_MEDIUM_CHRF: Final[float] = 30.0
ROMANIZED_CONVERTED_NOTE: Final[str] = "Romanized, converted automatically"
ROMANIZED_ROUTE: Final[RomanizedRouteType] = os.getenv(  # type: ignore[assignment]
    "BHASHASETU_ROMANIZED_ROUTE",
    "phonetic_hybrid",
)
ROMANIZED_APPROXIMATE_WARNING: Final[str] = "Romanized text, meaning may be approximate."

# Post-processing replacements applied after inbound NLLB -> English translation
DOMAIN_GLOSSARY: Final[dict[str, str]] = {
    "wings": "fan",
    "wing": "fan",
    "ceiling wings": "ceiling fan",
}

# Post-processing replacements applied only when target language is Marathi ("mr")
MARATHI_POST_EDIT_MAP: Final[dict[str, str]] = {
    "आमची दुकान": "आमचे दुकान",
    "तुमची दुकान": "तुमचे दुकान",
    "माझी दुकान": "माझे दुकान",
    "ही दुकान": "हे दुकान",
    "ती दुकान": "ते दुकान",
    "उघडली जाते": "उघडते",
    "पहा आमचे तास:": "आमच्या दुकानाची वेळ:",
    "पहा आमचे तास": "आमच्या दुकानाची वेळ",
    "आमचे तास": "आमची वेळ",
    "माझा वेळापत्रक": "माझे वेळापत्रक",
    "तुमचा वेळापत्रक": "तुमचे वेळापत्रक",
    "चेक करेन": "तपासीन",
    "चेक करीन": "तपासीन",
    "अपडेट करेन": "माहिती देईन",
    "अपडेट करीन": "माहिती देईन",
}

# Post-processing replacements applied only when target language is Hindi ("hi")
HINDI_POST_EDIT_MAP: Final[dict[str, str]] = {
    "साझा करेंगे": "साझा करूंगा",
    "मदद करेंगे": "मदद करूंगा",
    "जांच करेंगे": "जांच करूंगा",
    "जाँच करेंगे": "जाँच करूंगा",
    "पुष्टि करेंगे": "पुष्टि करूंगा",
    "चेक करेंगे": "चेक करूंगा",
    "ध्यान दिया": "ठीक है",
    "खुश.": "खुशी होगी.",
    "खुश।": "खुशी होगी।",
    "खुश!": "खुशी होगी!",
    "खुश?": "खुशी होगी?",
}

# UI defaults
DEFAULT_OWNER_LANGUAGE: Final[LanguageCode] = "en"
DEFAULT_REPLY_TONE: Final[ToneLabel] = "Friendly"
DEFAULT_OWNER_NAME: Final[str] = ""
OWNER_NOTES_PLACEHOLDER: Final[str] = (
    "Add optional facts AI may reference (class timings, travel plans, schedule, fees, address...). Leave empty for everyday chats."
)
REPLY_TONE_OPTIONS: Final[tuple[ToneLabel, ...]] = ("Formal", "Friendly", "Short")


def format_language_label(code: LanguageCode) -> str:
    """Return a readable display label such as 'Marathi (मराठी)'."""
    cfg = SUPPORTED_LANGUAGES[code]
    if cfg.name == cfg.native_name:
        return cfg.name
    return f"{cfg.name} ({cfg.native_name})"
