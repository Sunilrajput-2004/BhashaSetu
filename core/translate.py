"""Translation interface and NLLB-200 CPU implementation for BhashaSetu."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from threading import Lock
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import (
    LANG_CODE_TO_NLLB,
    MAX_TRANSLATION_INPUT_LENGTH,
    MAX_TRANSLATION_NEW_TOKENS,
    NLLB_MODEL_NAME,
    TRANSLATION_CACHE_SIZE,
    TRANSLATION_CHUNK_MAX_TOKENS,
    TRANSLATION_NUM_BEAMS,
    TRANSLATION_RETRY_BEAMS,
    LanguageCode,
)
from core.text_prep import (
    LinePlan,
    PreparedTranslationInput,
    estimate_token_count,
    find_missing_token_ids,
    looks_truncated,
    mask_and_normalize,
    recover_missing_tokens,
    rejoin_translated_lines,
    restore_tokens,
    split_chunk_smaller,
    split_into_chunks,
)

logger = logging.getLogger(__name__)

_NLLB_SUB_BATCH_SIZE = 6
_MAX_TRUNCATION_RETRY_DEPTH = 2
_INDIC_CLOCK_PLACEHOLDER_RE = re.compile(
    r"\bXZ(\d+)Q(?=\s+(?:बजे|वाजता)(?=$|\s|[.,!?;:\u0964]))",
    re.IGNORECASE,
)
_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# Technical/opaque spans stay masked as XZ<n>Q; human-readable names, dates, times,
# currencies, and ordinary numbers stay visible to NLLB so grammar/postpositions agree naturally.
_KEEP_MASKED_ENTITY_RE = re.compile(
    r"^(?:"
    r"(?:https?://|www\.)\S+"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|@[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*"
    r"|#[A-Z0-9]{2,10}(?:-[A-Z0-9]+)*|[A-Z]{2,10}-\d+(?:-[A-Z0-9]+)*|[A-Z]{2,6}\d{4,12}|#\d{3,10}"
    r"|[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF\U0001F1E6-\U0001F1FF]"
    r"(?:[\uFE0F\U0001F3FB-\U0001F3FF]|\u200D[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF])*"
    r"|(?:\+\d{1,3}[\s.-]?)(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}(?:[\s.-]?\d{3,6})+|\d{2,5}-\d{3,8}(?:-\d{2,5})?|\d{10,13}"
    r"|(?:₹|\$|€|£)\s*\d+(?:,\d+)*(?:\.\d+)?|\b(?:Rs\.?|INR|USD|EUR)\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:₹|Rs\.?|(?:INR|USD|EUR)\b)"
    r")$",
    re.UNICODE | re.IGNORECASE,
)
_NUMBER_WORD_EQUIV: dict[str, tuple[str, ...]] = {
    "1": ("one", "एक"),
    "2": ("two", "दोन", "दो"),
    "3": ("three", "तीन"),
    "4": ("four", "चार"),
    "5": ("five", "पाच", "पाँच", "पांच"),
    "6": ("six", "सहा", "छह"),
    "7": ("seven", "सात"),
    "8": ("eight", "आठ"),
    "9": ("nine", "नऊ", "नौ"),
    "10": ("ten", "दहा", "दस"),
    "11": ("eleven", "अकरा", "ग्यारह"),
    "12": ("twelve", "बारा", "बारह"),
}
_HALF_PAST_MR_EQUIV: dict[str, str] = {
    "1:30": "दीड", "2:30": "अडीच", "3:30": "साडेतीन", "4:30": "साडेचार",
    "5:30": "साडेपाच", "6:30": "साडेसहा", "7:30": "साडेसात", "8:30": "साडेआठ",
    "9:30": "साडेनऊ", "10:30": "साडेदहा", "11:30": "साडेअकरा", "12:30": "साडेबारा",
}


def _release_contextual_entities(
    prepared: PreparedTranslationInput,
    source_lang: LanguageCode,
    target_lang: LanguageCode,
) -> tuple[PreparedTranslationInput, list[tuple[str, str]], list[str]]:
    """Keep technical IDs/URLs masked while exposing names, dates, times, and numbers to NLLB."""
    if not prepared.tokens:
        return prepared, [], []

    tokens = dict(prepared.tokens)
    released_indic_hours: list[tuple[str, str]] = []
    released_numeric_values: list[str] = []
    updated_text = prepared.text

    # First track bare Indic clock hours before 'बजे'/'वाजता' for strict dropped-digit recovery.
    if source_lang in ("hi", "mr"):
        def clock_repl(match: re.Match[str]) -> str:
            tid = int(match.group(1))
            raw_val = tokens.get(tid)
            if raw_val is None:
                return match.group(0)
            ascii_val = raw_val.strip().translate(_DEVANAGARI_TO_ASCII_DIGITS)
            if ascii_val.isdigit() and 1 <= int(ascii_val) <= 24:
                tokens.pop(tid, None)
                display_val = str(int(ascii_val)) if target_lang == "en" else raw_val.strip()
                released_indic_hours.append((raw_val.strip(), str(int(ascii_val))))
                return display_val
            return match.group(0)

        updated_text = _INDIC_CLOCK_PLACEHOLDER_RE.sub(clock_repl, updated_text)

    # Release non-technical human entities (names, dates, times, currencies, standalone numbers)
    # so NLLB inflects Marathi/Hindi postpositions and grammar naturally.
    for tid in list(tokens.keys()):
        raw_val = tokens[tid]
        val = raw_val.strip()
        if _KEEP_MASKED_ENTITY_RE.fullmatch(val):
            continue
        tokens.pop(tid, None)
        display_val = (
            val.translate(_DEVANAGARI_TO_ASCII_DIGITS)
            if (target_lang == "en" and any("\u0966" <= ch <= "\u096f" for ch in val))
            else val
        )
        updated_text = re.sub(
            rf"\bXZ{tid}Q\b",
            lambda _m, dv=display_val: dv,
            updated_text,
            flags=re.IGNORECASE,
        )
        if re.search(r"\d|[\u0966-\u096f]", val):
            released_numeric_values.append(display_val)

    return (
        PreparedTranslationInput(text=updated_text, tokens=tokens),
        released_indic_hours,
        released_numeric_values,
    )


def _numeric_entity_survived(entity: str, restored_text: str) -> bool:
    """Return True if a released numeric/date/time/currency entity is reasonably preserved."""
    restored_ascii = restored_text.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    entity_ascii = entity.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    compact_restored = restored_ascii.replace(",", "").lower()
    compact_entity = entity_ascii.replace(",", "").lower()

    # Handle exact numeric substrings (including 5:30 <-> 5.30 in Marathi/Hindi clocks).
    digit_groups = re.findall(r"\d+(?:[:.]\d+)?", compact_entity)
    if not digit_groups:
        return True
    if all(
        (grp in compact_restored or grp.replace(":", ".") in compact_restored)
        for grp in digit_groups
    ):
        return True

    # Accept idiomatic Marathi half-past forms (e.g., 5:30 PM -> साडेपाच वाजता).
    for hm, mr_word in _HALF_PAST_MR_EQUIV.items():
        if hm in compact_entity and mr_word in compact_restored:
            return True

    # Accept o'clock forms where NLLB drops ':00' (e.g., '10:00 AM' -> 'सकाळी १०' or 'दस बजे').
    oclock_match = re.fullmatch(
        r"(\d{1,2}):00(?:\s*(?:a\.?m\.?|p\.?m\.?))?",
        compact_entity,
    )
    if oclock_match:
        hr_key = str(int(oclock_match.group(1)))
        if re.search(rf"(?<!\d){re.escape(hr_key)}(?!\d)", compact_restored):
            return True
        for word in _NUMBER_WORD_EQUIV.get(hr_key, ()):
            if word in compact_restored:
                return True

    # Accept translated number words for standalone 1..12 clock/count numerals.
    if len(digit_groups) == 1 and re.fullmatch(r"\d{1,2}", digit_groups[0]):
        num_key = str(int(digit_groups[0]))
        if re.search(rf"(?<!\d){re.escape(num_key)}(?!\d)", compact_restored):
            return True
        for word in _NUMBER_WORD_EQUIV.get(num_key, ()):
            if word in compact_restored:
                return True

    return False


class TranslationError(RuntimeError):
    """Raised when translation inference fails unexpectedly."""


class BaseTranslator(ABC):
    """Abstract translator contract so NLLB and IndicTrans2 are interchangeable."""

    @abstractmethod
    def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> str:
        """Translate a single text string from ``source_lang`` to ``target_lang``."""

    @abstractmethod
    def translate_batch(
        self,
        texts: Sequence[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> list[str]:
        """Translate multiple strings in one batched call."""


class NLLBTranslator(BaseTranslator):
    """CPU-friendly NLLB-200 translator with masking, chunking, retry, and caching."""

    def __init__(
        self,
        model_name: str = NLLB_MODEL_NAME,
        cache_size: int = TRANSLATION_CACHE_SIZE,
        num_beams: int = TRANSLATION_NUM_BEAMS,
        chunk_max_tokens: int = TRANSLATION_CHUNK_MAX_TOKENS,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_size = max(1, cache_size)
        self.num_beams = max(1, num_beams)
        self.chunk_max_tokens = max(20, chunk_max_tokens)
        self._cache: OrderedDict[tuple[str, LanguageCode, LanguageCode, int], str] = OrderedDict()
        self._cache_lock = Lock()

        if tokenizer is not None and model is not None:
            self._tokenizer = tokenizer
            self._model = model
        else:
            logger.info("Loading NLLB translation model %s on CPU...", self.model_name)
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    dtype=torch.float32,
                    local_files_only=True,
                )
            except (OSError, ValueError):
                logger.info(
                    "Local cache incomplete for %s; fetching from Hugging Face Hub.",
                    self.model_name,
                )
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    dtype=torch.float32,
                )
            self._model.to("cpu")
            self._model.eval()
            if getattr(self._model, "generation_config", None) is not None:
                # Allow max_new_tokens to govern long chunks cleanly without max_length=200 clips.
                self._model.generation_config.max_length = None
            logger.info("Loaded NLLB translation model %s.", self.model_name)

    def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
        chunk_max_tokens: int | None = None,
    ) -> str:
        """Translate a single string, skipping work if source == target or empty."""
        if not text.strip() or source_lang == target_lang:
            return text
        return self.translate_batch(
            [text],
            source_lang,
            target_lang,
            num_beams=num_beams,
            chunk_max_tokens=chunk_max_tokens,
        )[0]

    def translate_batch(
        self,
        texts: Sequence[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
        chunk_max_tokens: int | None = None,
    ) -> list[str]:
        """Normalize, mask tokens, chunk long texts, batch translate with retry, and restore."""
        items = list(texts)
        if not items:
            return []
        if source_lang == target_lang:
            return items

        beams = max(1, num_beams) if num_beams is not None else self.num_beams
        max_tokens = (
            max(20, chunk_max_tokens)
            if chunk_max_tokens is not None
            else self.chunk_max_tokens
        )

        prepared_items: list[PreparedTranslationInput | None] = []
        plan_groups: list[list[LinePlan]] = []
        released_hours_list: list[list[tuple[str, str]]] = []
        released_nums_list: list[list[str]] = []
        flat_chunks: list[str] = []
        group_counts: list[int] = []

        for raw_text in items:
            if not raw_text.strip():
                prepared_items.append(None)
                plan_groups.append([])
                released_hours_list.append([])
                released_nums_list.append([])
                group_counts.append(0)
                continue

            prepared = mask_and_normalize(raw_text, source_lang=source_lang)
            prepared, released_hours, released_nums = _release_contextual_entities(
                prepared,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            plans = split_into_chunks(
                prepared.text,
                max_tokens=max_tokens,
                count_tokens=self._count_tokens,
            )
            item_chunks = [chunk for plan in plans for chunk in plan.chunks]
            prepared_items.append(prepared)
            plan_groups.append(plans)
            released_hours_list.append(released_hours)
            released_nums_list.append(released_nums)
            group_counts.append(len(item_chunks))
            flat_chunks.extend(item_chunks)

        if not flat_chunks:
            return items

        translated_chunks = self._translate_chunks_with_retry(
            flat_chunks,
            source_lang=source_lang,
            target_lang=target_lang,
            beams=beams,
            depth=0,
        )

        outputs: list[str] = []
        cursor = 0
        for raw_text, prepared, plans, released_hours, released_nums, count in zip(
            items,
            prepared_items,
            plan_groups,
            released_hours_list,
            released_nums_list,
            group_counts,
            strict=True,
        ):
            if prepared is None or count == 0:
                outputs.append(raw_text)
                cursor += count
                continue
            item_out_chunks = translated_chunks[cursor : cursor + count]
            cursor += count
            rejoined = rejoin_translated_lines(plans, item_out_chunks)
            missing_ids = find_missing_token_ids(rejoined, prepared.tokens)
            if missing_ids and beams < TRANSLATION_RETRY_BEAMS and hasattr(self._model, "generate"):
                retry_chunks = self._translate_chunks_with_retry(
                    [chunk for plan in plans for chunk in plan.chunks],
                    source_lang=source_lang,
                    target_lang=target_lang,
                    beams=TRANSLATION_RETRY_BEAMS,
                    depth=0,
                )
                retry_rejoined = rejoin_translated_lines(plans, retry_chunks)
                retry_missing = find_missing_token_ids(retry_rejoined, prepared.tokens)
                if len(retry_missing) < len(missing_ids):
                    rejoined = retry_rejoined
                    missing_ids = retry_missing

            restored = restore_tokens(rejoined, prepared.tokens, target_lang=target_lang)
            if missing_ids:
                restored = recover_missing_tokens(
                    source_masked=prepared.text,
                    restored_text=restored,
                    tokens=prepared.tokens,
                    missing_ids=missing_ids,
                    target_lang=target_lang,
                )
            for raw_hr, ascii_hr in released_hours:
                restored_ascii = restored.translate(_DEVANAGARI_TO_ASCII_DIGITS)
                word_match = target_lang != "en" and any(
                    w in restored_ascii.lower() for w in _NUMBER_WORD_EQUIV.get(ascii_hr, ())
                )
                if not word_match and not re.search(rf"(?<!\d){re.escape(ascii_hr)}(?!\d)", restored_ascii):
                    fallback_hr = ascii_hr if target_lang == "en" else raw_hr
                    restored = f"{restored.rstrip()} ({fallback_hr})"
            for num_val in released_nums:
                if not _numeric_entity_survived(num_val, restored):
                    restored = f"{restored.rstrip()} ({num_val})"
            outputs.append(restored)

        return outputs

    def _translate_chunks_with_retry(
        self,
        chunks: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        beams: int | None = None,
        depth: int = 0,
    ) -> list[str]:
        """Translate chunks using LRU cache and recursively split/retry if output looks truncated."""
        active_beams = max(1, beams) if beams is not None else self.num_beams
        results: list[str | None] = [None] * len(chunks)
        missing_texts: list[str] = []
        missing_positions: dict[str, list[int]] = {}

        for idx, chunk in enumerate(chunks):
            if not chunk.strip():
                results[idx] = chunk
                continue
            cached = self._cache_get((chunk, source_lang, target_lang, active_beams))
            if cached is not None:
                results[idx] = cached
                continue
            if chunk not in missing_positions:
                missing_texts.append(chunk)
                missing_positions[chunk] = []
            missing_positions[chunk].append(idx)

        if missing_texts:
            raw_outputs: list[str] = []
            for start in range(0, len(missing_texts), _NLLB_SUB_BATCH_SIZE):
                batch_slice = missing_texts[start : start + _NLLB_SUB_BATCH_SIZE]
                if active_beams != self.num_beams:
                    batch_outputs = self._run_nllb_batch(
                        batch_slice,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        num_beams=active_beams,
                    )
                else:
                    batch_outputs = self._run_nllb_batch(
                        batch_slice,
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                raw_outputs.extend(batch_outputs)

            for src_chunk, out_chunk in zip(missing_texts, raw_outputs, strict=True):
                final_out = out_chunk
                if depth < _MAX_TRUNCATION_RETRY_DEPTH and looks_truncated(src_chunk, out_chunk):
                    smaller_parts = split_chunk_smaller(src_chunk)
                    if len(smaller_parts) >= 2:
                        logger.info(
                            "Truncation check triggered (%s -> %s); retrying %d smaller sub-chunks.",
                            source_lang,
                            target_lang,
                            len(smaller_parts),
                        )
                        retried_parts = self._translate_chunks_with_retry(
                            smaller_parts,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            beams=active_beams,
                            depth=depth + 1,
                        )
                        joined_retry = " ".join(p.strip() for p in retried_parts if p.strip())
                        if joined_retry:
                            final_out = joined_retry

                self._cache_set((src_chunk, source_lang, target_lang, active_beams), final_out)
                for pos in missing_positions[src_chunk]:
                    results[pos] = final_out

        return [res if res is not None else orig for res, orig in zip(results, chunks, strict=True)]

    def _count_tokens(self, text: str) -> int:
        if hasattr(self._tokenizer, "encode"):
            try:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
            except Exception:  # noqa: BLE001
                pass
        return estimate_token_count(text)

    def _run_nllb_batch(
        self,
        texts: list[str],
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        num_beams: int | None = None,
    ) -> list[str]:
        """Run a single batched seq2seq generation pass on CPU."""
        src_nllb = LANG_CODE_TO_NLLB[source_lang]
        tgt_nllb = LANG_CODE_TO_NLLB[target_lang]
        active_beams = max(1, num_beams) if num_beams is not None else self.num_beams

        try:
            self._tokenizer.src_lang = src_nllb
            encoded = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TRANSLATION_INPUT_LENGTH,
            )
            forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(tgt_nllb)
            if forced_bos_token_id is None or forced_bos_token_id < 0:
                raise TranslationError(f"Unknown NLLB target language token: {tgt_nllb}")

            with torch.no_grad():
                generated_tokens = self._model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos_token_id,
                    max_new_tokens=MAX_TRANSLATION_NEW_TOKENS,
                    num_beams=active_beams,
                )

            decoded = self._tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
            )
            return [item.strip() for item in decoded]
        except Exception as exc:
            logger.exception(
                "NLLB translation failed (%s -> %s)", source_lang, target_lang
            )
            raise TranslationError(
                f"Translation failed from {source_lang} to {target_lang}: {exc}"
            ) from exc

    def _cache_get(self, key: tuple[str, LanguageCode, LanguageCode, int]) -> str | None:
        with self._cache_lock:
            value = self._cache.get(key)
            if value is not None:
                self._cache.move_to_end(key)
            return value

    def _cache_set(
        self, key: tuple[str, LanguageCode, LanguageCode, int], value: str
    ) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
