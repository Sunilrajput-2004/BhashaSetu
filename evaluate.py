"""CLI evaluation runner for BhashaSetu multilingual NLP pipeline.

Runs offline evaluation against data/test_set.csv across:
1. Language detection accuracy (overall, per language, Devanagari vs Romanized, 3x3 confusion matrix).
2. Devanagari-to-English translation quality (sacrebleu chrF and BLEU + 5 worst examples).
3. Intent classification accuracy across 15 stratified rows via BhashaSetuPipeline (skippable via --skip-llm).
4. Per-stage latency statistics (mean, p50, p95 in milliseconds).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import sacrebleu

from config import (
    DEFAULT_OWNER_NAME,
    LANGUAGE_CODES,
    OLLAMA_MODEL_NAME,
    RESULTS_DIR,
    TEST_SET_PATH,
    LanguageCode,
)
from core.detect import LanguageDetector
from core.llm import OllamaLLMClient
from core.pipeline import BhashaSetuPipeline
from core.schemas import ALLOWED_INTENTS, IntentType
from core.translate import NLLBTranslator

logger = logging.getLogger(__name__)
_EVAL_LANG_ORDER: tuple[LanguageCode, ...] = ("hi", "mr", "en")


@dataclass(frozen=True, slots=True)
class EvalSample:
    """Single labeled row loaded from the evaluation CSV dataset."""

    index: int
    text: str
    true_lang: LanguageCode
    script: str
    true_intent: IntentType
    ref_en: str


def load_test_dataset(
    csv_path: Path = TEST_SET_PATH,
    limit: int | None = None,
) -> list[EvalSample]:
    """Load labeled evaluation examples from CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {csv_path}")

    samples: list[EvalSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            true_lang = (row.get("true_lang") or "").strip().lower()
            script = (row.get("script") or "").strip().lower()
            true_intent = (row.get("true_intent") or "").strip().lower()
            ref_en = (row.get("ref_en") or "").strip()

            if not text:
                raise ValueError(f"Row {idx} in {csv_path} has empty 'text'.")
            if true_lang not in LANGUAGE_CODES:
                raise ValueError(
                    f"Row {idx} in {csv_path} has invalid 'true_lang': {true_lang!r}."
                )
            if script not in ("devanagari", "roman"):
                raise ValueError(
                    f"Row {idx} in {csv_path} has invalid 'script': {script!r}."
                )
            if true_intent not in ALLOWED_INTENTS:
                raise ValueError(
                    f"Row {idx} in {csv_path} has invalid 'true_intent': {true_intent!r}."
                )

            samples.append(
                EvalSample(
                    index=idx,
                    text=text,
                    true_lang=true_lang,  # type: ignore[arg-type]
                    script=script,
                    true_intent=true_intent,  # type: ignore[arg-type]
                    ref_en=ref_en,
                )
            )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        samples = samples[:limit]

    if not samples:
        raise ValueError(f"No evaluation rows found in {csv_path}.")
    return samples


def select_stratified_intent_indices(
    samples: Sequence[EvalSample],
    target_count: int = 15,
) -> set[int]:
    """Pick a deterministic stratified subset of sample indices across all intents."""
    if len(samples) <= target_count:
        return {sample.index for sample in samples}

    buckets: dict[str, list[EvalSample]] = defaultdict(list)
    for sample in samples:
        buckets[sample.true_intent].append(sample)

    # Prefer Devanagari/English examples earlier inside each intent bucket while keeping round-robin order.
    for intent in buckets:
        buckets[intent].sort(
            key=lambda s: (0 if s.script == "devanagari" or s.true_lang == "en" else 1, s.index)
        )

    selected: list[int] = []
    cursors: dict[str, int] = {intent: 0 for intent in ALLOWED_INTENTS}
    while len(selected) < target_count:
        progressed = False
        for intent in ALLOWED_INTENTS:
            items = buckets.get(intent, [])
            pos = cursors[intent]
            if pos < len(items):
                selected.append(items[pos].index)
                cursors[intent] = pos + 1
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break

    return set(selected)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute interpolated percentile in [0, 100] over non-empty numeric values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(float(ordered[low]), 2)
    weight = rank - low
    interpolated = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return round(float(interpolated), 2)


def summarize_latencies(values: Sequence[float]) -> dict[str, float | int]:
    """Return count, mean, p50, and p95 latencies in milliseconds."""
    if not values:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "count": len(values),
        "mean_ms": round(float(statistics.mean(values)), 2),
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
    }


def _safe_rate(correct: int, total: int) -> float:
    return round((correct / total), 4) if total > 0 else 0.0


def _compute_detection_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    correct = sum(1 for r in records if r["true_lang"] == r["pred_lang"])

    per_language: dict[str, dict[str, Any]] = {}
    for lang in LANGUAGE_CODES:
        subset = [r for r in records if r["true_lang"] == lang]
        lang_correct = sum(1 for r in subset if r["pred_lang"] == lang)
        per_language[lang] = {
            "correct": lang_correct,
            "total": len(subset),
            "accuracy": _safe_rate(lang_correct, len(subset)),
        }

    by_script: dict[str, dict[str, Any]] = {}
    for script_name in ("devanagari", "roman"):
        subset = [r for r in records if r["script"] == script_name]
        script_correct = sum(1 for r in subset if r["true_lang"] == r["pred_lang"])
        by_script[script_name] = {
            "correct": script_correct,
            "total": len(subset),
            "accuracy": _safe_rate(script_correct, len(subset)),
        }

    roman_non_en = [
        r for r in records if r["script"] == "roman" and r["true_lang"] in ("mr", "hi")
    ]
    roman_non_en_correct = sum(
        1 for r in roman_non_en if r["true_lang"] == r["pred_lang"]
    )
    by_script["roman_indic_only"] = {
        "correct": roman_non_en_correct,
        "total": len(roman_non_en),
        "accuracy": _safe_rate(roman_non_en_correct, len(roman_non_en)),
    }

    confusion: dict[str, dict[str, int]] = {
        true_l: {pred_l: 0 for pred_l in LANGUAGE_CODES} for true_l in LANGUAGE_CODES
    }
    for r in records:
        confusion[r["true_lang"]][r["pred_lang"]] += 1

    return {
        "correct": correct,
        "total": total,
        "accuracy": _safe_rate(correct, total),
        "per_language": per_language,
        "by_script": by_script,
        "confusion_matrix": confusion,
    }


def _compute_translation_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    deva_rows = [r for r in records if r["script"] == "devanagari" and r["ref_en"]]
    if not deva_rows:
        return {
            "count": 0,
            "chrf": 0.0,
            "bleu": 0.0,
            "per_language": {},
            "worst_examples": [],
        }

    hyps = [r["pred_en"] for r in deva_rows]
    refs = [r["ref_en"] for r in deva_rows]
    corpus_chrf = round(float(sacrebleu.corpus_chrf(hyps, [refs]).score), 2)
    corpus_bleu = round(float(sacrebleu.corpus_bleu(hyps, [refs]).score), 2)

    per_language: dict[str, dict[str, Any]] = {}
    for lang in ("mr", "hi"):
        subset = [r for r in deva_rows if r["true_lang"] == lang]
        if not subset:
            continue
        sub_hyps = [r["pred_en"] for r in subset]
        sub_refs = [r["ref_en"] for r in subset]
        per_language[lang] = {
            "count": len(subset),
            "chrf": round(float(sacrebleu.corpus_chrf(sub_hyps, [sub_refs]).score), 2),
            "bleu": round(float(sacrebleu.corpus_bleu(sub_hyps, [sub_refs]).score), 2),
        }

    scored: list[dict[str, Any]] = []
    for r in deva_rows:
        sent_chrf = round(
            float(sacrebleu.sentence_chrf(r["pred_en"], [r["ref_en"]]).score), 2
        )
        sent_bleu = round(
            float(sacrebleu.sentence_bleu(r["pred_en"], [r["ref_en"]]).score), 2
        )
        scored.append(
            {
                "index": r["index"],
                "true_lang": r["true_lang"],
                "pred_lang": r["pred_lang"],
                "source_text": r["text"],
                "ref_en": r["ref_en"],
                "pred_en": r["pred_en"],
                "chrf": sent_chrf,
                "bleu": sent_bleu,
            }
        )

    scored.sort(key=lambda item: (item["chrf"], item["bleu"], item["index"]))
    worst_examples = scored[:5]

    return {
        "count": len(deva_rows),
        "chrf": corpus_chrf,
        "bleu": corpus_bleu,
        "per_language": per_language,
        "worst_examples": worst_examples,
    }


def _compute_intent_metrics(
    records: Sequence[dict[str, Any]],
    skip_llm: bool,
) -> dict[str, Any]:
    if skip_llm:
        return {
            "skipped": True,
            "evaluated_count": 0,
            "correct": 0,
            "accuracy": 0.0,
            "per_intent": {},
            "mismatches": [],
        }

    intent_rows = [r for r in records if r["pred_intent"] is not None]
    total = len(intent_rows)
    correct = sum(1 for r in intent_rows if r["pred_intent"] == r["true_intent"])

    counts_total: Counter[str] = Counter(r["true_intent"] for r in intent_rows)
    counts_correct: Counter[str] = Counter(
        r["true_intent"] for r in intent_rows if r["pred_intent"] == r["true_intent"]
    )
    per_intent: dict[str, dict[str, Any]] = {}
    for intent in ALLOWED_INTENTS:
        n_intent = counts_total.get(intent, 0)
        if n_intent == 0:
            continue
        n_right = counts_correct.get(intent, 0)
        per_intent[intent] = {
            "correct": n_right,
            "total": n_intent,
            "accuracy": _safe_rate(n_right, n_intent),
        }

    mismatches = [
        {
            "index": r["index"],
            "true_lang": r["true_lang"],
            "script": r["script"],
            "text": r["text"],
            "english_text": r["pred_en"],
            "true_intent": r["true_intent"],
            "pred_intent": r["pred_intent"],
            "used_fallback": bool(r["used_llm_fallback"]),
        }
        for r in intent_rows
        if r["pred_intent"] != r["true_intent"]
    ]

    return {
        "skipped": False,
        "evaluated_count": total,
        "correct": correct,
        "accuracy": _safe_rate(correct, total),
        "per_intent": per_intent,
        "mismatches": mismatches,
    }


def run_evaluation(
    csv_path: Path = TEST_SET_PATH,
    output_dir: Path = RESULTS_DIR,
    skip_llm: bool = False,
    limit: int | None = None,
    notes_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the offline evaluation suite and write report.json and report.md."""
    samples = load_test_dataset(csv_path=csv_path, limit=limit)
    owner_notes = (
        notes_path.read_text(encoding="utf-8")
        if notes_path is not None and notes_path.exists()
        else ""
    )
    intent_indices = (
        set()
        if skip_llm
        else select_stratified_intent_indices(samples, target_count=15)
    )

    detector: LanguageDetector | None = None
    translator: NLLBTranslator | None = None
    llm_client: OllamaLLMClient | None = None
    pipeline: BhashaSetuPipeline | None = None

    records: list[dict[str, Any]] = []
    detect_latencies: list[float] = []
    translate_latencies: list[float] = []
    llm_latencies: list[float] = []
    total_latencies: list[float] = []

    try:
        detector = LanguageDetector()
        translator = NLLBTranslator()
        llm_client = OllamaLLMClient()
        if not skip_llm:
            llm_client.warm_up()

        pipeline = BhashaSetuPipeline(
            detector=detector,
            translator=translator,
            llm_client=llm_client,
            storage=None,
        )

        for sample in samples:
            run_llm = (not skip_llm) and (sample.index in intent_indices)
            if run_llm:
                output = pipeline.analyze_message(
                    message=sample.text,
                    owner_language="en",
                    owner_name=DEFAULT_OWNER_NAME,
                    preferred_tone="Friendly",
                    faq_text=owner_notes,
                    history=(),
                    conversation_id=None,
                )
                pred_lang = output.detection.language
                confidence = output.detection.confidence
                pred_is_romanized = output.detection.is_romanized
                pred_en = output.english_text
                pred_intent = output.intent
                used_fallback = output.used_llm_fallback
                detect_ms = output.timings.detect_ms
                translate_ms = output.timings.translate_to_en_ms
                llm_ms = output.timings.llm_ms
                total_ms = output.timings.total_ms

                llm_latencies.append(llm_ms)
                total_latencies.append(total_ms)
            else:
                prepared = pipeline.prepare_inbound(
                    message=sample.text,
                    owner_language="en",
                )
                pred_lang = prepared.detection.language
                confidence = prepared.detection.confidence
                pred_is_romanized = prepared.detection.is_romanized
                pred_en = prepared.english_text
                pred_intent = None
                used_fallback = False
                detect_ms = prepared.detect_ms
                translate_ms = prepared.translate_to_en_ms
                llm_ms = None
                total_ms = round(detect_ms + translate_ms, 2)

                if skip_llm:
                    total_latencies.append(total_ms)

            detect_latencies.append(detect_ms)
            if pred_lang != "en":
                translate_latencies.append(translate_ms)

            records.append(
                {
                    "index": sample.index,
                    "text": sample.text,
                    "true_lang": sample.true_lang,
                    "script": sample.script,
                    "true_intent": sample.true_intent,
                    "ref_en": sample.ref_en,
                    "pred_lang": pred_lang,
                    "confidence": confidence,
                    "pred_is_romanized": pred_is_romanized,
                    "pred_en": pred_en,
                    "pred_intent": pred_intent,
                    "used_llm_fallback": used_fallback,
                    "detect_ms": detect_ms,
                    "translate_ms": translate_ms,
                    "llm_ms": llm_ms,
                    "total_ms": total_ms,
                }
            )
    finally:
        # Release heavy NLLB and detector objects from RAM before exiting.
        if translator is not None and hasattr(translator, "_translate_cached"):
            translator._translate_cached.cache_clear()
        pipeline = None
        translator = None
        detector = None
        llm_client = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    detection_metrics = _compute_detection_metrics(records)
    translation_metrics = _compute_translation_metrics(records)
    intent_metrics = _compute_intent_metrics(records, skip_llm=skip_llm)

    latency_metrics = {
        "detect": summarize_latencies(detect_latencies),
        "translate": summarize_latencies(translate_latencies),
        "llm": summarize_latencies(llm_latencies),
        "total": summarize_latencies(total_latencies),
        "total_scope": "stage1_only" if skip_llm else "full_pipeline_15_rows",
    }

    report: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": str(csv_path),
            "total_rows": len(samples),
            "intent_rows": len(intent_indices),
            "skip_llm": skip_llm,
            "llm_model": OLLAMA_MODEL_NAME,
        },
        "detection": detection_metrics,
        "translation": translation_metrics,
        "intent": intent_metrics,
        "latency_ms": latency_metrics,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_content = render_markdown_report(report)
    md_path.write_text(md_content, encoding="utf-8")

    return report


def _fmt_pct(accuracy: float) -> str:
    return f"{accuracy * 100:.1f}%"


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format the evaluation dictionary as a concise Markdown report."""
    meta = report["metadata"]
    det = report["detection"]
    trans = report["translation"]
    intent = report["intent"]
    lat = report["latency_ms"]

    intent_scope = (
        "Skipped (--skip-llm)"
        if meta["skip_llm"]
        else f"{meta['intent_rows']} stratified rows ({meta['llm_model']})"
    )

    lines: list[str] = [
        "# BhashaSetu Evaluation Report",
        "",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Dataset rows evaluated:** `{meta['total_rows']}`",
        f"- **Intent evaluation:** `{intent_scope}`",
        "",
        "## 1. Summary Metrics",
        "",
        "| Metric | Result | Notes |",
        "| :--- | :--- | :--- |",
        f"| Language detection (overall) | **{det['correct']}/{det['total']} ({_fmt_pct(det['accuracy'])})** | mr, hi, en across Devanagari + Romanized |",
        f"| Language detection (Devanagari) | **{det['by_script']['devanagari']['correct']}/{det['by_script']['devanagari']['total']} ({_fmt_pct(det['by_script']['devanagari']['accuracy'])})** | Natural Marathi & Hindi script |",
        f"| Language detection (Romanized all) | **{det['by_script']['roman']['correct']}/{det['by_script']['roman']['total']} ({_fmt_pct(det['by_script']['roman']['accuracy'])})** | Indic Romanized + English ({det['by_script']['roman_indic_only']['correct']}/{det['by_script']['roman_indic_only']['total']} on mr/hi Romanized) |",
        f"| Translation to English (`chrF`) | **{trans['chrf']:.2f}** | `sacrebleu` corpus chrF on {trans['count']} Devanagari rows |",
        f"| Translation to English (`BLEU`) | **{trans['bleu']:.2f}** | `sacrebleu` corpus BLEU on {trans['count']} Devanagari rows |",
    ]

    if intent["skipped"]:
        lines.append("| Intent classification | **Skipped** | Re-run without `--skip-llm` |")
    else:
        lines.append(
            f"| Intent classification | **{intent['correct']}/{intent['evaluated_count']} ({_fmt_pct(intent['accuracy'])})** | Stratified across all intent labels |"
        )

    lines.extend(
        [
            "",
            "## 2. Language Detection Breakdown & Confusion Matrix",
            "",
            "| True Language | Correct | Total | Accuracy |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for lang in _EVAL_LANG_ORDER:
        item = det["per_language"][lang]
        lines.append(
            f"| `{lang}` | {item['correct']} | {item['total']} | {_fmt_pct(item['accuracy'])} |"
        )

    cm = det["confusion_matrix"]
    lines.extend(
        [
            "",
            "**Confusion Matrix (`true` rows x `predicted` columns):**",
            "",
            "| True \\ Pred | `hi` | `mr` | `en` |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for true_l in _EVAL_LANG_ORDER:
        row_cm = cm[true_l]
        lines.append(
            f"| **`{true_l}`** | {row_cm['hi']} | {row_cm['mr']} | {row_cm['en']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Translation to English (Devanagari Rows)",
            "",
            "| Source Language | Rows | Corpus chrF | Corpus BLEU |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for lang, stats in trans["per_language"].items():
        lines.append(
            f"| `{lang}` | {stats['count']} | {stats['chrf']:.2f} | {stats['bleu']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 5 Worst-Scoring Devanagari Translations (by sentence chrF)",
            "",
            "| # | True -> Pred | Source Text | Reference English | Model English | chrF | BLEU |",
            "| ---: | :--- | :--- | :--- | :--- | ---: | ---: |",
        ]
    )
    for ex in trans["worst_examples"]:
        lines.append(
            f"| {ex['index']} | `{ex['true_lang']}->{ex['pred_lang']}` | "
            f"{_escape_md(ex['source_text'])} | {_escape_md(ex['ref_en'])} | "
            f"{_escape_md(ex['pred_en'])} | {ex['chrf']:.2f} | {ex['bleu']:.2f} |"
        )

    lines.extend(["", "## 4. Intent Classification", ""])
    if intent["skipped"]:
        lines.append("_Skipped via `--skip-llm`._")
    else:
        lines.extend(
            [
                "| Intent | Correct | Total | Accuracy |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for label, stats in intent["per_intent"].items():
            lines.append(
                f"| `{label}` | {stats['correct']} | {stats['total']} | {_fmt_pct(stats['accuracy'])} |"
            )

        if intent["mismatches"]:
            lines.extend(
                [
                    "",
                    "**Intent mismatches:**",
                    "",
                    "| # | Lang / Script | True | Predicted | English Pivot |",
                    "| ---: | :--- | :--- | :--- | :--- |",
                ]
            )
            for mis in intent["mismatches"]:
                lines.append(
                    f"| {mis['index']} | `{mis['true_lang']}/{mis['script']}` | "
                    f"`{mis['true_intent']}` | `{mis['pred_intent']}` | "
                    f"{_escape_md(mis['english_text'])} |"
                )

    lines.extend(
        [
            "",
            "## 5. Stage Latencies (ms)",
            "",
            f"_`total` scope: `{lat['total_scope']}`; `translate` covers non-English rows._",
            "",
            "| Stage | Samples | Mean (ms) | p50 (ms) | p95 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage in ("detect", "translate", "llm", "total"):
        st_data = lat[stage]
        lines.append(
            f"| `{stage}` | {st_data['count']} | {st_data['mean_ms']:.2f} | "
            f"{st_data['p50_ms']:.2f} | {st_data['p95_ms']:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _format_cli_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render an aligned plain-text table for terminal output."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        return " | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    out = [fmt_row(headers), sep]
    out.extend(fmt_row(row) for row in rows)
    return "\n".join(out)


def print_cli_summary(report: dict[str, Any], output_dir: Path) -> None:
    """Print concise formatted evaluation tables to stdout."""
    det = report["detection"]
    trans = report["translation"]
    intent = report["intent"]
    lat = report["latency_ms"]

    print("\n=== BhashaSetu Offline Evaluation ===")
    print(
        f"Dataset: {report['metadata']['dataset']} ({report['metadata']['total_rows']} rows)"
    )

    summary_rows: list[list[str]] = [
        [
            "Detection (overall)",
            f"{det['correct']}/{det['total']}",
            _fmt_pct(det["accuracy"]),
        ],
        [
            "Detection (Devanagari)",
            f"{det['by_script']['devanagari']['correct']}/{det['by_script']['devanagari']['total']}",
            _fmt_pct(det["by_script"]["devanagari"]["accuracy"]),
        ],
        [
            "Detection (Romanized all)",
            f"{det['by_script']['roman']['correct']}/{det['by_script']['roman']['total']}",
            _fmt_pct(det["by_script"]["roman"]["accuracy"]),
        ],
        [
            "Detection (Roman mr/hi)",
            f"{det['by_script']['roman_indic_only']['correct']}/{det['by_script']['roman_indic_only']['total']}",
            _fmt_pct(det["by_script"]["roman_indic_only"]["accuracy"]),
        ],
        [
            "Translation (Deva->EN)",
            f"n={trans['count']}",
            f"chrF={trans['chrf']:.2f} | BLEU={trans['bleu']:.2f}",
        ],
        [
            "Intent (LLM)",
            "skipped" if intent["skipped"] else f"{intent['correct']}/{intent['evaluated_count']}",
            "--" if intent["skipped"] else _fmt_pct(intent["accuracy"]),
        ],
    ]
    print("\n" + _format_cli_table(["Metric", "Support", "Score"], summary_rows))

    cm = det["confusion_matrix"]
    cm_rows = [
        [true_l, str(cm[true_l]["hi"]), str(cm[true_l]["mr"]), str(cm[true_l]["en"])]
        for true_l in _EVAL_LANG_ORDER
    ]
    print("\nDetection Confusion Matrix (rows=true, cols=pred):")
    print(_format_cli_table(["true\\pred", "hi", "mr", "en"], cm_rows))

    lat_rows = [
        [
            stage,
            str(lat[stage]["count"]),
            f"{lat[stage]['mean_ms']:.1f}",
            f"{lat[stage]['p50_ms']:.1f}",
            f"{lat[stage]['p95_ms']:.1f}",
        ]
        for stage in ("detect", "translate", "llm", "total")
    ]
    print("\nStage Latencies (ms):")
    print(_format_cli_table(["Stage", "N", "Mean", "p50", "p95"], lat_rows))

    print(
        f"\nSaved reports: {output_dir / 'report.md'} and {output_dir / 'report.json'}"
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate BhashaSetu language detection, translation, intent, and latency."
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip Ollama intent classification and measure detection + translation only.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N rows from data/test_set.csv.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=TEST_SET_PATH,
        help=f"Path to labeled CSV test set (default: {TEST_SET_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory for report.md and report.json (default: {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--notes",
        type=Path,
        default=None,
        help="Optional text file with owner notes (omitted by default for General Mode).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args(argv)
    report = run_evaluation(
        csv_path=args.dataset,
        output_dir=args.output_dir,
        skip_llm=args.skip_llm,
        limit=args.limit,
        notes_path=args.notes,
    )
    print_cli_summary(report, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
