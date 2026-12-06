"""Escaped HTML rendering helpers for the BhashaSetu UI."""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Literal

ChipVariant = Literal["teal", "saffron", "green", "red", "neutral", "amber", "muted"]


def _escape(value: object) -> str:
    """HTML-escape any dynamic text before inserting into HTML strings."""
    return html.escape(str(value), quote=True)


def _lang_attrs(language_code: str | None) -> str:
    """Return lang HTML attribute when language_code is provided."""
    if language_code:
        return f'lang="{_escape(language_code)}"'
    return ""


def _devanagari_class(language_code: str | None) -> str:
    """Return Devanagari font class when language is Marathi or Hindi."""
    return " bs-devanagari" if language_code in ("mr", "hi") else ""


def chip(
    label: str,
    variant: ChipVariant = "neutral",
    dot: bool = False,
    title: str | None = None,
) -> str:
    """Render a small pill chip with optional status indicator dot and hover tooltip."""
    dot_html = '<span class="bs-chip-dot"></span>' if dot else ""
    title_attr = f' title="{_escape(title)}"' if title else ""
    return (
        f'<span class="bs-chip bs-chip-{_escape(variant)}"{title_attr}>'
        f"{dot_html}{_escape(label)}</span>"
    )


def stat_tile(
    label: str,
    value: str,
    sublabel: str = "",
    language_code: str | None = None,
) -> str:
    """Render a compact metric tile for Language or Confidence."""
    sub_html = (
        f'<div class="bs-stat-sub">{_escape(sublabel)}</div>' if sublabel else ""
    )
    val_cls = f"bs-stat-value{_devanagari_class(language_code)}"
    lang_attr = _lang_attrs(language_code)
    return (
        '<div class="bs-stat-tile">'
        f'<div class="bs-stat-label">{_escape(label)}</div>'
        f'<div class="{val_cls}" {lang_attr}>{_escape(value)}</div>'
        f"{sub_html}"
        "</div>"
    )


def latency_bars(
    detect_ms: float,
    translate_ms: float,
    llm_ms: float,
    total_ms: float | None = None,
    llm_pending: bool = False,
) -> str:
    """Render horizontal stage latency bars with slowest stage highlighted in saffron."""
    stages: list[tuple[str, float, bool]] = [
        ("Detect", max(0.0, detect_ms) / 1000.0, False),
        ("Translate", max(0.0, translate_ms) / 1000.0, False),
        ("LLM", max(0.0, llm_ms) / 1000.0, llm_pending),
    ]
    max_sec = max((val for _, val, pending in stages if not pending), default=0.0)

    rows_html: list[str] = []
    for name, sec, pending in stages:
        if pending:
            width_pct = 0
            fill_class = "bs-latency-fill"
            right_text = "running..."
        else:
            is_slowest = max_sec > 0.0 and sec == max_sec
            width_pct = 0 if sec == 0.0 else max(6, round((sec / max_sec) * 100))
            fill_class = (
                "bs-latency-fill bs-latency-fill-slow"
                if is_slowest
                else "bs-latency-fill"
            )
            right_text = f"{sec:.2f} s"

        rows_html.append(
            '<div class="bs-latency-row">'
            f'<span class="bs-latency-name">{_escape(name)}</span>'
            '<div class="bs-latency-track">'
            f'<div class="{fill_class}" style="width:{width_pct}%;"></div>'
            "</div>"
            f'<span class="bs-latency-sec">{_escape(right_text)}</span>'
            "</div>"
        )

    total_html = ""
    if total_ms is not None and not llm_pending:
        total_html = (
            '<div class="bs-latency-total">'
            "<span>Total pipeline</span>"
            f"<span>{_escape(f'{max(0.0, total_ms) / 1000.0:.2f} s')}</span>"
            "</div>"
        )

    return f'<div class="bs-latency-box">{"".join(rows_html)}{total_html}</div>'


def chat_bubble(
    role: Literal["customer", "owner"],
    primary_text: str,
    language_code: str,
    english_copy: str | None = None,
    meta_label: str = "",
) -> str:
    """Render a left-aligned customer bubble or right-aligned teal owner bubble."""
    wrap_cls = (
        "bs-bubble-wrap bs-bubble-wrap-customer"
        if role == "customer"
        else "bs-bubble-wrap bs-bubble-wrap-owner"
    )
    bubble_cls = (
        "bs-bubble bs-bubble-customer"
        if role == "customer"
        else "bs-bubble bs-bubble-owner"
    )
    lang_cls = " bs-devanagari" if language_code in ("mr", "hi") else ""
    lang_attr = f'lang="{_escape(language_code)}"'

    sub_parts: list[str] = []
    if meta_label:
        sub_parts.append(_escape(meta_label))
    if english_copy and english_copy.strip() and english_copy.strip() != primary_text.strip():
        sub_parts.append(f"English: {_escape(english_copy.strip())}")

    sub_html = (
        f'<div class="bs-bubble-sub">{" · ".join(sub_parts)}</div>'
        if sub_parts
        else ""
    )

    return (
        f'<div class="{wrap_cls}">'
        f'<div class="{bubble_cls}{lang_cls}" {lang_attr}>{_escape(primary_text)}</div>'
        f"{sub_html}"
        "</div>"
    )


def sidebar_brand() -> str:
    """Render sidebar logo SVG and BhashaSetu brand mark."""
    svg_logo = (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect width="32" height="32" rx="9" fill="#0E6B6B"/>'
        '<path d="M8 19C10.5 13 21.5 13 24 19" stroke="#FFFFFF" '
        'stroke-width="2.2" stroke-linecap="round"/>'
        '<path d="M9.5 19H22.5" stroke="#E8710A" stroke-width="2.2" '
        'stroke-linecap="round"/>'
        '<circle cx="16" cy="11.5" r="2" fill="#E8710A"/>'
        "</svg>"
    )
    return (
        '<div class="bs-brand">'
        f"{svg_logo}"
        "<div>"
        '<div class="bs-brand-title">BhashaSetu</div>'
        '<div class="bs-brand-sub">AI Multilingual Assistant</div>'
        "</div>"
        "</div>"
    )


def page_header(
    title: str,
    subtitle: str,
    ollama_online: bool,
    model_name: str,
) -> str:
    """Render top workspace title, subtitle, and right-aligned runtime status chips."""
    if ollama_online:
        ollama_chip = chip(f"Ollama online · {model_name}", variant="green", dot=True)
    else:
        ollama_chip = chip(f"Ollama offline · {model_name}", variant="red", dot=True)

    offline_chip = chip("100% offline", variant="teal")
    return (
        '<div class="bs-header">'
        "<div>"
        f'<h1 class="bs-header-title">{_escape(title)}</h1>'
        f'<div class="bs-header-sub">{_escape(subtitle)}</div>'
        "</div>"
        f'<div class="bs-header-chips">{ollama_chip}{offline_chip}</div>'
        "</div>"
    )


def warning_banner(warnings: Sequence[str]) -> str:
    """Render a soft amber banner for detection, Romanized, or fallback warnings."""
    items = [w.strip() for w in warnings if w and w.strip()]
    if not items:
        return ""
    if len(items) == 1:
        body = f"<strong>Notice:</strong> {_escape(items[0])}"
    else:
        lis = "".join(f"<li>{_escape(item)}</li>" for item in items)
        body = f"<strong>Notice:</strong><ul>{lis}</ul>"
    return f'<div class="bs-amber-banner">{body}</div>'


def original_vs_english_card(
    original_text: str,
    original_lang_label: str,
    original_lang_code: str,
    english_text: str,
    owner_text: str | None = None,
    owner_lang_label: str | None = None,
    owner_lang_code: str | None = None,
    converted_text: str | None = None,
    converted_note: str | None = None,
) -> str:
    """Render original message, optional Romanized->Devanagari text, owner translation, and pivot."""
    orig_cls = f"bs-compare-text{_devanagari_class(original_lang_code)}"
    blocks = [
        '<div class="bs-compare-block">'
        f'<div class="bs-compare-label">Original ({_escape(original_lang_label)})</div>'
        f'<div class="{orig_cls}" {_lang_attrs(original_lang_code)}>{_escape(original_text)}</div>'
        "</div>",
    ]

    if converted_text:
        conv_label = converted_note or "Romanized, converted automatically"
        blocks.append(
            '<div class="bs-compare-block">'
            f'<div class="bs-compare-label">{_escape(conv_label)}</div>'
            f'<div class="bs-compare-text bs-devanagari" {_lang_attrs(original_lang_code)}>{_escape(converted_text)}</div>'
            "</div>"
        )

    if owner_text is not None and owner_lang_label and owner_lang_code:
        own_cls = f"bs-compare-text{_devanagari_class(owner_lang_code)}"
        blocks.append(
            '<div class="bs-compare-block">'
            f'<div class="bs-compare-label">Translated for you ({_escape(owner_lang_label)})</div>'
            f'<div class="{own_cls}" {_lang_attrs(owner_lang_code)}>{_escape(owner_text)}</div>'
            "</div>"
        )
    else:
        blocks.append(
            '<div class="bs-compare-block">'
            '<div class="bs-compare-label">English translation</div>'
            f'<div class="bs-compare-text" lang="en">{_escape(english_text)}</div>'
            "</div>"
        )

    if (
        owner_lang_code is not None
        and owner_lang_code != "en"
        and original_lang_code != "en"
        and english_text.strip()
        and english_text.strip() != (owner_text or "").strip()
    ):
        blocks.append(
            '<div class="bs-compare-block">'
            '<div class="bs-compare-label">English pivot (for AI replies)</div>'
            f'<div class="bs-compare-text" lang="en">{_escape(english_text)}</div>'
            "</div>"
        )

    return f'<div class="bs-compare-card">{"".join(blocks)}</div>'
