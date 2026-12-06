"""Single-block CSS styling for the BhashaSetu Streamlit workspace."""

from __future__ import annotations

import streamlit as st

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap');

:root {
    --bs-ground: #F4F2EE;
    --bs-card: #FFFFFF;
    --bs-border: #E4E0D8;
    --bs-text: #172033;
    --bs-muted: #5B6475;
    --bs-teal: #0E6B6B;
    --bs-teal-hover: #0A5454;
    --bs-teal-soft: #E6F2F2;
    --bs-saffron: #E8710A;
}

/* Hide Streamlit menu/footer/deploy actions while keeping sidebar controls visible */
#MainMenu,
footer,
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background-color: transparent !important;
}

[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #F4F2EE !important;
    color: #172033 !important;
    font-family: 'Inter', 'Noto Sans Devanagari', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 2.5rem !important;
    padding-bottom: 1rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 1480px !important;
}

/* Devanagari typography */
.bs-devanagari,
[lang="mr"],
[lang="hi"] {
    font-family: 'Noto Sans Devanagari', 'Inter', sans-serif !important;
    line-height: 1.5 !important;
}

/* Sidebar (~300px open, stays collapsible) */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E4E0D8 !important;
}

section[data-testid="stSidebar"][data-collapsed="false"] {
    width: 300px !important;
    min-width: 300px !important;
    max-width: 300px !important;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1rem !important;
}

/* Bordered containers as crisp 16px cards (Streamlit 1.68 stVerticalBlock + st-key) */
div[data-testid="stVerticalBlock"].st-key-col_customer,
div[data-testid="stVerticalBlock"].st-key-col_insights,
div[data-testid="stVerticalBlock"].st-key-col_replies {
    background-color: #FFFFFF !important;
    border: 1px solid #E4E0D8 !important;
    border-radius: 16px !important;
    padding: 0.9rem 1rem !important;
    gap: 0.45rem !important;
    box-shadow: none !important;
}

/* Reply cards inside Suggested replies column */
div[data-testid="stVerticalBlock"][class*="st-key-reply_card_"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E4E0D8 !important;
    border-radius: 16px !important;
    padding: 0.65rem 0.8rem !important;
    gap: 0.35rem !important;
    box-shadow: none !important;
}

/* Highlight selected reply card with 2px primary teal border */
div[data-testid="stVerticalBlock"][class*="st-key-reply_card_"][class*="_selected"] {
    border: 2px solid #0E6B6B !important;
}

/* Inputs & Textareas */
div[data-baseweb="textarea"] textarea,
div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #E4E0D8 !important;
    border-radius: 12px !important;
    color: #172033 !important;
    font-family: 'Inter', 'Noto Sans Devanagari', sans-serif !important;
}

/* Buttons: 44px high, 12px radius, primary teal with white text */
.stButton > button,
.stFormSubmitButton > button {
    min-height: 44px !important;
    height: 44px !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stFormSubmitButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #172033 !important;
    border: 1px solid #E4E0D8 !important;
}

.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover {
    border-color: #0E6B6B !important;
    color: #0E6B6B !important;
    background-color: #F4F2EE !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
    background-color: #0E6B6B !important;
    border: 1px solid #0E6B6B !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background-color: #0A5454 !important;
    border-color: #0A5454 !important;
    color: #FFFFFF !important;
}

/* Compact quick-sample buttons in equal-width 3-col rows */
[class*="st-key-sample_"] button {
    min-height: 34px !important;
    height: 34px !important;
    padding: 4px 8px !important;
    font-size: 12px !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

/* Compact secondary "Use <tone>" buttons inside reply cards */
[class*="st-key-use_tone_"] button {
    min-height: 36px !important;
    height: 36px !important;
    font-size: 13px !important;
}

/* Compact 80px customer message input and 84px draft box */
.st-key-customer_input_box textarea {
    min-height: 80px !important;
    height: 80px !important;
}

.st-key-draft_reply_text textarea {
    min-height: 84px !important;
    height: 84px !important;
}

/* Segmented controls (Streamlit 1.68 stButtonGroup / stBaseButton-segmented_controlActive) */
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] button[data-selected="true"] {
    background-color: #0E6B6B !important;
    color: #FFFFFF !important;
    border-color: #0E6B6B !important;
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_control"] {
    background-color: #FFFFFF !important;
    color: #172033 !important;
    border-color: #E4E0D8 !important;
}

/* Sidebar brand */
.bs-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 12px;
    margin-bottom: 8px;
    border-bottom: 1px solid #E4E0D8;
}
.bs-brand-title {
    font-size: 18px;
    font-weight: 700;
    color: #172033;
    line-height: 1.2;
}
.bs-brand-sub {
    font-size: 12px;
    color: #5B6475;
}

/* Page header */
.bs-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
}
h1.bs-header-title {
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    color: #172033 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.2 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.bs-header-sub {
    font-size: 13px;
    color: #5B6475;
    margin-top: 2px;
}
.bs-header-chips {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

/* Column headings */
.bs-col-title {
    font-size: 15.5px;
    font-weight: 700;
    color: #172033;
    margin-bottom: 2px;
}
.bs-section-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5B6475;
    margin: 4px 0 3px 0;
}

/* Chips */
.bs-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
}
.bs-chip-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}
.bs-chip-teal { background: #E6F2F2; color: #0E6B6B; border: 1px solid #B8DADA; }
.bs-chip-teal .bs-chip-dot { background: #0E6B6B; }
.bs-chip-green { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.bs-chip-green .bs-chip-dot { background: #10B981; }
.bs-chip-red { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.bs-chip-red .bs-chip-dot { background: #EF4444; }
.bs-chip-saffron { background: #FFF7ED; color: #C2410C; border: 1px solid #FED7AA; }
.bs-chip-saffron .bs-chip-dot { background: #E8710A; }
.bs-chip-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.bs-chip-amber .bs-chip-dot { background: #D97706; }
.bs-chip-neutral { background: #F4F2EE; color: #172033; border: 1px solid #E4E0D8; }
.bs-chip-muted { background: #F4F2EE; color: #5B6475; border: 1px solid #E4E0D8; }

.bs-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 2px 0 6px 0;
}

/* Stat tiles */
.bs-stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 6px;
}
.bs-stat-tile {
    background: #F4F2EE;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    padding: 8px 10px;
}
.bs-stat-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #5B6475;
}
.bs-stat-value {
    font-size: 17px;
    font-weight: 700;
    color: #172033;
    margin-top: 1px;
}
.bs-stat-sub {
    font-size: 11px;
    color: #5B6475;
    margin-top: 1px;
}

/* Original vs English translation card */
.bs-compare-card {
    background: #F4F2EE;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    padding: 9px 12px;
    margin-bottom: 6px;
}
.bs-compare-block + .bs-compare-block {
    margin-top: 7px;
    padding-top: 7px;
    border-top: 1px solid #E4E0D8;
}
.bs-compare-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #5B6475;
    margin-bottom: 3px;
}
.bs-compare-text {
    font-size: 14px;
    color: #172033;
    line-height: 1.5;
}

/* Soft amber warning banner */
.bs-amber-banner {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 12px;
    padding: 10px 12px;
    color: #92400E;
    font-size: 13px;
    line-height: 1.45;
    margin-bottom: 12px;
}
.bs-amber-banner ul {
    margin: 4px 0 0 16px;
    padding: 0;
}

/* Latency bars */
.bs-latency-box {
    background: #F4F2EE;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 4px;
}
.bs-latency-row {
    display: grid;
    grid-template-columns: 74px 1fr 56px;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    font-size: 12.5px;
}
.bs-latency-row:last-child {
    margin-bottom: 0;
}
.bs-latency-name {
    color: #172033;
    font-weight: 600;
}
.bs-latency-track {
    width: 100%;
    height: 8px;
    background: #E4E0D8;
    border-radius: 999px;
    overflow: hidden;
}
.bs-latency-fill {
    height: 100%;
    border-radius: 999px;
    background: #0E6B6B;
}
.bs-latency-fill-slow {
    background: #E8710A;
}
.bs-latency-sec {
    text-align: right;
    color: #5B6475;
    font-variant-numeric: tabular-nums;
    font-weight: 500;
}
.bs-latency-total {
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid #E4E0D8;
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: #5B6475;
    font-weight: 600;
}

/* Chat bubbles */
.bs-chat-feed {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin: 4px 0 6px 0;
    padding: 8px;
    background: #F4F2EE;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    max-height: 260px;
    overflow-y: auto;
}
.bs-bubble-wrap {
    display: flex;
    flex-direction: column;
    max-width: 88%;
}
.bs-bubble-wrap-customer {
    align-self: flex-start;
    align-items: flex-start;
}
.bs-bubble-wrap-owner {
    align-self: flex-end;
    align-items: flex-end;
}
.bs-bubble {
    padding: 10px 14px;
    border-radius: 14px;
    font-size: 14px;
    line-height: 1.5;
    word-break: break-word;
}
.bs-bubble-customer {
    background: #FFFFFF;
    color: #172033;
    border: 1px solid #E4E0D8;
    border-bottom-left-radius: 4px;
}
.bs-bubble-owner {
    background: #0E6B6B;
    color: #FFFFFF;
    border: 1px solid #0E6B6B;
    border-bottom-right-radius: 4px;
}
.bs-bubble-sub {
    font-size: 11.5px;
    color: #5B6475;
    margin-top: 4px;
    line-height: 1.4;
}
.bs-bubble-wrap-owner .bs-bubble-sub {
    text-align: right;
}

/* Reply cards & review note */
.bs-reply-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 3px;
}
.bs-reply-tone {
    font-size: 13.5px;
    font-weight: 700;
    color: #172033;
}
.bs-reply-body {
    font-size: 13.5px;
    color: #172033;
    line-height: 1.45;
    margin-bottom: 4px;
}
.bs-reply-pivot {
    font-size: 11.5px;
    color: #5B6475;
    margin-bottom: 4px;
}
.bs-review-note {
    font-size: 11.5px;
    color: #5B6475;
    text-align: center;
    margin-top: 4px;
}
.bs-empty-state {
    background: #F4F2EE;
    border: 1px dashed #E4E0D8;
    border-radius: 12px;
    padding: 12px 12px;
    color: #5B6475;
    font-size: 13px;
    text-align: center;
    line-height: 1.45;
    margin-bottom: 4px;
}

div[data-testid="stVerticalBlock"][class*="st-key-col_"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}
</style>
"""


def inject_styles() -> None:
    """Inject the single global CSS block for the BhashaSetu theme."""
    st.markdown(APP_CSS, unsafe_allow_html=True)
