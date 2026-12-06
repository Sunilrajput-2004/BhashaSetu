"""End-to-end Playwright test runner and recorded demo generator for BhashaSetu.

Launches the real Streamlit app on port 8501 in headless mode, drives Edge/Chrome
across scenarios (a)-(l) with visible captions, captures per-step screenshots and
video (demo.webm + demo.mp4 via ffmpeg), stops the app, runs pytest and
`evaluate.py --skip-llm`, and writes report.md + report.json under demo_output/<ts>/.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
STREAMLIT_PORT = 8501
STREAMLIT_URL = f"http://127.0.0.1:{STREAMLIT_PORT}"
VIEWPORT = {"width": 1536, "height": 864}

StatusType = Literal["PASS", "WARN", "FAIL"]


@dataclass
class StepReport:
    step: str
    scenario: str
    status: StatusType
    ui_seconds: float
    pipeline_seconds: float | None
    screenshot: str
    details: str
    bug_source: str = ""


def _inject_caption(page: Page, text: str) -> None:
    """Render an unobtrusive floating demo caption bar outside Streamlit's #root."""
    page.evaluate(
        """(captionText) => {
            let el = document.getElementById('bs-demo-caption-banner');
            if (!el) {
                el = document.createElement('div');
                el.id = 'bs-demo-caption-banner';
                el.style.position = 'fixed';
                el.style.left = '50%';
                el.style.bottom = '14px';
                el.style.transform = 'translateX(-50%)';
                el.style.zIndex = '999999';
                el.style.background = 'rgba(23, 32, 51, 0.92)';
                el.style.color = '#FFFFFF';
                el.style.border = '1.5px solid #0E6B6B';
                el.style.borderRadius = '10px';
                el.style.padding = '7px 16px';
                el.style.fontFamily = 'Inter, sans-serif';
                el.style.fontSize = '13px';
                el.style.fontWeight = '600';
                el.style.letterSpacing = '0.01em';
                el.style.boxShadow = '0 6px 18px rgba(0,0,0,0.22)';
                el.style.pointerEvents = 'none';
                el.style.maxWidth = '88vw';
                el.style.textAlign = 'center';
                document.body.appendChild(el);
            }
            el.textContent = captionText;
        }""",
        text,
    )


def _pause(slow: bool, multiplier: float = 1.0) -> None:
    if slow:
        time.sleep(2.5 * multiplier)
    else:
        time.sleep(0.35 * multiplier)


def _configure_playwright_ffmpeg(vid_tmp_dir: Path) -> None:
    """Expose system ffmpeg via PLAYWRIGHT_BROWSERS_PATH without running 'playwright install'."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    default_pw = Path(local_app) / "ms-playwright" if local_app else Path.home() / "AppData/Local/ms-playwright"

    rev = "1013"
    browsers_json = VENV_PYTHON.parent.parent / "Lib" / "site-packages" / "playwright" / "driver" / "package" / "browsers.json"
    if browsers_json.exists():
        try:
            data = json.loads(browsers_json.read_text(encoding="utf-8"))
            for item in data.get("browsers", []):
                if item.get("name") == "ffmpeg" and item.get("revision"):
                    rev = str(item["revision"])
                    break
        except Exception:
            pass

    exe_name = "ffmpeg-win64.exe" if os.name == "nt" else "ffmpeg-linux"
    if (default_pw / f"ffmpeg-{rev}" / exe_name).exists():
        return

    sys_ffmpeg = shutil.which("ffmpeg")
    if not sys_ffmpeg:
        return

    pw_root = vid_tmp_dir / "_pw_browsers"
    target_dir = pw_root / f"ffmpeg-{rev}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_exe = target_dir / exe_name
    if not target_exe.exists():
        try:
            os.link(sys_ffmpeg, str(target_exe))
        except OSError:
            shutil.copy2(sys_ffmpeg, target_exe)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(pw_root)


def _start_streamlit(log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    """Start Streamlit once on port 8501 headless and wait until health check returns 200."""
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    cmd = [
        str(VENV_PYTHON),
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "app.py"),
        "--server.port",
        str(STREAMLIT_PORT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=creationflags,
    )
    deadline = time.perf_counter() + 90.0
    health_url = f"{STREAMLIT_URL}/_stcore/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_fh.flush()
            raise RuntimeError(f"Streamlit exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc, log_fh
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.5)
    proc.terminate()
    raise TimeoutError("Timed out waiting for Streamlit health endpoint on port 8501.")


def _stop_streamlit(proc: subprocess.Popen[str] | None, log_fh: Any | None) -> None:
    """Cleanly terminate Streamlit and any child workers on Windows/POSIX."""
    if proc is not None and proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                text=True,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass


def _launch_browser(pw: Any) -> Browser:
    """Launch system Microsoft Edge headless without Playwright browser downloads."""
    for channel in ("msedge", "chrome"):
        try:
            return pw.chromium.launch(
                channel=channel,
                headless=True,
                args=["--window-size=1536,864"],
            )
        except Exception as exc:
            last_err = exc
            print(f"Browser channel={channel!r} launch skipped ({exc}); trying fallback...", flush=True)
    raise RuntimeError(f"Could not launch Edge or Chrome: {last_err}")


def _wait_ready_app(page: Page, timeout_ms: int = 240_000) -> None:
    """Wait until Streamlit finishes initial load and model initialization."""
    page.locator('text="BhashaSetu Workspace"').wait_for(state="visible", timeout=timeout_ms)
    page.locator('[data-testid="stSpinner"]').wait_for(state="detached", timeout=timeout_ms)
    page.locator('button:has-text("Analyze message")').wait_for(state="visible", timeout=timeout_ms)


def _wait_spinners_gone(page: Page, timeout_ms: int = 240_000) -> None:
    """Wait until all Streamlit spinners vanish and page settles briefly."""
    page.wait_for_function(
        "() => document.querySelectorAll('[data-testid=\"stSpinner\"]').length === 0",
        timeout=timeout_ms,
    )
    time.sleep(0.2)


def _check_page_health(page: Page) -> list[str]:
    """Verify no Streamlit exception boxes or Python Tracebacks exist on screen."""
    errors: list[str] = []
    exc_count = page.locator('[data-testid="stException"]').count()
    if exc_count > 0:
        exc_txt = page.locator('[data-testid="stException"]').first.inner_text()[:250]
        errors.append(f"Streamlit exception visible ({exc_count}): {exc_txt}")
    body_text = page.locator("body").inner_text()
    if "Traceback (most recent call last)" in body_text or re.search(r"\bTraceback\b", body_text):
        errors.append("Page text contains 'Traceback'.")
    return errors


def _read_total_pipeline_seconds(page: Page) -> float | None:
    """Parse Total pipeline seconds from .bs-latency-total if present."""
    loc = page.locator(".st-key-col_insights .bs-latency-total")
    if loc.count() == 0:
        return None
    text = loc.last.inner_text()
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*s", text)
    return float(m.group(1)) if m else None


def _read_stage_llm_text(page: Page) -> str:
    """Read exact displayed LLM latency string (e.g. '8.42 s') from latency bars."""
    rows = page.locator(".st-key-col_insights .bs-latency-row")
    for idx in range(rows.count()):
        row_text = rows.nth(idx).inner_text()
        if "LLM" in row_text:
            return row_text.strip()
    return ""


def _read_reply_cards(page: Page) -> list[str]:
    cards = page.locator(".st-key-col_replies .bs-reply-body")
    return [cards.nth(i).inner_text().strip() for i in range(cards.count())]


def _get_active_segment_text(page: Page, container_key_class: str) -> str:
    """Read active segmented control button label via aria-checked / aria-pressed / kind."""
    buttons = page.locator(f".{container_key_class} button")
    for idx in range(buttons.count()):
        btn = buttons.nth(idx)
        aria_pressed = btn.get_attribute("aria-pressed")
        aria_checked = btn.get_attribute("aria-checked")
        kind = btn.get_attribute("kind") or ""
        testid = btn.get_attribute("data-testid") or ""
        if (
            aria_pressed == "true"
            or aria_checked == "true"
            or "Active" in kind
            or "Active" in testid
        ):
            return btn.inner_text().strip()
    return ""


def _click_analyze_and_wait(page: Page, message: str, caption: str, timeout_ms: int = 240_000) -> float:
    """Type customer message, click Analyze message, wait for Send enabled & spinner gone."""
    _inject_caption(page, caption)
    box = page.locator(".st-key-customer_input_box textarea")
    box.wait_for(state="visible", timeout=30_000)
    box.fill(message)
    analyze_btn = page.locator('button:has-text("Analyze message")')
    t0 = time.perf_counter()
    analyze_btn.click()
    time.sleep(0.25)

    # Wait until the new message renders in col_insights, Send is enabled, cards=3, and spinners are gone.
    snippet = message.strip()[:24]
    page.wait_for_function(
        """(expectedSnippet) => {
            const spinners = document.querySelectorAll('[data-testid="stSpinner"]').length;
            const insights = document.querySelector('.st-key-col_insights');
            const hasMsg = Boolean(insights) && insights.innerText.includes(expectedSnippet);
            const btns = Array.from(document.querySelectorAll('.st-key-col_replies button'));
            const sendBtn = btns.find(b => b.innerText && b.innerText.includes('Send in ') && !b.disabled);
            const cards = document.querySelectorAll('.st-key-col_replies .bs-reply-body').length;
            return spinners === 0 && hasMsg && Boolean(sendBtn) && cards === 3;
        }""",
        arg=snippet,
        timeout=timeout_ms,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    _inject_caption(page, caption)
    return elapsed


def _click_send_and_wait(page: Page, caption: str, timeout_ms: int = 240_000) -> float:
    """Click active 'Send in ...' button and wait until 'Reply sent' is rendered."""
    _inject_caption(page, caption)
    send_btn = page.locator('.st-key-col_replies button:has-text("Send in ")').first
    send_btn.wait_for(state="visible", timeout=30_000)
    t0 = time.perf_counter()
    send_btn.click()
    page.locator('.st-key-col_replies button:has-text("Reply sent")').wait_for(
        state="visible", timeout=timeout_ms
    )
    _wait_spinners_gone(page, timeout_ms=timeout_ms)
    elapsed = round(time.perf_counter() - t0, 2)
    _inject_caption(page, caption)
    return elapsed


def _extract_insights_snapshot(page: Page) -> dict[str, Any]:
    """Read key UI insight values currently shown in col_insights and col_replies."""
    insights = page.locator(".st-key-col_insights")
    tiles = insights.locator(".bs-stat-tile")
    lang_val = ""
    conf_val = ""
    script_sub = ""
    for i in range(tiles.count()):
        lbl = tiles.nth(i).locator(".bs-stat-label").inner_text().strip().lower()
        val = tiles.nth(i).locator(".bs-stat-value").inner_text().strip()
        sub_loc = tiles.nth(i).locator(".bs-stat-sub")
        sub = sub_loc.inner_text().strip() if sub_loc.count() > 0 else ""
        if lbl == "language":
            lang_val = f"{val} ({sub})" if sub else val
        elif lbl == "confidence":
            conf_val = val
            script_sub = sub

    chips = [
        insights.locator(".bs-chip").nth(i).inner_text().strip()
        for i in range(insights.locator(".bs-chip").count())
    ]
    compare_blocks: dict[str, str] = {}
    blocks = insights.locator(".bs-compare-block")
    for i in range(blocks.count()):
        k = blocks.nth(i).locator(".bs-compare-label").inner_text().strip().lower()
        v = blocks.nth(i).locator(".bs-compare-text").inner_text().strip()
        compare_blocks[k] = v

    banner_loc = insights.locator(".bs-amber-banner")
    banner_text = banner_loc.inner_text().strip() if banner_loc.count() > 0 else ""

    return {
        "language_tile": lang_val,
        "confidence_tile": conf_val,
        "script_sublabel": script_sub,
        "chips": chips,
        "compare_blocks": compare_blocks,
        "banner_text": banner_text,
        "reply_cards": _read_reply_cards(page),
        "reply_in_active": _get_active_segment_text(page, "st-key-reply_language_widget"),
        "send_button_label": (
            page.locator('.st-key-col_replies button:has-text("Send in ")').first.inner_text().strip()
            if page.locator('.st-key-col_replies button:has-text("Send in ")').count() > 0
            else ""
        ),
        "pipeline_seconds": _read_total_pipeline_seconds(page),
    }


def _find_owner_translation(snapshot: dict[str, Any]) -> str:
    for label, text in snapshot["compare_blocks"].items():
        if label.startswith("owner translation"):
            return text
    return ""


def _read_streamlit_log_count(log_path: Path, pattern: str) -> int:
    if not log_path.exists():
        return 0
    content = log_path.read_text(encoding="utf-8", errors="replace")
    return len(re.findall(pattern, content))


def _run_chat_scenario(
    page: Page,
    step_id: str,
    title: str,
    message: str,
    shots_dir: Path,
    slow: bool,
    check_fn: Any,
) -> StepReport:
    """Run analyze + validate + send + screenshots for one conversation scenario."""
    analyze_cap = f"Step {step_id}: {title} — analyzing message"
    ui_sec = _click_analyze_and_wait(page, message, analyze_cap)
    _pause(slow)

    snap = _extract_insights_snapshot(page)
    health_errs = _check_page_health(page)
    if len(snap["reply_cards"]) != 3:
        health_errs.append(f"Expected 3 reply cards, found {len(snap['reply_cards'])}")

    _inject_caption(page, f"Step {step_id}: {title} — verified")
    shot_analyze = shots_dir / f"step_{step_id}_analyze.png"
    page.screenshot(path=str(shot_analyze), full_page=False)

    check_status, note, bug_src = check_fn(snap)
    if health_errs:
        check_status = "FAIL"
        note = " | ".join(health_errs + ([note] if note else []))
        bug_src = bug_src or "app"

    send_cap = f"Step {step_id}: {title} — sending in {snap['reply_in_active'] or 'target'}"
    send_sec = _click_send_and_wait(page, send_cap)
    _pause(slow, multiplier=0.7)

    send_errs = _check_page_health(page)
    shot_send = shots_dir / f"step_{step_id}_send.png"
    page.screenshot(path=str(shot_send), full_page=False)
    if send_errs:
        check_status = "FAIL"
        note = " | ".join(send_errs + ([note] if note else []))
        bug_src = bug_src or "app"

    print(
        f"Step {step_id} ({title}) -> {check_status} [analyze={ui_sec}s, send={send_sec}s]",
        flush=True,
    )
    return StepReport(
        step=step_id,
        scenario=title,
        status=check_status,
        ui_seconds=round(ui_sec + send_sec, 2),
        pipeline_seconds=snap["pipeline_seconds"],
        screenshot=str(shot_analyze if check_status != "PASS" else shot_send),
        details=f"Analyze={ui_sec}s, Send={send_sec}s. {note}",
        bug_source=bug_src,
    )


def _set_prevent_sleep(prevent: bool) -> None:
    """Keep Windows awake while automated browser+ML inference runs."""
    if os.name != "nt":
        return
    try:
        flags = 0x80000001 if prevent else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def run_demo_and_checks(slow: bool) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "demo_output" / ts
    shots_dir = out_dir / "screenshots"
    vid_tmp_dir = out_dir / "_video_tmp"
    shots_dir.mkdir(parents=True, exist_ok=True)
    vid_tmp_dir.mkdir(parents=True, exist_ok=True)
    st_log_path = out_dir / "streamlit_server.log"

    reports: list[StepReport] = []
    proc: subprocess.Popen[str] | None = None
    log_fh: Any | None = None

    _set_prevent_sleep(True)
    try:
        _configure_playwright_ffmpeg(vid_tmp_dir)
        print(f"Starting headless Streamlit on {STREAMLIT_URL}...", flush=True)
        proc, log_fh = _start_streamlit(st_log_path)
        print("Streamlit is healthy. Launching headless browser...", flush=True)

        with sync_playwright() as pw:
            browser = _launch_browser(pw)
            try:
                # 1. Unrecorded warm-up context so Lingua, NLLB-200, and Ollama are warmed up.
                warm_ctx: BrowserContext = browser.new_context(viewport=VIEWPORT)
                warm_page = warm_ctx.new_page()
                warm_page.goto(STREAMLIT_URL, wait_until="domcontentloaded", timeout=240_000)
                _wait_ready_app(warm_page)
                _click_analyze_and_wait(
                    warm_page,
                    "नमस्कार, तुम्ही कसे आहात?",
                    "Warm-up (unrecorded)",
                )
                warm_ctx.close()
                time.sleep(1.5)
                print("Unrecorded warm-up completed.", flush=True)

                # 2. Recorded E2E session (1536x864).
                rec_ctx: BrowserContext = browser.new_context(
                    viewport=VIEWPORT,
                    record_video_dir=str(vid_tmp_dir),
                    record_video_size=VIEWPORT,
                )
                page = rec_ctx.new_page()
                page.goto(STREAMLIT_URL, wait_until="domcontentloaded", timeout=120_000)
                _wait_ready_app(page)
                _inject_caption(page, "BhashaSetu Live E2E Demo Ready")
                _pause(slow, 0.5)

                # --- Step a) Marathi ---
                def check_a(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    if "Marathi" in s["language_tile"]:
                        return "PASS", f"Detected tile='{s['language_tile']}'", ""
                    return "FAIL", f"Expected Marathi, got '{s['language_tile']}'", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "a",
                        "Marathi inquiry",
                        "तुम्ही उद्या मीटिंगला येऊ शकाल का?",
                        shots_dir,
                        slow,
                        check_a,
                    )
                )

                # --- Step b) Hindi ---
                def check_b(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    if "Hindi" in s["language_tile"]:
                        return "PASS", f"Detected tile='{s['language_tile']}'", ""
                    return "FAIL", f"Expected Hindi, got '{s['language_tile']}'", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "b",
                        "Hindi inquiry",
                        "क्या आप मुझे अपना पता भेज सकते हैं?",
                        shots_dir,
                        slow,
                        check_b,
                    )
                )

                # --- Step c) English ---
                def check_c(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    if "English" in s["language_tile"]:
                        return "PASS", f"Detected tile='{s['language_tile']}'", ""
                    return "FAIL", f"Expected English, got '{s['language_tile']}'", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "c",
                        "English inquiry",
                        "Can we reschedule our call to Friday?",
                        shots_dir,
                        slow,
                        check_c,
                    )
                )

                # --- Step d) Mixed English + Marathi ---
                def check_d(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    is_mixed_ui = "Mixed" in s["language_tile"]
                    send_mr = "Send in Marathi" in s["send_button_label"]
                    if is_mixed_ui and send_mr:
                        return (
                            "PASS",
                            f"Tile='{s['language_tile']}', ReplyIn='{s['reply_in_active']}', Send='{s['send_button_label']}'",
                            "",
                        )
                    return (
                        "FAIL",
                        f"Expected Mixed + Marathi default; got tile='{s['language_tile']}', send='{s['send_button_label']}'",
                        "app",
                    )

                reports.append(
                    _run_chat_scenario(
                        page,
                        "d",
                        "Mixed EN+MR",
                        "Hi, मला उद्या भेटायचं आहे. Are you free in the evening?",
                        shots_dir,
                        slow,
                        check_d,
                    )
                )

                # --- Step e) Numbers/dates/currency/phone preservation ---
                def check_e(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    owner_trans = _find_owner_translation(s)
                    required = ["18/12/2026", "4:30 PM", "₹1,500", "+91-98220-12345"]
                    missing = [tok for tok in required if tok not in owner_trans]
                    if not missing:
                        return "PASS", f"All 4 entities preserved in: {owner_trans}", ""
                    return (
                        "FAIL",
                        f"Missing {missing} in owner translation: {owner_trans!r}",
                        "app",
                    )

                reports.append(
                    _run_chat_scenario(
                        page,
                        "e",
                        "Marathi numbers & phone preservation",
                        "दिनांक 18/12/2026 रोजी दुपारी 4:30 PM वाजता ₹1,500 पेमेंट आणि +91-98220-12345 नंबरवर संपर्क साधा.",
                        shots_dir,
                        slow,
                        check_e,
                    )
                )

                # --- Step f) Romanized Hindi ---
                def check_f(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    q_chips = [c for c in s["chips"] if c.startswith("Translation confidence:")]
                    has_approx = any("Approximate" in c for c in q_chips)
                    has_high = any("High" in c for c in q_chips)
                    if has_approx and not has_high:
                        return "PASS", f"Quality chip={q_chips}, translation={_find_owner_translation(s)!r}", ""
                    return "FAIL", f"Expected Approximate without High; chips={q_chips}", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "f",
                        "Romanized Hindi",
                        "kal meeting hai, tum aa sakte ho kya",
                        shots_dir,
                        slow,
                        check_f,
                    )
                )

                # --- Step g) Romanized Marathi ---
                def check_g(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    q_chips = [c for c in s["chips"] if c.startswith("Translation confidence:")]
                    has_approx = any("Approximate" in c for c in q_chips)
                    has_high = any("High" in c for c in q_chips)
                    if has_approx and not has_high:
                        return "PASS", f"Quality chip={q_chips}, translation={_find_owner_translation(s)!r}", ""
                    return "FAIL", f"Expected Approximate without High; chips={q_chips}", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "g",
                        "Romanized Marathi",
                        "mala udya sutti ghyaychi aahe",
                        shots_dir,
                        slow,
                        check_g,
                    )
                )

                # --- Step h) Acknowledgement fast path ---
                def check_h(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    intent_ok = any("Intent: acknowledgement" in c for c in s["chips"])
                    ack_reply_ok = any("noted" in card.lower() for card in s["reply_cards"])
                    send_en = "Send in English" in s["send_button_label"]
                    if intent_ok and ack_reply_ok and send_en:
                        return "PASS", "Intent=acknowledgement, English reply, Noted draft", ""
                    return (
                        "FAIL",
                        f"Ack check failed (intent={intent_ok}, ack_reply={ack_reply_ok}, send_en={send_en})",
                        "app",
                    )

                reports.append(
                    _run_chat_scenario(
                        page,
                        "h",
                        "Acknowledgement fast path",
                        "haan, ok, thanks",
                        shots_dir,
                        slow,
                        check_h,
                    )
                )

                # --- Step i) Hindi help request (leaves active output for Step j!) ---
                def check_i(s: dict[str, Any]) -> tuple[StatusType, str, str]:
                    lang_ok = "Hindi" in s["language_tile"]
                    if lang_ok:
                        return "PASS", f"Detected Hindi; chips={s['chips']}", ""
                    return "FAIL", f"Expected Hindi, got '{s['language_tile']}'", "app"

                reports.append(
                    _run_chat_scenario(
                        page,
                        "i",
                        "Hindi help request",
                        "मुझे आपकी मदद चाहिए, मेरा लैपटॉप चालू नहीं हो रहा।",
                        shots_dir,
                        slow,
                        check_i,
                    )
                )

                # --- Step j) Live sidebar Owner language switch EN -> हिंदी -> EN without LLM rerun ---
                _inject_caption(page, "Step j: Switching Owner language English -> हिंदी -> English")
                en_cards_before = _read_reply_cards(page)
                llm_bar_before = _read_stage_llm_text(page)
                chat_calls_before = _read_streamlit_log_count(
                    st_log_path, r"HTTP Request: POST http://localhost:11434/api/chat"
                )

                t_switch = time.perf_counter()
                page.locator('[data-testid="stSidebar"] .st-key-owner_language_widget button:has-text("हिंदी")').click()
                page.wait_for_function(
                    """() => {
                        const cards = Array.from(document.querySelectorAll('.st-key-col_replies .bs-reply-body'));
                        return cards.length === 3 && cards.some(c => /[\u0900-\u097F]/.test(c.innerText));
                    }""",
                    timeout=90_000,
                )
                _wait_spinners_gone(page)
                switch_hi_sec = round(time.perf_counter() - t_switch, 2)
                _inject_caption(page, "Step j: Switched to हिंदी — verifying Devanagari cards & LLM unchanged")
                _pause(slow)
                shot_j_hi = shots_dir / "step_j_switch_hi.png"
                page.screenshot(path=str(shot_j_hi), full_page=False)

                hi_cards = _read_reply_cards(page)
                llm_bar_hi = _read_stage_llm_text(page)

                t_back = time.perf_counter()
                page.locator('[data-testid="stSidebar"] .st-key-owner_language_widget button:has-text("English")').click()
                page.wait_for_function(
                    """() => {
                        const cards = Array.from(document.querySelectorAll('.st-key-col_replies .bs-reply-body'));
                        return cards.length === 3 && cards.every(c => !/[\u0900-\u097F]/.test(c.innerText));
                    }""",
                    timeout=60_000,
                )
                _wait_spinners_gone(page)
                switch_en_sec = round(time.perf_counter() - t_back, 2)
                _inject_caption(page, "Step j: Restored Owner language to English")
                _pause(slow)
                shot_j_en = shots_dir / "step_j_switch_en.png"
                page.screenshot(path=str(shot_j_en), full_page=False)

                en_cards_after = _read_reply_cards(page)
                llm_bar_en = _read_stage_llm_text(page)
                chat_calls_after = _read_streamlit_log_count(
                    st_log_path, r"HTTP Request: POST http://localhost:11434/api/chat"
                )
                j_errs = _check_page_health(page)
                has_deva_in_hi = any(re.search(r"[\u0900-\u097F]", c) for c in hi_cards)
                llm_unchanged = (
                    llm_bar_before == llm_bar_hi == llm_bar_en
                    and chat_calls_after == chat_calls_before
                )
                j_status: StatusType = (
                    "PASS" if (not j_errs and has_deva_in_hi and llm_unchanged and en_cards_after) else "FAIL"
                )
                reports.append(
                    StepReport(
                        step="j",
                        scenario="Live owner language switch EN -> HI -> EN",
                        status=j_status,
                        ui_seconds=round(switch_hi_sec + switch_en_sec, 2),
                        pipeline_seconds=None,
                        screenshot=str(shot_j_hi),
                        details=(
                            f"EN->HI={switch_hi_sec}s, HI->EN={switch_en_sec}s. "
                            f"LLM bar before/hi/en=({llm_bar_before!r}/{llm_bar_hi!r}/{llm_bar_en!r}), "
                            f"new /api/chat calls={chat_calls_after - chat_calls_before}, "
                            f"sample HI card={hi_cards[1][:45]!r}"
                        ),
                        bug_source="app" if j_status != "PASS" else "",
                    )
                )

                # --- Step k) Translate tab EN -> HI with time & phone, no Ollama ---
                _inject_caption(page, "Step k: Translate tab EN -> हिंदी (time + phone preserved, no Ollama)")
                page.locator('[role="tab"]:has-text("Translate")').click()
                translate_box = page.locator(".st-key-translate_input_text textarea")
                translate_box.wait_for(state="visible", timeout=30_000)

                sample_k = "Please send me the report by 5:30 PM tomorrow. Call me on +91-98220-12345."
                translate_box.fill(sample_k)
                page.locator('.st-key-translate_target_lang_widget button:has-text("हिंदी")').click()
                chat_k_before = _read_streamlit_log_count(
                    st_log_path, r"HTTP Request: POST http://localhost:11434/api/chat"
                )
                t_k = time.perf_counter()
                page.locator('.st-key-run_direct_translate button:has-text("Translate")').click()
                page.wait_for_function(
                    """() => {
                        const spinners = document.querySelectorAll('[data-testid="stSpinner"]').length;
                        const box = document.querySelector('.st-key-translate_right_card .bs-compare-text');
                        return spinners === 0 && Boolean(box) && box.innerText.trim().length > 0;
                    }""",
                    timeout=90_000,
                )
                k_ui_sec = round(time.perf_counter() - t_k, 2)
                _inject_caption(page, "Step k: Direct Hindi translation complete")
                _pause(slow)

                # Prefer main translated box (last .bs-compare-text inside translate_right_card).
                k_texts = page.locator(".st-key-translate_right_card .bs-compare-text")
                k_out = k_texts.last.inner_text().strip() if k_texts.count() > 0 else ""
                k_chips = [
                    page.locator(".st-key-translate_right_card .bs-chip").nth(i).inner_text().strip()
                    for i in range(page.locator(".st-key-translate_right_card .bs-chip").count())
                ]
                chat_k_after = _read_streamlit_log_count(
                    st_log_path, r"HTTP Request: POST http://localhost:11434/api/chat"
                )
                k_errs = _check_page_health(page)
                time_ok = "5:30" in k_out
                phone_ok = "+91-98220-12345" in k_out
                no_ollama = chat_k_after == chat_k_before
                k_status: StatusType = (
                    "PASS" if (not k_errs and time_ok and phone_ok and no_ollama) else "FAIL"
                )
                shot_k = shots_dir / "step_k_translate_tab.png"
                page.screenshot(path=str(shot_k), full_page=False)
                reports.append(
                    StepReport(
                        step="k",
                        scenario="Translate tab EN -> HI (time + phone, offline)",
                        status=k_status,
                        ui_seconds=k_ui_sec,
                        pipeline_seconds=None,
                        screenshot=str(shot_k),
                        details=(
                            f"Output={k_out!r}; time_ok={time_ok}, phone_ok={phone_ok}, "
                            f"new /api/chat calls={chat_k_after - chat_k_before}, chips={k_chips}"
                        ),
                        bug_source="app" if k_status != "PASS" else "",
                    )
                )

                # --- Step l) Sidebar History reload ---
                _inject_caption(page, "Step l: Opening Sidebar History & reloading an earlier entry")
                page.locator('[role="tab"]:has-text("Conversation & Replies")').click()
                page.locator(".st-key-customer_input_box textarea").wait_for(state="visible", timeout=30_000)

                hist_summary = page.locator('[data-testid="stSidebar"] [data-testid="stExpander"] summary:has-text("History")')
                hist_summary.wait_for(state="visible", timeout=20_000)
                hist_details = page.locator('[data-testid="stSidebar"] [data-testid="stExpander"]').filter(has_text="History")
                # Check <details open> attribute cleanly in Streamlit 1.68 DOM.
                if hist_details.locator("details").get_attribute("open") is None:
                    hist_summary.scroll_into_view_if_needed()
                    hist_summary.click()

                hist_btns = hist_details.locator('button:has-text("·")')
                hist_btns.first.wait_for(state="visible", timeout=15_000)
                hist_count = hist_btns.count()
                t_l = time.perf_counter()
                # Pick an earlier non-latest entry clearly different from step i (index 2 if >=3 else 1).
                pick_idx = min(hist_count - 1, 2) if hist_count > 1 else 0
                target_hist_btn = hist_btns.nth(pick_idx)
                target_hist_btn.scroll_into_view_if_needed()
                picked_label = target_hist_btn.inner_text().strip()
                target_hist_btn.click()
                _wait_spinners_gone(page)
                page.wait_for_function(
                    """() => {
                        const cards = document.querySelectorAll('.st-key-col_replies .bs-reply-body').length;
                        const ins = document.querySelector('.st-key-col_insights');
                        const notLaptop = Boolean(ins) && !ins.innerText.includes('लैपटॉप चालू नहीं हो रहा');
                        return cards === 3 && notLaptop;
                    }""",
                    timeout=30_000,
                )
                l_ui_sec = round(time.perf_counter() - t_l, 2)
                _inject_caption(page, "Step l: Reloaded historical conversation cleanly")
                _pause(slow)

                l_snap = _extract_insights_snapshot(page)
                l_errs = _check_page_health(page)
                l_status: StatusType = (
                    "PASS"
                    if (not l_errs and hist_count >= 1 and len(l_snap["reply_cards"]) == 3)
                    else "FAIL"
                )
                shot_l = shots_dir / "step_l_history_reload.png"
                page.screenshot(path=str(shot_l), full_page=False)
                reports.append(
                    StepReport(
                        step="l",
                        scenario="Sidebar History reopen",
                        status=l_status,
                        ui_seconds=l_ui_sec,
                        pipeline_seconds=l_snap["pipeline_seconds"],
                        screenshot=str(shot_l),
                        details=(
                            f"History entries visible={hist_count}; reopened={picked_label!r}; "
                            f"restored tile={l_snap['language_tile']!r}"
                        ),
                        bug_source="app" if l_status != "PASS" else "",
                    )
                )

                rec_ctx.close()
                print("Recorded Playwright context closed cleanly.", flush=True)
            finally:
                browser.close()
    finally:
        print("Stopping headless Streamlit server...", flush=True)
        _stop_streamlit(proc, log_fh)
        _set_prevent_sleep(False)

    # Finalize demo.webm and demo.mp4 (if ffmpeg on PATH).
    webm_files = list(vid_tmp_dir.glob("*.webm"))
    webm_dest = out_dir / "demo.webm"
    mp4_dest: Path | None = None
    if webm_files:
        shutil.move(str(webm_files[0]), str(webm_dest))
    shutil.rmtree(vid_tmp_dir, ignore_errors=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and webm_dest.exists():
        mp4_candidate = out_dir / "demo.mp4"
        conv = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(webm_dest),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_candidate),
            ],
            capture_output=True,
            text=True,
        )
        if conv.returncode == 0 and mp4_candidate.exists():
            mp4_dest = mp4_candidate

    # With Streamlit stopped, run pytest and evaluate.py --skip-llm.
    print("Running pytest...", flush=True)
    pytest_res = subprocess.run(
        [str(VENV_PYTHON), "-m", "pytest", "-v"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    pytest_summary = next(
        (
            line.strip()
            for line in reversed(pytest_res.stdout.splitlines())
            if "passed" in line or "failed" in line or "error" in line
        ),
        f"exit={pytest_res.returncode}",
    )

    print("Running evaluate.py --skip-llm...", flush=True)
    eval_res = subprocess.run(
        [str(VENV_PYTHON), str(PROJECT_ROOT / "evaluate.py"), "--skip-llm"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    eval_report_json = PROJECT_ROOT / "results" / "report.json"
    eval_data: dict[str, Any] = {}
    if eval_res.returncode == 0 and eval_report_json.exists():
        eval_data = json.loads(eval_report_json.read_text(encoding="utf-8"))

    # Write report.json and report.md
    report_payload = {
        "generated_at": datetime.now().isoformat(),
        "slow_mode": slow,
        "video_webm": str(webm_dest) if webm_dest.exists() else None,
        "video_mp4": str(mp4_dest) if mp4_dest else None,
        "steps": [asdict(r) for r in reports],
        "pytest": {
            "returncode": pytest_res.returncode,
            "summary": pytest_summary,
        },
        "evaluate_skip_llm": {
            "returncode": eval_res.returncode,
            "detection": eval_data.get("detection"),
            "translation_deva_to_en": eval_data.get("translation"),
            "latency_ms": eval_data.get("latency_ms"),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        f"# BhashaSetu E2E Demo & Verification Report ({ts})",
        "",
        f"- **Slow Pacing:** `{slow}`",
        f"- **Demo WebM:** `{webm_dest}`" if webm_dest.exists() else "- **Demo WebM:** missing",
        f"- **Demo MP4:** `{mp4_dest}`" if mp4_dest else "- **Demo MP4:** not generated",
        "",
        "## Scenario Results",
        "",
        "| Step | Scenario | Status | UI (s) | Pipeline (s) | Screenshot | Notes |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for r in reports:
        pipe_str = f"{r.pipeline_seconds:.2f}" if r.pipeline_seconds is not None else "—"
        shot_name = Path(r.screenshot).name
        clean_notes = r.details.replace("|", "\\|").replace("\n", " ")
        md_lines.append(
            f"| {r.step} | {r.scenario} | **{r.status}** | {r.ui_seconds:.2f} | {pipe_str} | "
            f"[{shot_name}]({r.screenshot}) | {clean_notes} |"
        )

    failures_or_warns = [r for r in reports if r.status != "PASS"]
    md_lines.extend(["", "## Warnings & Failures", ""])
    if not failures_or_warns:
        md_lines.append("None — all 12 scenarios passed.")
    else:
        for item in failures_or_warns:
            md_lines.append(
                f"- **Step {item.step} ({item.scenario}) — {item.status}** "
                f"[source: `{item.bug_source or 'unknown'}`]: {item.details} "
                f"(Screenshot: `{item.screenshot}`)"
            )

    md_lines.extend(
        [
            "",
            "## Automated Checks (App Stopped)",
            "",
            f"- **pytest:** `{pytest_summary}` (exit code `{pytest_res.returncode}`)",
        ]
    )
    if eval_data:
        det = eval_data.get("detection", {})
        trans = eval_data.get("translation", {})
        lat = eval_data.get("latency_ms", {})
        det_lat = lat.get("detect", {})
        trans_lat = lat.get("translate", {})
        md_lines.extend(
            [
                f"- **evaluate.py --skip-llm:** exit code `{eval_res.returncode}`",
                f"  - Detection overall: **{det.get('correct')}/{det.get('total')} ({det.get('accuracy', 0):.1%})**",
                f"  - Translation Deva->EN: `chrF={trans.get('chrf')}`, `BLEU={trans.get('bleu')}`",
                f"  - Latency `detect`: mean `{det_lat.get('mean_ms')} ms`, p50 `{det_lat.get('p50_ms')} ms`, p95 `{det_lat.get('p95_ms')} ms`",
                f"  - Latency `translate`: mean `{trans_lat.get('mean_ms')} ms`, p50 `{trans_lat.get('p50_ms')} ms`, p95 `{trans_lat.get('p95_ms')} ms`",
            ]
        )
    else:
        md_lines.append(f"- **evaluate.py --skip-llm:** exit code `{eval_res.returncode}`")

    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"E2E demo report written to {out_dir}", flush=True)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BhashaSetu Playwright E2E demo.")
    parser.add_argument(
        "--slow",
        action="store_true",
        help="Add ~2.5s pauses at each step for easy video viewing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = run_demo_and_checks(slow=args.slow)
    print(f"DONE: {output_dir}")
