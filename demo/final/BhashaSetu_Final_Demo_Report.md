# BhashaSetu — Final Demo Production Report

- **Date:** `2026-12-04`
- **Deliverable Folder:** `c:\Users\aneka\Desktop\BhashaSetu\demo\final\`
- **Target Video:** Demo video is available separately; it is not included in this repository.
- **Narration Script:** [Narration Script](BhashaSetu_Final_Narration_Hinglish.txt)
- **Live Browser E2E Log:** Raw Playwright E2E JSON is excluded from this repository.

---

## 1. Technical Media & Audio Verification (`ffprobe` + `ffmpeg volumedetect`)

| Property | Measured Value |
| :--- | :--- |
| **Container & File Size** | MP4 (`mov,mp4,m4a,3gp,3g2,mj2`, `+faststart`), `36,169,576` bytes (~34.49 MiB) |
| **Total Duration** | **`697.90 s` (`11.63 minutes`)** — cleanly within 8–12 minute window |
| **Video Stream (`#0`)** | `h264` High Profile (`avc1`, `yuv420p`), `1920x1080`, progressive, `30/1` (`r_frame_rate`), `20,935` frames, `697.87 s`, `223,662 bps` |
| **Audio Stream (`#1`)** | `aac` LC (`mp4a`, `fltp`), `48000 Hz`, `2 channels (stereo)`, `697.90 s`, `182,139 bps` |
| **Narration Voice & Language** | Conversational professional **Hinglish** (Hindi + English mix) synthesized cleanly via `edge-tts` (`hi-IN-SwaraNeural`), normalized (`loudnorm I=-16:TP=-1.5:LRA=11`) |
| **Audibility & Silence Verification** | `mean_volume: -19.6 dB`, `max_volume: -4.3 dB`, zero `silencedetect` (`-45 dB`, `>= 3.0 s`) dead gaps |

---

## 2. Synchronized Scene Breakdown & Visual Screenshots

All live UI scenes were recorded directly from the running headless Streamlit + Microsoft Edge application (`NLLB-200` + `Ollama qwen2.5:3b` active) and paired 1:1 with the synchronized Hinglish audio narration. Representative verification frames extracted directly from the rendered MP4 sit in `demo/final/screenshots/`:

| Scene | Duration (s) | Focus & Demonstrated Features | Screenshot(s) |
| :--- | ---: | :--- | :--- |
| **Scene 1 — Intro & "Koi Bhi Use Kar Paye"** | `58.67` | General-purpose assistant overview for students, friends, families, professionals & small businesses; 100% offline & zero paid APIs | `screenshots/scene_01_intro.png` |
| **Scene 2 — Technical Architecture** | `80.07` | Two-part architecture walkthrough: Streamlit, Hybrid `Lingua` + rules, Entity Masking/Recovery, CPU `NLLB-200`, `Ollama Qwen2.5:3b`, RAG (`My notes`), `SQLite` | `screenshots/scene_02a_arch_stage1.png`, `screenshots/scene_02_arch.png` |
| **Scene 3 — General-Purpose UI Tour** | `62.07` | Live tour of `"My settings"`, `"I read messages in"`, blank `"My signature (optional)"`, blank `"My notes"`, `"Incoming message"`, `"Sender's language"`, and general sample buttons | `screenshots/scene_03_general_ui.png` |
| **Scene 4 — Live Marathi Meetup, Tone Sync & Stale-Draft Fix** | `86.44` | AI insights (`Intent: meeting_request`), `Use Formal` click, sidebar `Default reply tone → Short` instant draft sync, manual edit preserved across `Reply in` toggle, & locked `Reply sent` in Marathi | `screenshots/scene_04_marathi_tones_stale_fix.png` |
| **Scene 5 — Hindi Flow, Live Switching & `My notes`** | `72.10` | Clean draft reset on new Hindi inquiry, dynamic `"I read messages in"` switch (`EN → हिंदी → मराठी`) without re-running Ollama, & general study-group grounding in `"My notes"` | `screenshots/scene_05_hindi_lang_switch_notes.png` |
| **Scene 6 — Mixed Code-Switching & Entity Recovery** | `81.60` | Sentence-level `"Mixed: Marathi + English"` translation + dense entity verification preserving `#ORD-4052`, `INV-2026-089`, `18/12/2026`, `4:45 PM`, `₹1,250`, `+91-98220-54321` | `screenshots/scene_06a_mixed_sentence.png`, `screenshots/scene_06_mixed_entities.png` |
| **Scene 7 — Romanized Limitations & Safe Abstention** | `68.11` | Clear Romanized `"tumhi kasa aahat?"` (`Approximate Medium`) vs ambiguous `"mala udya sutti ghyaychi aahe"` triggering `Approximate (Low)`, amber Devanagari rephrase prompt & fresh draft replacement | `screenshots/scene_07_romanized_honest.png` |
| **Scene 8 — Direct Offline `Translate` Tab** | `55.17` | Standalone translation without Ollama: `हिंदी→मराठी`, `मराठी→हिंदी`, `English→मराठी` (`6 PM` preserved!), and `मराठी→मराठी` instant `0.00 s` bypass | `screenshots/scene_08_translate_tab.png` |
| **Scene 9 — SQLite `History` Reload** | `45.72` | Unsent draft text overwritten cleanly upon clicking a previously `Sent` sidebar `History` entry, restoring bubbles, insights & send lock | `screenshots/scene_09_history_reload.png` |
| **Scene 10 — Honest Benchmarks & Known Limits** | `87.93` | Verified post-fix metrics (`61/61` pytest, `40/40` detect, `54.59 chrF / 34.42 BLEU`, `12/15` intent, `0` missing 6-dir entities) + transparent discussion of remaining edge limits | `screenshots/scene_10a_metrics_slide.png`, `screenshots/scene_10_results_summary.png` |

---

## 3. Cleanliness & Non-Invasive Recording Checks
- `data/chat.db` was backed up cleanly before Playwright recording and restored identically afterward so live demo conversations did not pollute existing project data.
- Temporary `streamlit` and `ollama serve` processes spawned during recording were cleanly terminated upon completion.
