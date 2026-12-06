# BhashaSetu — Final Verification & Test Report (General-Purpose Release)

- **Date:** `2026-12-04`
- **Deliverable Folder:** `c:\Users\aneka\Desktop\BhashaSetu\demo\final\`
- **Target Goal:** General-purpose AI Multilingual Communication Assistant (**"Koi bhi use kar paye"**) across Marathi, Hindi, and English — 100% local & offline without paid APIs.

---

## 1. Executive Test Summary

| Check Suite | Status | Latest Measured Result | Notes / Remaining Gaps |
| :--- | :--- | :--- | :--- |
| Automated unit & AppTest suite (`pytest -v`) | **PASS (61/61)** | `61 passed` (0 failed, 0 skipped; ran in `12.43 s` after all app/test changes) | Covers detection, RAG, LLM JSON/signatures, masking/entity recovery, SQLite DB, evaluate CLI, & stale-draft `AppTest` regressions |
| Language detection (`evaluate.py`, `n=40`) | **PASS (40/40)** | **100.0%** (`mr`: 20/20, `hi`: 14/14, `en`: 6/6; Devanagari 24/24, Romanized 16/16) | Mean latency `4.21 ms` (`p95 = 14.43 ms`) |
| Devanagari → EN translation (`evaluate.py`, `n=24`) | **PASS (Improved Baseline)** | **`chrF = 54.59`**, **`BLEU = 34.42`** (`mr`: `53.34 / 32.27`, `hi`: `56.30 / 37.38`) | Up from `54.53 / 34.27` after Devanagari numeral normalization (`३ → 3`) |
| LLM intent classification (`evaluate.py`, `n=15`) | **PASS / HONEST BASELINE (12/15)** | **80.0%** on `qwen2.5:3b` (up from `73.3%` pre-fix) | Remaining 3 edge mismatches (`#2`, `#9`, `#13`) documented in Section 4 |
| Live 6-direction translation & entity fixes (`post_fix_suite.json`) | **PASS (6/6 directions, 0 dropped entities)** | `EN↔HI`, `EN↔MR`, `HI↔MR` all succeeded with `missing_entities: []`; `3/3` same-language skips | Both `#ORD-4052 (INV-2026-089)` and `"Please send the notes before 6 PM."` (`6 PM` in `EN→MR`) now preserve 100% of tokens |
| Empty default signature & general-purpose wording | **PASS** | `owner_name=""` returns clean replies with `has_owner_suffix: false` | Removed forced `"— Owner"` fallback & `"Aarav Deshmukh"` default |
| Live Playwright E2E UI verification (`playwright_e2e_report.json`) | **PASS (7/7 UI scenarios)** | All 7 interactive browser E2E groups passed in headless MS Edge | Covers `"My settings"`, tone sync, stale-draft fixes, manual edit preservation, `My notes`, entities, Romanized abstention, `Translate` tab & `History` reload |
| Final Hinglish Demo Video (`BhashaSetu_Final_Demo.mp4`) | **PASS** | `697.90 s` (`11.63 min`), `1920x1080`, `30 fps`, H.264 + AAC stereo `48 kHz` (`-19.6 dB`) | Zero silent gaps `>= 3.0 s`; 13 extracted frames visually verified |

---

## 2. Key Changes & Bug Fixes Verified

1. **General-Purpose UI & Empty Defaults (`config.py`, `app.py`, `ui/components.py`, `core/llm.py`, `README.md`):**
   - Replaced business/owner terminology across visible controls: **"My settings"**, **"I read messages in"**, **"Incoming message"**, **"Sender's language"**, **"My notes"**, **"My signature (optional)"**, and **"Translated for you"**.
   - Emptied `DEFAULT_OWNER_NAME = ""` and updated `append_owner_signature` so blank signatures never append `"— Owner"`.
   - Updated quick samples (`Meetup`, `Laptop help`, `Reschedule`, `Mixed`, `Thanks`, `Romanized`) and documentation for students, friends, families, professionals, and small businesses.
2. **Stale Reply Draft Bug Fix (`app.py`):**
   - Replaced mutable direct widget-key assignment with a versioned editor state (`draft_revision`, `draft_base_text`, `draft_is_custom`, `_set_programmatic_draft`, `_sync_manual_draft_from_widget`, and `_on_preferred_tone_change`).
   - Verified in both `AppTest` and live Playwright that every **new analysis**, **sidebar tone change** (`Formal`/`Friendly`/`Short`), **card button click** (`Use <Tone>`), **History reload**, and **unclear Romanized fallback** updates the Edit box immediately with zero leakage — while manual custom edits stay preserved when toggling **"Reply in"** or switching **"I read messages in"**.
3. **Translation & Entity Preservation Fixes (`core/text_prep.py`, `core/translate.py`):**
   - Fixed `<time>` regex so `"6 PM."` no longer captures the trailing sentence period into the placeholder (`{0: '6 PM'}` instead of `{0: '6 PM.'}`).
   - Normalized Devanagari numerals (`०–९` → `0–9`) when `target_lang == "en"`, fixing Row `#4` (`"३"` → `"3"`) and raising `evaluate.py` intent accuracy from `11/15` to `12/15`.
   - Added missing-placeholder detection (`find_missing_token_ids`), `num_beams=5` automatic retry, and anchor-based missing-entity recovery (`recover_missing_tokens`), recovering `(INV-2026-089)` alongside `#ORD-4052` cleanly in `MR→EN`.

---

## 3. Automated Test Suite (`pytest`)

- **Latest Full Code Run:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **`61 passed in 12.43s`** (`0 failed`, `0 skipped`)
- **Modules Covered:**
  - `tests/test_app_smoke.py` (general-purpose UI labels, empty signature/notes, stale draft across new message/tone switch/Romanized/History reload, manual edit preservation across `Reply in`, send lock, offline `Translate` tab)
  - `tests/test_db.py` (3 tests: SQLite schema, ordering, parameterized queries)
  - `tests/test_detect.py` (10 tests: Devanagari + Romanized `mr/hi/en`)
  - `tests/test_evaluate.py` (3 tests: CSV stratification & offline harness)
  - `tests/test_llm.py` (13 tests: JSON validation, retry, fallback, empty & custom signatures, Devanagari purity)
  - `tests/test_pipeline.py` (18 tests: mixed segments, ack fast-path, Romanized guards & abstention, Marathi/Hindi post-edit, SQLite persistence)
  - `tests/test_rag.py` (5 tests: optional `My notes` retrieval & stemming)
  - `tests/test_text_prep.py` (8 tests: masking, 450+ word chunking, `"6 PM."` period preservation, Devanagari digit normalization, missing-entity recovery)

---

## 4. `evaluate.py` Post-Fix Results & Remaining Mismatches

Source artifact: [Evaluation source report](../../results/report.md) (`2026-12-04T12:35:37+00:00`, `n=40` rows, `qwen2.5:3b`).

- **Detection Accuracy:** **40/40 (100.0%)** (`hi`: 14/14, `mr`: 20/20, `en`: 6/6; Devanagari 24/24, Romanized 16/16; mean `4.21 ms`)
- **Devanagari → English (`n=24`, `sacrebleu`):** **`chrF = 54.59`**, **`BLEU = 34.42`** (`mr`: `53.34 chrF / 32.27 BLEU`; `hi`: `56.30 chrF / 37.38 BLEU`; mean `translate = 9,960.55 ms`, `p95 = 18,876.12 ms`)
- **LLM Intent Accuracy (`n=15` stratified):** **12/15 (80.0%)** (`llm mean = 14,680.38 ms`, `total mean = 24,211.10 ms`)
  - `thanks`: 3/3 (100.0%), `general_inquiry`: 2/2 (100.0%), `meeting_request`: 2/2 (100.0%), `help_request`: 2/2 (100.0%), `complaint`: 1/2 (50.0%), `acknowledgement`: 1/2 (50.0%), `greeting`: 1/2 (50.0%).
- **Remaining 3 Intent Mismatches:**
  1. **Row `#2` (`mr/devanagari`, true `greeting` → predicted `general_inquiry`):** Pivot `"Good morning. Are you all right?"` ends as a literal question, pulling 3B classification toward `general_inquiry`.
  2. **Row `#9` (`mr/devanagari`, true `complaint` → predicted `help_request`):** Pivot `"The file from yesterday hasn't been sent yet, so our work is stuck."` states a calm blockage without strong complaint markers.
  3. **Row `#13` (`mr/devanagari`, true `acknowledgement` → predicted `meeting_request`):** Pivot `"Yes, it will work."` (from `"होय, नक्की चालेल."`) lacks prior turn context during single-row benchmark scoring.

---

## 5. Live 6-Direction Translation, Romanized & Playwright E2E Verification

### A. Real-Model 6-Direction & Romanized Check (`post_fix_suite.json`, `2026-12-04 18:19:32`)
- **`en→hi`:** `"Can we reschedule our study session to 5 PM tomorrow?"` → `"क्या हम अपने अध्ययन सत्र को कल 5 PM के लिए फिर से निर्धारित कर सकते हैं?"` (`High`, `chrF 84.34`, `0` missing entities)
- **`en→mr`:** `"Please send the notes before 6 PM."` → **`"कृपया 6 PM पूर्वी नोट्स पाठवा."`** (`High`, `chrF 79.75`, `0` missing entities — `"6 PM"` preserved)
- **`hi→en`:** `"क्या हम कल दोपहर तीन बजे प्रोजेक्ट पर बात कर सकते हैं?"` → `"Can we talk about the project tomorrow at 3:00 pm?"` (`Medium`, `chrF 43.05`, `0` missing entities)
- **`hi→mr`:** `"कृपया यह अपडेट शाम 6 बजे से पहले भेज दें।"` → `"कृपया हा अपडेट संध्याकाळी 6 पूर्वी पाठवा."` (`High`, `chrF 69.13`, `0` missing entities)
- **`mr→en`:** `"Priya Nair यांचा #ORD-4052 (INV-2026-089) दि. 18/12/2026 रोजी 4:45 PM ⏰ तयार होईल; दर ₹1,250, फोन +91-98220-54321."` → `"The Priya Nair is the #ORD-4052 (INV-2026-089). 4:45 PM ⏰ will be produced on 18/12/2026; price ₹1,250, phone +91-98220-54321."` (`High`, `chrF 63.67`, **`0` missing entities**)
- **`mr→hi`:** `"तुम्ही उद्या सकाळी अकरा वाजता भेटू शकाल का?"` → `"क्या आप कल सुबह 11 बजे मिल सकते हैं?"` (`Medium`, `chrF 37.38`, `0` missing entities)
- **Same-language skips:** `en`, `hi`, `mr` all `skipped=True`, `exact_unchanged=True` (`19.25 ms`, `2.3 ms`, `0.74 ms`).
- **Romanized Marathi safety:** `"tumhi kasa aahat?"` → `"How are you?"` (`Approximate Medium`); `"mala udya sutti ghyaychi aahe"` → `needs_clarification=True`, `confidence=Low`, asks for Devanagari Marathi or clear English instead of guessing.
*(Extended Romanized benchmark baseline from prior run `phase3_4_raw.json`: 40/40 detected accurately across 20 Hindi + 20 Marathi cases, with conservative abstention active on 12/20 unclear Marathi phrases.)*

### B. Live Headless Edge Playwright E2E (raw JSON excluded from repository, `2026-12-04 18:42:42`)
All **7/7 live browser scenarios** asserted cleanly on the running Streamlit app:
1. `general_purpose_ui_labels_and_empty_defaults`: Verified `"My settings"`, `"I read messages in"`, `"My signature (optional)" == ""`, `"My notes" == ""`, `"Incoming message"`, `"Sender's language"`.
2. `tone_sync_manual_edit_preservation_and_send`: `Use Formal` → `Short` sidebar switch updated Edit box immediately; manual `"Confirmed for 5 PM!"` survived `Reply in` toggle (`हिंदी` → `मराठी`) and sent cleanly into Marathi chat bubble with locked `Reply sent`.
3. `hindi_no_stale_draft_live_switch_and_my_notes`: Hindi message cleared stale Scene 4 text, switched live `EN → हिंदी → मराठी` without LLM rerun, and grounded English question using `"My notes"` (`Study group meets Saturday 4 PM to 6 PM at Central Library.`).
4. `mixed_and_entity_preservation_live`: `Mixed: Marathi + English` detected cleanly; dense entity message retained all tokens (`#ORD-4052`, `INV-2026-089`, `18/12/2026`, `4:45 PM`, `₹1,250`, `+91-98220-54321`).
5. `romanized_abstention_and_fresh_clarification_draft`: Clear Romanized draft (`"I'm good, thanks! How are you?"`) replaced cleanly by `"Sorry, I could not understand your message clearly..."` on ambiguous `"mala udya sutti ghyaychi aahe"`.
6. `translate_tab_directions_and_skip`: Verified `हिंदी→मराठी`, `मराठी→हिंदी`, `English→मराठी` (`"कृपया 6 PM पूर्वी नोट्स पाठवा."`), and `मराठी→मराठी` `0.00 s` instant skip.
7. `history_reload_clears_unsent_stale_draft`: Typed `"Unsent temporary custom draft"`, clicked earlier `Sent` History entry → cleanly restored Marathi meetup bubbles, insights, `Reply sent`, and saved reply text.

---

## 6. Remaining Known Limitations (Honest Assessment)

1. **Abbreviated Devanagari Periods Inside Chat Entity Strings:** Observed live in `scene_06_mixed_entities.png` — when `"Priya Nair यांचा #ORD-4052 (INV-2026-089) दि. 18/12/2026..."` included `"दि."` (dot abbreviation for date) followed by Latin tokens (`Dec`, `PM`, `Priya Nair`), the chat mixed-sentence splitter split on `.` after `"दि."` and NLLB retained `"यांचा ... दि."` untranslated around the segment break, triggering the untranslated-word clarification guard on AI replies (even while entity recovery kept 100% of entities). Using `दिनांक` without an abbreviation period or translating directly (`mr→en`) avoids splitting mid-clause.
2. **Romanized Marathi Variability:** Because `NLLB-200` is trained on Devanagari, non-standard Romanized Marathi spellings trigger conservative clarification rather than risking wrong guesses, and confidence remains capped at `Approximate`.
3. **CPU Latency:** Local NLLB-200 + `qwen2.5:3b` averages ~`24.2 s` per full AI pipeline turn on CPU without GPU acceleration (though same-language bypasses take `0.00 s` and acknowledgements skip LLM latency).
4. **Same-Script Code-Switching:** Hindi + Marathi sentences within Devanagari script cannot be reliably separated by Unicode range alone and execute under the dominant detected Indic language.
5. **Intent Boundary Cases (3/15):** As documented in Section 4, subtle phrasing overlaps without surrounding context can cross `greeting` vs `general_inquiry` or `complaint` vs `help_request`.
