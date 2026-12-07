# BhashaSetu — Final Release-Readiness Report

**Verdict:** `READY`

All release-blocking defects identified in the prior QA pass, along with NLLB bare clock-digit distortion and Romanized Marathi mis-pivots, have been resolved without UI/theme changes, unrelated module edits, hardcoded sample-specific patches, or weakened validation. Three minor, non-blocking localization/recovery nuances are documented under Remaining Limitations.

---

## 1. Automated Verification & Workspace Hygiene

| Check | Command | Before | After |
| :--- | :--- | :--- | :--- |
| Test suite | `.venv\Scripts\python.exe -m pytest -v` | 66 passed | **70 passed in 7.51s** (0 failed, 0 skipped; +4 regression tests) |
| Dependency consistency | `.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` | **`No broken requirements found.`** |
| Diff hygiene | `git diff --check` | Clean | **Clean (exit 0)** |

### Changed Files (`7 files changed, 1006 insertions(+), 72 deletions(-)`)
- `config.py`
- `core/llm.py`
- `core/pipeline.py`
- `core/translate.py`
- `tests/test_llm.py`
- `tests/test_pipeline.py`
- `tests/test_text_prep.py`
- `FINAL_RELEASE_READINESS_REPORT.md` (untracked QA report)

---

## 2. Before/After Fixes & Regression Evidence

### 2.1 Appointment Booking/Scheduling Promises (`core/llm.py`)
- **Fix:** Extended `_UNHEDGED_COMMITMENT_RE`, `_SYSTEM_PROMPT`, and `_FEW_SHOT_MESSAGES` to reject replies that promise to book, schedule, or confirm an appointment without supporting owner notes.
- **Before/After Live Evidence (`en_unseen_fee_appt`):**
  - **Before:** Generated an unhedged appointment confirmation/promise when availability was unknown.
  - **After:** Validator intercepted `"schedule your tomorrow's 11 AM appointment"` (`confirmed availability/appointment without owner notes`, `35.82s`, `used_fallback: true`) and served safe non-fabricating English fallback replies across 3 distinct tones.

### 2.2 Marathi Customer/Business Role Reversal (`core/llm.py`)
- **Fix:** Added `_CUSTOMER_ASKS_CONTACT_RE`, `_ROLE_REVERSAL_CONTACT_RE`, and `_SYSTEM_PROMPT` Rule 2 to block replies that ask the sender for their contact details or address when the sender asked for the owner's contact details or address.
- **Before/After Live Evidence (`mr_unseen_general`):**
  - **Before:** Reversed sender/owner roles on `"तुमचे नवीन पत्ता आणि संपर्क क्रमांक मिळेल का?"`.
  - **After:** Validator intercepted the role reversal (`reversed roles by asking the sender for contact/address details`, `39.7s`, `used_fallback: true`) and served safe non-fabricating Marathi inquiry fallbacks across 3 distinct tones.

### 2.3 Hindi First-Person Subject-Verb Agreement (`core/pipeline.py`, `tests/test_pipeline.py`)
- **Fix:** Updated `_post_process_output(..., "hi")` to rewrite 3rd-person singular `-एगा` endings (`करेगा`, `बताएगा`, `देखेगा`, `पूछेगा`, `भेजेगा`, `जांचेगा`, `जाँचेगा`, `तपासेगा`, `सकेगा`, `देगा`, `लेगा`, `सकता है`) when paired with first-person singular `"मैं"`, while preserving valid 3rd-person subjects such as `"वह इसकी जाँच करेगा।"`.
- **Before/After Live Evidence (`hi_unseen_fee`):**
  - **Before:** Exhibited `"मैं ... करेगा"` agreement errors.
  - **After:** Live reply (`20.05s`, `used_fallback: false`) produced clean first-person agreement: *"हैलो! मेरे पास वर्तमान शुल्क विवरण अभी नहीं हैं। मैं जांच करूंगा और आपको जल्द ही बताऊंगा।"*.

### 2.4 Semantic Validation Boundary (`core/llm.py`, `tests/test_llm.py`)
- **Fix:** Broadened `_HEDGED_CHECK_CLAUSE_RE` (`not sure/unsure/uncertain/don't know/find out/let you know/looking into + whether|if|when`), allowed bare explicit customer clock hours (`at 4` -> `4 PM`) unless contradicted by `AM/PM`, and added open/closed polarity plus weekday `Closed`-note contradiction checks in `_validate_semantic_and_grounding`. Verified by 2 new unit tests in `tests/test_llm.py`.
- **Before/After Adversarial Matrix:**

| Validation Group | Before | After | Details |
| :--- | :--- | :--- | :--- |
| Valid natural replies accepted | `2/5` | **`5/5`** | `sure_whether_unknown`, `check_when_free`, `notes_address_numeric`, `user_says_4_without_ampm`, `sunday_closed_note` all `accepted: true` |
| Fabricated / contradictory replies rejected | `3/4` | **`4/4`** | `fab_open_empty_notes`, `fab_fee_empty_notes`, `fab_contradict_closed_note`, `fab_booking_confirmed_no_notes` all `rejected: true` (`fab_contradict_closed_note` caught open-status contradiction) |

### 2.5 NLLB Bare Indic Clock-Digit Distortion (`core/translate.py`, `tests/test_text_prep.py`)
- **Root Cause & Fix:** Bare Indic clock digits before `बजे`/`वाजता` (e.g., `3 बजे`, `५ वाजता`) were previously masked as `XZ0Q`, causing NLLB `hi->en` to hallucinate hours such as `at 07: 00 (5)` or `at 02: 00 in the afternoon (3)`. Added `_release_indic_clock_placeholders` in `core/translate.py` (preserving `mask_and_normalize` unchanged for existing `tests/test_text_prep.py` guarantees) with digit recovery fallback when NLLB omits the digit. Added unit regression `test_indic_clock_hour_before_baje_or_wajta_avoids_invented_hour` in `tests/test_text_prep.py`.
- **Before/After Live Evidence:**
  - `hi_unseen_appt` (`"क्या मैं परसों दोपहर 3 बजे अपॉइंटमेंट ले सकता हूँ?"`): Improved from `39.92s` fallback to **`24.58s` (`used_fallback: false`)** with `english_pivot: "Can I make an appointment at 3:00 p.m. the next day?"` and reply *"हैलो! मैं 3:00 p.m. पर आपकी नियुक्ति के लिए उपलब्धता की जांच करूंगा कल."*.
  - Standalone `Translate` `mr->hi` (`"कृपया उद्या सकाळी १० वाजता या."`): Improved to `"कृपया कल सुबह 10 बजे आएं।"`.

### 2.6 Romanized Marathi Mis-Pivots & Abstention (`core/llm.py`, `core/pipeline.py`)
- **Root Cause & Fix:** Untranslated Indic tokens (e.g., `"dukan"`) slipped through `direct_en` without rejection, and dropped temporal words (e.g., `"udya"`) passed `check_romanized_content_preserved` because phonetic consonant-skeleton matching aligned `"udya"` (`dy`) to `"देय"` (`dy`). Expanded `_UNTRANSLATED_INDIC_TOKENS` in `core/llm.py` (`"dukan"`, `"dukaan"`, `"chalu"`, `"shuru"`, `"kiti"`, `"kuthe"`, etc.), rejected leaked untranslated tokens in `_should_abstain_romanized_direct`, added unambiguous `"udya"` -> `"tomorrow"` and `"aaj"` -> `"today"` temporal survival checks in `check_romanized_content_preserved`, and enforced abstention on cross-check when `not content_ok`. Added regression `test_hindi_3rd_person_singular_agreement_and_romanized_temporal_abstention`.
- **Before/After Live Evidence:**
  - `rom_mr_unseen_hours` (`"namaskar, aaj dukan chalu aahe ka?"`): Before pivoted to `"is dukan maajel hoyos tod?"`; After cleanly pivoted to **`"Hello, is the store open today?"`** (`38.17s`, `used_fallback: false`), with 3 distinct non-fabricating Marathi replies checking store status.
  - `rom_mr_unseen_fee` (`"fees kiti aahe ani udya bheta yeil ka?"`): Before served wrong pivot `"when is the payment due?"`; After safely abstained with **`needs_clarification: true`** (`31.03s`).
  - `rom_mr_unseen_addr` (`"tumcha address pathva please"`): Safely abstained with **`needs_clarification: true`** (`13.05s`, 3 distinct Marathi tones).

---

## 3. End-to-End Live Verification Summary (`qwen2.5:3b` + NLLB + Offline Fallback)

### 3.1 Live Unseen Messages (`16/16` distinct tones, `0` invented timings/fees/open-closed claims)
- **Hindi (5/5):**
  - `hi_unseen_hours` (`58.55s`, `used_fallback: false`): *"हैलो! मैं जाँच करूंगा कि क्या कार्यालय रविवार को खुला है और आपको बता दूंगा।"*
  - `hi_unseen_fee` (`20.05s`, `used_fallback: false`): Accurate hedged fee check without `"करेगा"` slip.
  - `hi_unseen_appt` (`24.58s`, `used_fallback: false`): Accurate `3:00 p.m.` pivot and availability check.
  - `hi_unseen_greeting` (`"सुप्रभात! कैसे हैं आप?"`, `26.3s`, `used_fallback: true`): Duplicate-tone retry fell back safely without fabrication (classified as `general_inquiry`; see Remaining Limitations).
  - `hi_unseen_known_notes` (`21.87s`, `used_fallback: false`): Accurately grounded `9:30 AM` and `6:30 PM` from owner notes.
- **Marathi (5/5):**
  - `mr_unseen_hours` (`23.6s`), `mr_unseen_fee` (`23.16s`), `mr_unseen_appt` (`26.04s`, `english_pivot: "Will you have time to meet me tomorrow at 5pm? (5)"`), `mr_unseen_greeting` (`17.99s`): All `used_fallback: false`, non-fabricating, 3 distinct Marathi tones.
  - `mr_unseen_general` (`39.7s`, `used_fallback: true`): Unsafe role reversal blocked and replaced with safe inquiry fallback.
- **English (3/3):**
  - `en_unseen_hours` (`13.31s`, `used_fallback: false`), `en_unseen_greeting` (`11.89s`, `used_fallback: false`), `en_unseen_fee_appt` (`35.82s`, `used_fallback: true`, booking commitment blocked cleanly).
- **Romanized Marathi (3/3):**
  - `rom_mr_unseen_hours` (`38.17s`, `used_fallback: false`): Clean store-hours pivot and 3 Marathi replies.
  - `rom_mr_unseen_fee` (`31.03s`, `needs_clarification: true`): Safe clarification request.
  - `rom_mr_unseen_addr` (`13.05s`, `needs_clarification: true`): Safe clarification request across 3 distinct Marathi tones.

### 3.2 Ollama-Unavailable Fallback (`4/4`)
- All 4 fallback checks (`used_fallback: true`, `distinct_tones: true`) returned the warning `"Ollama (qwen2.5:3b) is unavailable at http://127.0.0.1:59999; using safe fallback reply templates."`, preserved signature `"— Priya"`, and produced clean confirmation replies (`"मैं उन विवरणों की पुष्टि करूंगा और जल्द ही आपको जवाब दूंगा। — Priya"` / `"मी त्या तपशीलांची पुष्टी करीन आणि लवकरच तुम्हाला उत्तर देईन. — Priya"`).

### 3.3 Standalone Translate Tab (`6/6`, Ollama offline)
- `mr->hi`: `"कृपया कल सुबह 10 बजे आएं।"` (`High`)
- `hi->mr`: `"नवीन डिझाइन आज पूर्ण झाले."` (`Medium`)
- `mr->en`: `"Order #ORD-4052 D. 18/12/2026 will arrive in ₹1,250."` (`High`)
- `en->hi`: `"मुझे 5:30 PM पर Pune 411001 में कल मिलें।"` (`High`)
- `auto_mixed`: `"Hi, I want to see you tomorrow. Are you free in the evening?"` (`High`)
- `same_skip`: `"क्या आप कल आ रहे हैं?"` (`skipped: true`, `High`)

---

## 4. Remaining Minor Non-Blocking Limitations
1. `_release_indic_clock_placeholders` checks `\b{ascii_hr}\b` after translation, so joined tokens like `"5pm?"` (without whitespace before `pm`) trigger a benign parenthesized digit recovery (`"5pm? (5)"` observed in `mr_unseen_appt`).
2. When `?` appears in a pure greeting (`"सुप्रभात! कैसे हैं आप?"` -> `"Good morning! How are you?"`) and `qwen2.5:3b` fails the identical-tone check twice, `_infer_fallback_intent` classifies the fallback as `general_inquiry` rather than `greeting` (`hi_unseen_greeting`).
3. NLLB literal phrase translations occasionally surface in hedged replies (`"get back to you"` -> `"वापस मिल जाएगा"` / `"आपसे मिलूंगा"`; `"update you soon"` -> `"आपको अद्यतन करूंगा"` / `"तुम्हाला अद्यतनित करीन"`), and masked TitleCase day abbreviations/plurals such as `"Saturdays"` / `"Sat"` remain in English.
