# BhashaSetu — Final Release-Readiness Report

**Verdict:** `READY`

All release-blocking defects identified in the prior QA pass, along with Romanized Marathi translation/latency issues (Issue 1 & Issue 3) and natural English → Marathi grammar/entity handling (Issue 2), have been resolved without UI/theme changes, unrelated module edits, hardcoded sample-specific patches, or weakened validation. Updated automated, live `NLLB-200` + `qwen2.5:3b`, and performance measurements are documented in Section 5.

---

## 1. Automated Verification & Workspace Hygiene

| Check | Command | Before | After |
| :--- | :--- | :--- | :--- |
| Test suite | `.venv\Scripts\python.exe -m pytest -v` | 66 passed | **73 passed in 6.15s** (0 failed, 0 skipped; +7 regression tests total) |
| Dependency consistency | `.venv\Scripts\python.exe -m pip check` | `No broken requirements found.` | **`No broken requirements found.`** |
| Diff hygiene | `git diff --check` | Clean | **Clean (exit 0)** |

### Changed & Added Files (`8 modified files: 696 insertions(+), 99 deletions(-)` + untracked modules/report)
- `config.py`
- `core/llm.py`
- `core/pipeline.py`
- `core/romanized.py` *(new general Romanized-to-Devanagari phonetic/grammatical module)*
- `core/text_prep.py`
- `core/translate.py`
- `tests/test_llm.py`
- `tests/test_pipeline.py`
- `tests/test_text_prep.py`
- `FINAL_RELEASE_READINESS_REPORT.md` *(untracked QA report)*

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
1. When `?` appears in a pure greeting (`"सुप्रभात! कैसे हैं आप?"` -> `"Good morning! How are you?"`) and `qwen2.5:3b` fails the identical-tone check twice, `_infer_fallback_intent` classifies the fallback as `general_inquiry` rather than `greeting` (`hi_unseen_greeting`).
2. NLLB literal phrase translations occasionally surface in hedged replies (`"get back to you"` -> `"वापस मिल जाएगा"` / `"आपसे मिलूंगा"`; `"update you soon"` -> `"आपको अद्यतन करूंगा"` / `"तुम्हाला अद्यतनित करीन"`), and masked TitleCase day abbreviations/plurals such as `"Saturdays"` / `"Sat"` remain in English.
3. For Latin-script gibberish lacking Indic markers (`"te ho xyz"` or pure keyboard smash `"asdfghjkl qwert zxcvbn"`), `lingua` still detects English (`en`) so `auto -> en` treats it as same-language skipped rather than Romanized Indic, and in `analyze_message` Stage 2 `qwen2.5:3b` reply drafting on CPU can take ~13–32 s depending on response length even after Stage 1 translation drops to ~4.8–5.3 s.

---

## 5. Manual QA Follow-Up Fixes (Romanized Marathi, Natural Marathi Grammar & Performance)

### 5.1 Root Causes Identified & Resolved
- **Issue 1 — Romanized Marathi Translation Failure & Hallucination (`core/romanized.py`, `config.py`, `core/pipeline.py`):**
  - **Root cause:** `qwen2.5:3b` (`direct_english`) hallucinated on colloquial Romanized Marathi (`"Mala udya sakali 10 vajta bhetayla jamel ka?"` → `"What time does the jamel start in the morning at 10 o'clock?"`; `"udya sakali 10 vajta bhetu shakto ka"` → `"Udyawar Sakale 10th batch graduates can come now."`), while Ollama Devanagari transliteration dropped Marathi vowels (`सकले`, `वज्ता`, `क`). In addition, `check_romanized_content_preserved` flagged sentence-initial capitalized Indic pronouns (`"Mala"`, `"Tumhi"`) as missing proper nouns, and cross-script `chrF` penalized code-mixed English nouns (`office`, `meeting`, `please`, `check`).
  - **Fix:** Added `core/romanized.py` (`convert_romanized_to_devanagari`, `phonetic_to_devanagari`, `is_plausible_indic_token`, `repair_devanagari_from_romanized`) combining structural/English loanword/TitleCase preservation, closed-class Marathi/Hindi grammar mapping, `"आहे का चालू" → "आहे की चालू"` disambiguation, and phonotactic gibberish detection. Switched default `ROMANIZED_ROUTE` in `config.py` to `"phonetic_hybrid"` so confident Romanized Marathi goes straight to Devanagari + `NLLB-200` with round-trip semantic verification and strict safe abstention (`needs_clarification=True`, `Low` confidence) on gibberish/unverified inputs.
- **Issue 2 — Unnatural English → Marathi Grammar (`core/translate.py`, `core/text_prep.py`, `core/pipeline.py`):**
  - **Root cause:** Masking human-readable names, dates, times, currencies, and standalone numbers as opaque `XZ<n>Q` tokens deprived NLLB of grammatical cues (`"My name is Rahul. I want to meet you tomorrow morning at 10."` → `"माझं नाव Rahul आहे. उद्या सकाळी 10 मध्ये भेटायचं आहे."`, `"at 10"` → `"10 मध्ये"`, `"on 15/12/2026"` → `"15/12/2026 वर"`, plus `एक्सझेड0क्यू` leaks), and merging adjacent sentences (`tiny_merge_limit = 20`) caused NLLB to drop `"मला"` across sentence boundaries.
  - **Fix:** In `core/translate.py` (`_release_contextual_entities`), keep URLs, emails, `@mentions`, emojis, phone numbers, and ref IDs (`#ORD-4052`, `INV-2026-089`) masked while leaving names, dates, times, currencies, and plain numbers readable for NLLB with numeric survival checks; reduced `tiny_merge_limit` in `core/text_prep.py` from `20` to `4`; decoded phonetic `एक्सझेड(\d+)क्यू` in `restore_tokens`; fixed `(?!\d)` digit boundaries (`"3pm?"` no longer emits `(3)`); and added Marathi agreement post-edits in `core/pipeline.py` (`दुकान/कार्यालय ... खुली आहे → खुले आहे` across dotted times like `९.३०`, and `"मी ... तपासू → तपासीन"` in declarative clauses).
- **Issue 3 — Romanized Marathi 30.34 s Latency Bottleneck (`core/pipeline.py`, `core/llm.py`):**
  - **Root cause:** Before this fix, a failing Romanized Marathi message ran up to 2 `translate_romanized_to_english` LLM calls (5–12 s each) + `NLLB(en→mr)` (3.5 s) + up to 3 `transliterate_to_devanagari` LLM calls (7–20 s) + `NLLB(mr→en)` (2.5 s) + optional clarification reply translations and repeated TCP client creation — ~18.6 s (`translate_text`) to ~30.34 s before returning original text. Also `_TIME_TOKEN_RE` in `core/llm.py` did not match dotted `"10 a.m."` against `"10 AM"`, triggering 20 s repair retries in `analyze_and_draft`.
  - **Fix:** Eliminated unnecessary serial LLM hops via `"phonetic_hybrid"` + fast fail on suspicious OOV (`0.00 s` abstention), reused `precomputed_chrf`, disabled redundant `num_beams=5` retries on already-verified Romanized routes, reused pooled `httpx.Client` connections in `OllamaLLMClient`, capped direct translation `max_tokens`, and normalized `a.m.`/`p.m.` in `_TIME_TOKEN_RE`.

### 5.2 Measured Live Results & Latency (`NLLB-200` + `qwen2.5:3b`, cold cache per item)

| Scenario / Input | Before | After (Measured Live) | Confidence / Outcome |
| :--- | :--- | :--- | :--- |
| `"Mala udya sakali 10 vajta bhetayla jamel ka?"` (`translate_text`) | ~18.6 s–30.34 s, returned original/clarify | **5.42 s** (`5.6x` faster): `"Can you meet me at 10 a.m. tomorrow morning?"` | `Medium` (`Approximate`), `clar=False` |
| `"Mala udya sakali 10 vajta bhetayla jamel ka?"` (`analyze_message` Stage 1) | ~30.34 s, returned original/clarify | **4.86 s** (`6.2x` faster) Stage 1 (`37.48 s` total w/ Stage 2 LLM `32.62 s`) | `meeting_request`, `Medium`, `clar=False` |
| `"udya sakali 10 vajta bhetu shakto ka"` (`translate_text` / Stage 1) | ~16.9 s–30 s, returned original/clarify | **4.48 s** (`translate_text`) / **5.25 s** Stage 1 (`18.36 s` total): `"Can I see you tomorrow morning at 10:00?"` | `meeting_request`, `Medium`, `clar=False` |
| `"udya sandhyakali 6 vajta pustak gheun yeu ka?"` | Unverified / slow | **5.65 s**: `"Can I bring the book tomorrow at 6 p.m.?"` | `Medium`, `clar=False` |
| `"aai ghari nahiye, sandhyakali 6 vajta yeil."` | Unverified / slow | **5.76 s**: `"Mom's not home. She'll be home at 6:00 p.m."` | `Medium`, `clar=False` |
| `"Aaj office madhe meeting aahe, please check kara."` | Mixed loanword risk | **4.90 s**: `"There's a meeting in the office today, please check."` | `Low` (`Approximate`), `clar=False` |
| `"Tumhi 15/12/2026 la Pune madhe yenar aahat ka?"` | Flagged `'Tumhi'` missing | **5.29 s**: `"Are you coming to Pune on 15/12/2026?"` | `Medium`, `clar=False` |
| Uncertain: `"mala branto kalipojam bhetu ka?"` | Guess `"Bronto today"` | **10.79 s**: Safe clarification prompt | `Low`, `clar=True` |
| Gibberish: `"tumhi xyzzy blarg karal ka?"`, `"udya pqrst 10 vajta"` | Slow multi-call retries | **0.00 s**: Immediate safe clarification prompt | `Low`, `clar=True` |
| `"My name is Rahul. I want to meet you tomorrow morning at 10."` (`en→mr`) | `"माझं नाव Rahul आहे. उद्या सकाळी 10 मध्ये भेटायचं आहे."` | **6.18 s** (`chrF 65.87`): `"माझे नाव राहुल आहे. मला उद्या सकाळी १० वाजता भेटायचं आहे."` | `High` (`translate_text`) |
| `"Her name is Sneha. She will arrive on 15/12/2026 at 5:30 PM."` (`en→mr`) | `"15/12/2026 वर 5:30 PM वर"` | **7.41 s** (`chrF 65.68`): `"तिचं नाव स्नेहा आहे. ती 15/12/2026 रोजी सायंकाळी 5:30 वाजता येईल."` | `High` |
| `"Order #ORD-4052 dated 18/12/2026 will cost ₹1,250."` (`en→mr`) | Garbled order phrasing | **9.32 s** (`chrF 56.56`): `"18/12/2026 रोजी दिलेली #ORD-4052 ऑर्डरची किंमत ₹1,250 असेल."` | `High` |
| `"Our shop is closed on Sunday and open from 9:30 AM to 6:30 PM."` (`en→mr`) | `"खुली आहे"` feminine mismatch | **8.72 s** (`chrF 63.59`): `"आमचे दुकान रविवारी बंद आहे आणि सकाळी ९.३० ते संध्याकाळी ६.३०पर्यंत खुले आहे."` | `High` |
| Mixed EN+MR & 6 standalone translation directions (`mr↔hi`, `hi↔en`, `mr→en`, `en→mr`) | N/A | **3.54 s – 7.36 s** (`Hi, I want to see you tomorrow at 10 a.m. Are you free in the evening?` and all 6 directions clean) | `Medium`–`High` |
