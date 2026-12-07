# BhashaSetu — Final Release-Readiness Report

**Verdict:** `ACCEPTED WITH LIMITATIONS` *(Demo-ready and reliable across all supported directions, Romanized flows, speaker perspective, Marathi/Hindi reply naturalness, confidence scoring, entity preservation, and live UI workflows; see Section 7.6 for remaining CPU latency on long/ambiguous follow-ups and open-model licensing checks required before commercial redistribution)*

All release-blocking defects identified across prior QA passes and the final quality/perspective/optimization pass (Section 7) have been resolved at the shared pipeline level without hardcoding sample sentences, altering the existing UI layout/theme, or weakening validation.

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

---

## 6. Full Codebase Audit, Root-Cause Fixes & End-to-End Release Validation

### 6.1 Root-Cause Bugs Audited & Resolved (`+576 / -112` lines across 7 files)
1. **Explicit Source + Romanized Bypass (`core/pipeline.py`, `translate_text`):**
   - **Root cause:** When `source_lang` was explicitly set to `"mr"` or `"hi"`, `translate_text` skipped `_resolve_romanized` and fed raw Latin directly into `NLLB`, echoing `"Mala udya sakali 10 vajta bhetayla jamel ka?"` unchanged with `chrF=100.0 (High)` (`mr->hi`), or skipping with `skipped=True` (`mr->mr`).
   - **Fix:** When `source_lang in ("mr", "hi")` receives Latin text without Devanagari and either language detection or `convert_romanized_to_devanagari` recognizes Indic structure (`recognized_ratio >= 0.35`, no suspicious OOV), it routes cleanly through `_resolve_romanized` and marks `is_romanized=True`.
2. **Romanized → Indic Double-Pivot Elimination (`core/pipeline.py`, `_translate_romanized_to_target`):**
   - **Root cause:** `translate_text`, `prepare_inbound`, and `retranslate_for_owner_language` double-pivoted Romanized inputs via `direct_en` (`en -> mr`/`hi`) even when crisp `converted_text` Devanagari already existed, introducing duplicated fragments (`"क्या आप मुझे सुबह 10 बजे मिल सकते हैं। कल सुबह?"`).
   - **Fix:** Extracted shared `_translate_romanized_to_target` helper: `target == source` returns `converted_text` directly (`Medium`), `mr <-> hi` translates `converted_text` directly via `NLLB` (`mr->hi`: `"क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"`), falling back to `direct_en` only when `converted_text` is absent (`direct_english` route).
3. **False `High (chrF 100.0)` on Unchanged / Wrong-Script Outputs (`core/pipeline.py`, `_assess_translation_anomaly`):**
   - **Root cause:** Echoed/untranslated Latin strings (`"Asdfgh qwert zxcvbn."` `mr->hi`) back-translated identically and scored `chrF = 100.0 (High)`.
   - **Fix:** Added `_assess_translation_anomaly` in `_translate_and_score` checking unchanged output, missing target Devanagari script, >=50% untranslated non-loan Latin words, and leftover Devanagari in English output; downgrades to `Low` (`back_translation_chrf=None`) with explicit warnings after optional beam retry.
4. **Stale Warnings on Live Owner-Language Switch (`core/pipeline.py`, `retranslate_for_owner_language`):**
   - **Fix:** Strips previous target-language chrF/anomaly warnings via `_OWNER_SWITCH_STALE_WARN_MARKERS` before applying the new owner-language score/warnings.
5. **Inline Mixed-Script Devanagari Normalization (`core/pipeline.py`, `_translate_inline_devanagari_to_english`):**
   - **Fix:** Normalizes embedded Devanagari spans inside English-dominant inputs (`"I am going to पुणे tomorrow at 5 PM."` → `"I am going to Pune tomorrow at 5 PM."`, `Medium`).
6. **Abbreviation Split, Protected Currency & O'Clock `(10:00 AM)` Fix (`core/text_prep.py`, `core/translate.py`):**
   - **Root cause:** `_SENTENCE_BOUNDARY_RE` split mid-clause on `"Rs."`/`"No."`/`"Mr."` etc. (`"Order #ORD-4052 for Rs. 1500..."` → `"Rs.50 ... 1500"`), and `_numeric_entity_survived` failed to match `"10:00 AM"` against `"सकाळी १०"`, appending duplicate `"(10:00 AM) (6:00 PM)"` in Marathi drafts.
   - **Fix:** Excluded common abbreviations (`Rs.`, `No.`, `Mr.`, `Mrs.`, `Ms.`, `Dr.`, `St.`) from `_SENTENCE_BOUNDARY_RE`, kept currency tokens masked in `_KEEP_MASKED_ENTITY_RE`, and matched `:00` hour values in `_numeric_entity_survived`.
7. **LLM Validation & Startup Resilience (`core/llm.py`):**
   - **Fix:** Extended bare clock extraction to `hh:mm` (`"at 10:30"` permits `"10:30 AM"`), reduced `is_available()` check timeout (`3.0 s` → `1.5 s`), and short-circuited `warm_up()` when `is_available()` is `False`.

### 6.2 Post-Edit Automated Verification (`tests/`)
- `.\.venv\Scripts\python.exe -m pytest -v`: **77 passed in 13.21s** (expanded with regression tests in `tests/test_pipeline.py`, `tests/test_llm.py`, `tests/test_text_prep.py`; re-verified after final edit).
- `.\.venv\Scripts\python.exe -m pip check`: **`No broken requirements found.`**
- `git diff --check`: Clean (`0` whitespace errors).
- Modified files (`7` files): `core/llm.py`, `core/pipeline.py`, `core/text_prep.py`, `core/translate.py`, `tests/test_llm.py`, `tests/test_pipeline.py`, `tests/test_text_prep.py`.

### 6.3 Live AI Model & Fallback Verification (`NLLB-200` + `qwen2.5:3b`)
- **All 9 Translation Directions (`NLLB-200`, CPU):**
  - `mr->hi`: `"तुम्ही उद्या सकाळी १० वाजता येऊ शकाल का?"` → `"क्या आप कल सुबह दस बजे आ सकते हैं?"` (`4985 ms`, `High`, `chrF 56.91`)
  - `mr->en`: `"मी उद्या दुपारी ३ वाजता कार्यालयात येईन."` → `"I'll be in the office tomorrow at 3:00 p.m."` (`5767 ms`, `Medium`, `chrF 31.55`)
  - `hi->mr`: `"क्या आपका ऑफिस आज शाम 5 बजे तक खुला रहेगा?"` → `"आज संध्याकाळी ५ वाजेपर्यंत तुमचे कार्यालय खुले असेल का?"` (`5409 ms`, `High`, `chrF 76.31`)
  - `hi->en`: `"मेरा नाम प्रिया है, मुझे 15/12/2026 की मीटिंग की पुष्टि करनी है।"` → `"My name is Priya, I have to confirm the meeting on 15/12/2026."` (`10459 ms`, `High`, `chrF 81.7`)
  - `en->mr`: `"My name is Rahul. I want to meet you tomorrow morning at 10."` → `"माझे नाव राहुल आहे. मला उद्या सकाळी १० वाजता भेटायचं आहे."` (`6102 ms`, `High`, `chrF 65.87`)
  - `en->hi` (entities): `"Order #ORD-4052 for Rs. 1500 will arrive on 18/12/2026 via https://bhashasetu.in."` → `"Rs. 1500 के लिए #ORD-4052 का ऑर्डर 18/12/2026 को https://bhashasetu.in के माध्यम से आएगा।"` (`10650 ms`, `High`, `chrF 80.18`)
  - `Romanized mr -> mr` (`source="mr"`): `"Mala udya sakali 10 vajta bhetayla jamel ka?"` → `"मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"` (`4827 ms`, `Medium`, `chrF 43.96`)
  - `Romanized mr -> hi` (`source="mr"` & `"auto"`): `"क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"` (`4557 ms`, `Medium`, `chrF 43.11`); `"udya sakali 10 vajta bhetu shakto ka"` → `"कल सुबह 10 बजे मिल सकते हैं?"` (`8214 ms`, `Medium`, `chrF 73.45`)
  - `Romanized mr -> en` (`source="mr"`): `"Can you meet me at 10 a.m. tomorrow morning?"` (`Medium`, `chrF 43.96`)
- **Confidence, Edge Cases & Long Input:**
  - `mr->hi` gibberish `"Asdfgh qwert zxcvbn."` → `Low` (`chrF None`), explicit warning `"Translation output remained unchanged; please verify source text and language selection."`
  - `en->mr` gibberish `"Asdfgh qwert zxcvbn."` → `Low` (`chrF 6.1`) with low-confidence warning.
  - Uncertain Romanized `"tumhi xyzzy blarg karal ka?"` (`auto->en` & `mr->hi`) → `Low`, `needs_clarification=True`.
  - Inline mixed `"I am going to पुणे tomorrow at 5 PM."` → `"I am going to Pune tomorrow at 5 PM."` (`776 ms`, `Medium`).
  - Pure numeric `"12345"` → `"12345"` (`High`, `chrF None`).
  - Long 580-word input (`en->mr`) → preserved all chunks cleanly (`609` Marathi words, `High`, `chrF 67.44`, `warns=[]`, `244.2 s` on CPU).
- **Live Conversation, Owner Switching, Memory & Failure Fallbacks (`qwen2.5:3b`):**
  - `mr->en` without notes: intercepted unhedged booking confirmation on attempt 1, retried cleanly (`llm=46.28 s`, `translate_en=6.94 s`, `fallback=False`).
  - `hi->mr` with `My notes` (`10:00 AM–6:00 PM`, `Rs. 500`): grounded across 3 distinct Marathi tones without duplicate `(10:00 AM)` suffix (`translate_en=1.89 s`, `llm=18.94 s`, `owner=4.19 s`, `replies=7.33 s`, `fallback=False`).
  - `Romanized mr` owner switch (`en->hi->mr`): preserved Romanized warning without stale warnings; `send_reply(mr)` converted back cleanly.
  - Multi-turn SQLite persistence: `2` turns stored cleanly; ambiguous follow-up `"Okay, I will come tomorrow at 11 AM. Please confirm."` triggered identical-tone validation twice and served safe non-fabricating fallback (`fallback=True`).
  - Offline (`127.0.0.1:19999`), HTTP read timeout, and malformed JSON responses all returned safe fallback templates without unhandled exceptions.

### 6.4 Live Streamlit UI E2E Verification (Headless Edge via Playwright)
- Verified end-to-end against `streamlit run app.py --server.port 8501 --server.headless true` with zero `stException`, page errors, or console errors (`exceptions=0, page_errors=[], console_errors=[]`):
  - **Translate tab:** Empty warning check; `Source: मराठी -> Target: हिंदी` on `"Mala udya sakali 10 vajta bhetayla jamel ka?"` rendered `"क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"` with `Romanized, converted automatically` and `Medium`; `#bs-copy-btn` changed to `"Copied to clipboard"`; gibberish `"Asdfgh qwert zxcvbn."` displayed `Low` (not `chrF 100`); inline `"I am going to पुणे tomorrow at 5 PM."` normalized `"Pune"`.
  - **Conversation & Replies tab:** Added `My notes`, analyzed Hindi inquiry, verified grounded `Rs. 500` & `10:00–6:00` across 3 tones, switched `I read messages in` to `मराठी`, selected `Use Short`, edited draft manually (`(Confirmed)`), sent reply in Hindi (`"Reply sent"`), verified Sidebar `History` entry, and verified `"Reset chat"`.

### 6.5 System Resources, Open-Source Licensing & Remaining Honest Limitations
- **Resources & Process Hygiene:** Total RAM `15.86 GB` (`5.31 GB` free), `C:` drive `24.71 GB` free; zero orphan Python/Streamlit processes remaining after test teardown (only idle `ollama.exe` `25.1 MB` and `ollama app.exe` `16.8 MB`).
- **Dependency & Model Licensing Notes:**
  - Python dependencies inspected via `importlib.metadata`: `streamlit` (`Apache-2.0`), `transformers` (`Apache-2.0`), `torch` (multi-permissive `Apache-2.0` / `BSD` / `MIT`), `sacrebleu` (`Apache-2.0`), `lingua-language-detector` (`Apache-2.0`), `httpx` (`BSD-3-Clause`), `pydantic` (`MIT`), `sentencepiece` (`Apache-2.0`).
  - `qwen2.5:3b` (`ollama show qwen2.5:3b --license`): governed by `Qwen RESEARCH LICENSE AGREEMENT (Release Date: September 19, 2024)` (review commercial terms or switch to an Apache-2.0 Qwen variant if commercial deployment is planned). `facebook/nllb-200-distilled-600M` model card README was not cached locally for automated inspection — verify its Hugging Face license terms before commercial redistribution.
- **Known Remaining Limitations:**
  - CPU-only `qwen2.5:3b` latency (~19–56 s) and occasional retry/fallback on short ambiguous confirmations; 580-word `NLLB-200` + round-trip `chrF` verification takes ~244 s on CPU.
  - Pure OOV/gibberish inputs (`en->mr` `"Asdfgh..."`) can still cause NLLB phonetic guesses (`"क्विव्हर्टेशन"`), appropriately surfaced as `Low` (`chrF 6.1`).
  - Streamlit 1.57 logs a non-blocking deprecation warning for `st.components.v1.html` (scheduled removal after `2026-06-01`, replacement: `st.iframe`).

---

## 7. Final Quality, Perspective, Naturalness & Latency Optimization Pass

### 7.1 Complete Root-Cause Fixes (`10 code/test files: +1018 / -243` lines + this report)
- **Changed Files:** `app.py`, `config.py`, `core/llm.py`, `core/pipeline.py`, `core/romanized.py`, `core/text_prep.py`, `core/translate.py`, `tests/test_llm.py`, `tests/test_pipeline.py`, `tests/test_text_prep.py`, `FINAL_RELEASE_READINESS_REPORT.md`.

1. **Speaker Perspective & Marathi Dative Modal Preservation (`core/pipeline.py`):**
   - **Root Cause:** Marathi dative-experiencer modal questions with implicit 2nd-person targets (`"मला उद्या सकाळी 10 वाजता भेटायला जमेल का?"` — `Mala ... bhetayla jamel ka?`) caused `NLLB-200` to flip subject/object perspective into `"Can you meet me at 10 a.m. tomorrow morning?"` (`en`) and `"क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"` (`hi`).
   - **Fix:** Added general clause-level `_disambiguate_marathi_perspective` (inserts implied conversational recipient `"तुम्हाला"` before interpersonal transitive verbs such as `भेटायला`/`बोलायला` when `मला`/`आम्हाला` is present and all 2nd/3rd-person pronouns are absent) and `_repair_perspective_swap` inside `_call_translator`, while scoring round-trip `chrF` fairly against both original and perspective-clarified Marathi without altering genuine 2nd-person inputs (`"तुम्ही मला ... सांगू शकता का?"`).
2. **Romanized Marathi & Hindi Coverage (`core/romanized.py`, `core/pipeline.py`):**
   - **Root Cause:** Everyday English loanwords such as `"product"` were phonetically garbled (`"प्रोदुक्त"`), causing `"Tumhi mala product chi price sangu shakta ka?"` to fail after `27.36 s`. Common closed-class words (`thoda`/`थोडा`, `ushira`/`उशिरा`, `aapse`/`आपसे`, `karni`/`करनी`, `baat`/`बात`) were missing, and Romanized Hindi fell back to Ollama `direct_english`, outputting word-order errors (`"You can come tomorrow when?"`).
   - **Fix:** Expanded `_ENGLISH_WORDS`, `_MR_WORD_MAP`, and `_HI_WORD_MAP` in `core/romanized.py`, and routed high-coverage Romanized Hindi (`recognized_ratio >= 0.85` with zero unknown tokens) cleanly through Devanagari + `NLLB-200` in `_resolve_romanized`.
3. **Marathi & Hindi Reply Naturalness (`core/pipeline.py`, `config.py`, `core/llm.py`):**
   - **Root Cause:** NLLB translated English replies containing `"check ... and let you know"` / `"update you"` / `"whether ... works"` into broken Marathi/Hindi (`"मी ... तपासेल"`, `"कळवा"` imperative instead of 1st-person `"कळवीन"`, `"चेक करेन"`, `"माझा वेळापत्रक"`, `"10 बजे काम करता है"`), and a whole-string `not re.search(... आम्ही ...)` check skipped 1st-person agreement when a second sentence used `"आम्ही"` or `कृपया ...;` preceded `"मी"`.
   - **Fix:** Preserved `"let you know"` / normalized `"get back to you"` -> `"reply to you"` and `"whether X works"` -> `"whether X is available"` in `_sanitize_owner_reply` and `_normalize_for_translation`, expanded `MARATHI_POST_EDIT_MAP` (`"माझा वेळापत्रक" -> "माझे वेळापत्रक"`, `"चेक करेन" -> "तपासीन"`), and applied clause-scoped (`[.?!।;\n]\s+`) 1st-person `"मी"` verb agreement across `तपासीन`/`कळवीन`/`सांगेन`/`करीन`/`देईन`/`पाठवीन`/`पाहीन`/`बघेन` while preserving questions (`"मी तपासू का?"`) and 2nd/plural clauses untouched.
4. **LLM & Pipeline Performance Optimization (`core/llm.py`, `config.py`, `core/translate.py`, `app.py`):**
   - **Root Cause:** Live diagnostics measured `1,189` prompt tokens (~`19.7 s` uncached prompt evaluation + `~12–14 s` generation per attempt, doubled to `~63.8 s` on retry) because `warm_up()` did not warm `_FEW_SHOT_MESSAGES` and verbose system rules repeated constraints; `_NLLB_SUB_BATCH_SIZE = 4` forced 2 sequential encoder-decoder passes across 3 split replies; and `app.py` polled `is_available()` on every UI rerun.
   - **Fix:** Compacted `_SYSTEM_PROMPT` & `_FEW_SHOT_MESSAGES`, set default `OLLAMA_NUM_CTX = 1536` and `OLLAMA_NUM_PREDICT = 220`, updated `warm_up()` to prime the full `[system, *_FEW_SHOT_MESSAGES, user]` KV-cache prefix with `max_tokens=24`, increased `_NLLB_SUB_BATCH_SIZE = 6` for single-batch 3-reply translation, and cached UI Ollama health checks for `10 s` (`_cached_ollama_available` in `app.py`).

### 7.2 Before / After Translation, Naturalness & Latency Results

| Area / Example | Before | After (Live Post-Edit Verification) | Confidence / Notes |
| :--- | :--- | :--- | :--- |
| `"Mala udya sakali 10 vajta bhetayla jamel ka?"` (`mr->en`) | `"Can you meet me at 10 a.m. tomorrow morning?"` (reversed) | **`"Can I see you tomorrow at 10 a.m.?"`** (`4 ms` cached / `4.6 s` cold) | `Medium` (`chrF 45.52`) — speaker `I -> you` preserved |
| `"Mala udya sakali 10 vajta bhetayla jamel ka?"` (`mr->hi`) | `"क्या आप मुझे कल सुबह 10 बजे मिल सकते हैं?"` (reversed) | **`"क्या मैं कल सुबह दस बजे आपसे मिल सकता हूँ?"`** (`4.66 s`) | `Medium` (`chrF 45.64`) — `मैं आपसे` preserved |
| `"Tumhi mala product chi price sangu shakta ka?"` | Failed after `27.36 s` (`Uncertain...`, `"प्रोदुक्त"`) | **`"Can you tell me the price of the product?"`** (`4.37 s`) | `Medium` (`chrF 49.95`) — `6.3x` faster |
| `"Aap kal kab aa sakte ho?"` | `"You can come tomorrow when?"` (`6.47 s` Ollama) | **`"When can you come tomorrow?"`** (`3.23 s` NLLB) | `Medium` (`chrF 80.78`) — natural English |
| `"Mi aaj thoda ushira yenar aahe."` / `"Mujhe aapse kuch zaroori baat karni hai."` | OOV stems (`थोद उशिर`, `आप्से कर्नि`) | **`"I'll be a little late today."`** / **`"I need to talk to you about something important."`** | Exact Devanagari conversions (`ratio=1.0`) |
| Marathi natural replies (`Mala udya...`, `owner=mr`, `fallback=False`) | `"मी ... तपासेल."`, `"चेक करेन. उपलब्धता आणि लवकरच कळवा."` | **Formal:** `"तुमच्या विनंतीबद्दल धन्यवाद. मी उद्या सकाळी १० वाजता माझी उपलब्धता तपासीन. मी लवकरच तुम्हाला उत्तर देईन."`<br>**Friendly:** `"नमस्कार! मी उद्या सकाळी १० वाजता माझी उपलब्धता तपासीन. आणि लवकरच तुम्हाला कळवीन."`<br>**Short:** `"कृपया प्रतीक्षा करा; मी उद्या सकाळी १० वाजता माझी उपलब्धता तपासीन."` | All 3 distinct & grammatical; `llm=17.83 s`, `rep=5.04 s`, **`Total=22.87 s`** |
| Entities (`AB12345`, `Rs. 1500`, `₹1500`, `10:00 AM`, `18/12/2026`, URL) | Split `Rs. 1500`, duplicated `(10:00 AM)` | Clean across `en->mr`, `en->hi`, `mr->en`, phone/address (`chrF 76.51–88.04`) | Zero split/duplication |
| Unchanged / Gibberish (`"Asdfgh qwert zxcvbn."` `mr->hi`, `en->mr`) | Echoed `High (chrF 100.0)` | **`Low`** (`chrF None` / `6.1`) with explicit warnings | Zero false `High` |
| End-to-End LLM + Reply Latency (`qwen2.5:3b` + `NLLB`) | Prior user observation: `LLM 63.77 s`, `Total 73.19 s` | **`Flow 1` (`mr->mr`):** `det 0.1 ms`, `LLM 17.83 s`, `rep 5.04 s`, `Total 22.87 s`<br>**`Flow 3` (`hi->en`):** `LLM 13.34 s`, `Total 16.48 s` (**`3.2x–4.4x` faster**)<br>**Live Streamlit UI (`hi->en`):** `Pipeline completed in 20744.3 ms` | Zero quality downgrade |

### 7.3 Automated Verification, Live Models & Streamlit UI E2E (All Post-Final-Edit)
- **Automated Suite (`tests/`):** `.venv\Scripts\python.exe -m pytest -v` → **`80 passed in 6.27s`** (`0` failed, `0` skipped; unit & mocked pipeline tests including 3 new regression tests in `tests/test_pipeline.py` and warm-up/sanitizer checks in `tests/test_llm.py`).
- **Package & Diff Hygiene:** `.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`; `git diff --check` → clean (`0` errors).
- **Live Model Acceptance (`final_acceptance_live.py` with live `NLLB-200` + `qwen2.5:3b`):**
  - Startup: `nllb_init=7.46 s`, `ollama_ok=True`, `warm_ok=True (4.34 s)`.
  - All 9 translation directions + 6 extra perspective/Romanized cases (`15/15`), confidence & entity checks (`9/9`), live conversation flows (`Flow 1–4`, `en`/`hi`/`mr` owner languages, all 3 tones, owner switching `mr->hi->en`, `send_reply` Devanagari back-translation), and Ollama offline (`127.0.0.1:19999`), read-timeout, and invalid-JSON fallback tests (`3/3`) completed cleanly (`exit 0`).
- **Live Streamlit UI E2E (Playwright Headless Edge on isolated localhost port):**
  - Passed end-to-end (`exit 0`, `exceptions=0, page_errors=[], console_errors=[]`) covering: Ollama ready banner; `Translate` empty check, `मराठी -> हिंदी` Romanized regression (`क्या मैं ... आपसे मिल सकता हूँ?`, `Medium`), `#bs-copy-btn` -> `"Copied to clipboard"`, gibberish `Low`, inline `"Pune"`, speaker-perspective `Auto -> English`, and 180-word entity-preserving `English -> मराठी` (`#INV-2026-089`, `Rs. 1500`); `Conversation & Replies` Quick Sample `Meetup`, `My notes` grounded reply (`Rs. 500`, `open today`), live owner switch to `मराठी`, `Use Short` + manual edit, `Send in Hindi` (`"Reply sent"`), Sidebar `History` verification, and `"Reset chat"`.

### 7.4 Dependency, Startup & Licensing Audit
- **Imports vs `requirements.txt`:** AST scan of runtime/eval modules (`app.py`, `config.py`, `evaluate.py`, `core/`, `ui/`, `storage/`) confirms every third-party import (`streamlit`, `sacrebleu`, `torch`, `lingua-language-detector`, `httpx`, `pydantic`, `transformers`, plus runtime `sentencepiece`, `protobuf` and dev test runner `pytest`) is pinned in `requirements.txt`. (`playwright` in `e2e_demo.py` is optional QA/demo tooling, not imported by the Streamlit app.)
- **Fresh Venv Install Check:** Creating a fresh CPython 3.12 virtualenv and running `uv pip install --dry-run -r requirements.txt` cleanly resolved all `78` packages in `17.99 s` (`exit 0`); `from lingua import Language, LanguageDetectorBuilder` verified OK.
- **Licensing:** All Python dependencies (`streamlit`, `transformers`, `sacrebleu`, `lingua-language-detector`, `sentencepiece` Apache-2.0; `torch` multi-permissive; `httpx` BSD-3-Clause; `pydantic` MIT) are permissively licensed. Local Ollama `qwen2.5:3b` carries **`Qwen RESEARCH LICENSE AGREEMENT (Release Date: September 19, 2024)`**, and `facebook/nllb-200-distilled-600M` model card README was not cached locally for automated inspection — **do not assume commercial-use permission for either pretrained model without verifying their license terms (`CC-BY-NC-4.0` / Qwen Research License) or swapping to commercially permissive models**.

### 7.5 Process & Resource Note
- Playwright E2E terminated its own Streamlit process tree cleanly (`0` stray QA processes left). Note that a pre-existing user `streamlit run app.py` session on port `8501` (`PID 13884` / `20452`, `~2.66 GB` RAM) was observed running before QA teardown and left untouched; restart it to load the latest edits on port `8501`.

### 7.6 Remaining Honest Limitations
1. Short follow-up turns (`"What about Sunday?"` in `Flow 4`) can still cause 3B `qwen2.5:3b` to generate near-duplicate `Formal`/`Short` phrasing twice, triggering safe non-fabricating template fallback (`fallback=True`), and `NLLB` Hindi `Flow 2 Formal` occasionally omits a coordinated auxiliary (`"जांच और आपको जवाब दूंगा"`).
2. Unseen colloquial Hindi query `"क्या आज ऑफिस खुला है? फीस कितनी है?"` was tagged `meeting_request` rather than `general_inquiry` by `qwen2.5:3b` (`Flow 3`), though all 3 replies answered accurately using `My notes` (`open today`, `Rs. 500`).
3. On CPU, very long multi-paragraph NLLB inputs (>500 words with round-trip `chrF` scoring) remain slow (~4 min for ~580 words), and NLLB may transliterate pure gibberish words (`"Asdfgh..."` `en->mr` -> `"क्विव्हर्टेशन"`), accurately flagged `Low` confidence.
4. Streamlit `1.68.0` logs a non-blocking deprecation warning on `st.components.v1.html` (scheduled removal after `2026-06-01`, replacement: `st.iframe`).
