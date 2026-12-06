# BhashaSetu — End-to-End QA & Acceptance Report

- **Project Under Test:** `C:\Users\aneka\Desktop\BhashaSetu_Fresh_Test`
- **Live URL Tested:** `http://localhost:8501` (plus isolated cold-start verification on `http://localhost:8502`)
- **Git Baseline / Branch:** `main` (`085c057 Initial release: BhashaSetu multilingual assistant`)
- **Final Verdict:** **`ACCEPTED WITH LIMITATIONS`**

---

## 1. Environment, Setup & Test Suite Verification

- **Python & Virtual Environment:** Python `3.14.5` in `C:\Users\aneka\Desktop\BhashaSetu_Fresh_Test\.venv` (`requirements.txt` pinned cleanly).
- **`pip check`:** `No broken requirements found.`
- **Automated Test Suite (`pytest`):**
  - Initial baseline run on clean clone: **`61 passed in 11.99s`** (`0` failed, `0` skipped).
  - Final run after applying the offline cache-first fix and adding a cache-loading unit test: **`62 passed in 18.00s`** (`0` failed, `0` skipped).
- **Cold Startup & Runtime Logs (`startup_8502_report.json`):**
  - Pre-fix cold startup (`streamlit run app.py --server.headless true --server.port 8502`): HTTP `/_stcore/health` ready in **`6.41s`**; full UI ready (with NLLB-200 + Ollama warm-up) in **`61.87s`**.
  - Post-fix cold startup: HTTP `/_stcore/health` ready in **`8.95s`**; full UI ready in **`52.16s`**.
  - `0` Streamlit exceptions (`[data-testid="stException"]`), `0` browser console errors, and `0` uncaught page errors.
- **CLI Evaluation Spot Check (`evaluate.py --limit 10 --skip-llm`):**
  - Executed cleanly against first `10` Devanagari Marathi rows of `data/test_set.csv` (`output-dir` redirected to scratch):
    - Detection: **`10/10` (`100.0%`)**
    - Translation (`Deva->EN`): **`chrF=58.93` | `BLEU=35.19`**
    - Stage latency means: `detect=4.5 ms`, `translate=7072.1 ms`, `total=7076.6 ms`.
- **Setup Caveats Observed:**
  - `README.md` documents Python `3.12`, whereas the active `.venv` runs Python `3.14.5`.
  - `e2e_demo.py` imports `playwright`, which is not included in `requirements.txt` and is not installed in `BhashaSetu_Fresh_Test\.venv`.

---

## 2. Translation Engine Testing (Real NLLB-200 CPU Inference)

Tested `NLLBTranslator` (`facebook/nllb-200-distilled-600M`, non-mocked) directly across all 6 language directions and edge cases (`wave_c_report.json`, model load `8.78s`):

| Case ID | Direction / Mode | Conf (chrF) | Latency (ms) | Entities / Structure | Observed Output Preview |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `mr_hi_short` | `mr -> hi` | High (`58.05`) | 3340.8 | Exact | यह कल दोपहर चलेगा। |
| `mr_hi_multi` | `mr -> hi` | High (`61.63`) | 7547.3 | Normalized `अकरा` -> `11` | नमस्कार! क्या आप कल सुबह 11 बजे मिल सकते हैं? कृपया समय पर आएं। |
| `mr_en_addr_name` | `mr -> en` | High (`66.71`) | 14128.7 | 10/10 preserved (`Rohan Kulkarni`, `Flat 402`, `Pune 411004`, `18/12/2026`, `4:45 PM`, `₹1,250`, `+91-98220-54321`) | Rohan Kulkarni address: Flat 402, Shivaji Nagar, FC Road, Pune 411004; d. 18/12/2026 on 4:45 PM ₹1,250 phone +91-98220-54321. |
| `mr_en_devanagari_digit` | `mr -> en` | Medium (`40.67`) | 5471.9 | Converted `३` -> `3` | Can I make a call on Friday afternoons at 3? |
| `hi_mr_para` | `hi -> mr` | High (`62.52`) | 10838.9 | Multi-line bullets & `6` intact | प्रकल्पाचे मुख्य मुद्दे:\n- नवीन डिझाइन आज पूर्ण झाले.\n- पुनरावलोकन बैठक संध्याकाळी 6 पूर्वी होईल. |
| `hi_en_para` | `hi -> en` | High (`67.18`) | 16238.3 | 7/7 preserved (`Priya Nair`, `#ORD-4052`, `INV-2026-089`, `04-Dec-2026`, `10:15 AM`, `₹1,500`, `9822012345`) | My name is Priya Nair #ORD-4052 (INV-2026-089). My order will arrive in ₹1,500 from 04-Dec-2026 to 10:15 AM. Contact: 9822012345. |
| `en_mr_time_punct` | `en -> mr` | High (`91.74`) | 9159.1 | Preserved `6 PM`, URL, email | कृपया 6 PM आधी उत्तर द्या. Rs. 500 किंवा $250.50 www.bhashasetu.in द्वारे पाठवा आणि support@bhashasetu.in ईमेल करा! |
| `en_hi_multi` | `en -> hi` | High (`77.3`) | 13813.2 | Preserved `5:30 PM`, `+91-98765-43210` | हैलो! Flat 12, MG Road, Pune 411001 कल 5:30 PM पर मुझसे मिलें। +91-98765-43210 पर कॉल करें। |
| `mixed_mr_en` | `auto (mr, mixed=True) -> en` | High (`100.0`) | 3142.1 | Intact | Hi, I want to see you tomorrow. Are you free in the evening? |
| `mixed_hi_mr` | `auto (mr, mixed=False) -> en` | Medium (`34.88`) | 6408.5 | Intact | Hello, I'll be back tomorrow but I have to leave early in the evening. |
| `long_500_plus_mr_en` | `mr -> en` (502 -> 670 words) | High (`73.36`) | 50256.3 | Preserved `\n\n`, bullets, date, `₹2,500`, phone | Paragraph breaks & entities intact across chunked translation |
| `unicode_eyelash` | `mr -> en` (`⏰ 🙏 ₹500`, `ऱ्य`) | Low (`17.48`) | 15218.5 | Preserved `⏰`, `🙏`, `₹500`; no crash | Sunset ⏰ and thank you 🙏 ₹500 though! Let's make it look like a matrix. |
| `zero_width_ctrl` | `mr -> en` (`\u200b`) | Low (`20.47`) | 4156.5 | Clean strip/output | Are you coming tomorrow? |
| `empty_str` / `spaces_only` | `auto` -> `en`/`hi` | High (`skipped`) | 0.0 | Safe no-op | Empty string |
| `punct_only` | `auto` -> `en` (`??? 🙏 !!! ...`) | High (`skipped`) | 1.92 | Safe no-op + short/default warnings | ??? 🙏 !!! ... |
| Same-language skips | `mr->mr`, `hi->hi`, `en->en` | Skipped (`exact=True`) | <= 1.97 | Exact pass-through | Identical input |

**Translation Quality Notes:**
- In `hi_en_para`, all entity tokens survived intact, though prepositions around masked placeholders swapped meaning slightly (`"in ₹1,500 from 04-Dec-2026 to 10:15 AM"`).
- In `en_hi_multi`, address street text (`Flat 12, MG Road, Pune 411001`) remained in Latin script.
- In `unicode_eyelash`, rare orthographic terminology (`ऱ्य जोडाक्षर`) rendered poorly (`"matrix"`) and triggered a Low-confidence (`chrF 17.5`) warning.

---

## 3. Romanized Hindi & Marathi Testing (`Ollama qwen2.5:3b` Online)

### A. Prompt Explicit Test Set (6 messages)
- **Language Detection:** `6/6` (`100%`) at `88%` confidence (`romanized_marker`).
- **Confidence Calibration:** `6/6` (`100%`) never labeled `High`.
- **Outcomes:**
  - `aap kab aaoge?` (`hi`): translated accurately -> **`When will you come?`** (`Approximate (Medium)`, `needs_clarification: false`, `18.06s`, intent `meeting_request`).
  - `mala udya yeta yeil ka?`, `tumhi kuthe aahat?`, `mala order cancel karaychi aahe`, `kal meeting kiti vajta aahe?` (`mr`), and `mujhe kal chhutti chahiye` (`hi`): all `5/6` safely **abstained** (`Approximate (Low)`, `needs_clarification: true`, `11.4s–24.8s`), requesting Devanagari or clear English instead of guessing.

### B. Full `data/romanized_eval.csv` (20 messages: 10 `hi`, 10 `mr`)
- **Language Detection:** **`20/20` (`100%`)**.
- **High-Confidence Violations:** **`0/20`** (`0%`).
- **Romanized Hindi (`10/10`):**
  - All `10/10` returned `Approximate (Medium)` (`10.5s–14.4s` per message).
  - Majority preserved core meaning (e.g., electricity bill `2450`/`600`, hall ticket server error, WiFi router red light, birthday dinner), while `3–4` rows showed time/role/lexical slips (e.g., `sham 5 baje -> 5 AM`, `dopahar 2 baje tak -> in 2 hours after noon`, `aam -> am`, `kal subah -> today`, `makaan malik Verma ji se ... mangni thi -> received ... from Mr. Verma Malik ji`).
- **Romanized Marathi (`10/10` — Major Model Limitation):**
  - `4/10` (`Vikram... Activa...`, `library che don pustake...`, `Baba sathi B.P...`, `aami 25 tarikh la...`) safely abstained (`Low`, `needs_clarification: true`), taking **`58.8s–64.5s`** per message on CPU.
  - **`6/10` did not abstain and returned `Approximate (Medium)` with severe semantic hallucinations from `qwen2.5:3b`:**
    - `"mazya don kurti ani ek blouse..."` -> `"Don Kirti and Shivun made a blouse, and it took 6 days to complete, right?"`
    - `"aaj sakalpasun building madhe pani nahiye..."` -> `"The pani in the sakalpasun building is not working today, where is the Kothrud tank and the line?"`
    - `"Neha chya lagnachi patrika..."` -> `"Neha sent a flower from her hometown today..."`
    - `"Sakharam kaka... duparcha veg dabba 12:30 wajta..."` -> `"Sakharam kaka, at 12:30 PM, you need to go to Viman Nagar from your office colleague's place."`
    - `"kal ratricha light gelyapasun... battery 20 takke..."` -> `"Today at night, the inverter stopped working and the battery is discharged for 20 minutes..."`
    - `"society cha January mahinyacha maintenance... receipt pathva."` -> `"...paid through Google Pay, receipt issued."`

---

## 4. Live Streamlit UI & End-to-End Workflows (`http://localhost:8501`)

Verified via headless Microsoft Edge (Playwright) in **Wave A (Ollama Offline)**, **Wave B (Ollama `qwen2.5:3b` Online)**, and **Targeted Isolation Checks (`verify_suspects_report.json`)**:

- **General-Purpose Mode Defaults:** Confirmed neutral labels (`My settings`, `I read messages in`, `Sender's language`, `Incoming message`, `My signature (optional)`, `My notes`), with empty default signature and notes.
- **Live Owner Preferred-Language Switching (`English` -> `हिंदी` -> `मराठी` -> `English`):**
  - On `"तुम्ही उद्या मीटिंगला येऊ शकाल का?"`:
    - `हिंदी`: updated Translation & insights (`क्या आप कल की बैठक में आ सकते हैं?`) and reply drafts in **`9.33s`** (`hi_matched: true`). (Observed minor NLLB Hindi agreement quirk in reply cards: `"बेशक, मैं कल बैठक में आ सकते हैं."` plus `qwen2.5:3b` `"on tomorrow"` wording in Friendly/Short English pivots.)
    - `मराठी`: updated Translation & insights (`High` confidence, `तुम्ही उद्या मीटिंगला येऊ शकाल का?`) and reply drafts (`"नक्कीच, मी उद्याच्या बैठकीला येऊ शकतो."`) in **`5.67s`** (`mr_matched: true`).
    - Back to `English`: updated in **`3.58s`** (`en_matched: true`).
- **Tone Card Selection & Draft Synchronization (`verify_suspects_report.json`):**
  - `Use Formal`, `Use Short`, and `Use Friendly` all updated the `.st-key-col_replies` draft box and `Selected` pill accurately (`formal_matches_card: true`, `friendly_matches_card: true`, `short_matches_card: true`).
- **Manual Editing, Signature, `My notes` Grounding, Multi-turn & History (Waves A/B):**
  - Verified manual draft edits persist across `Reply in` toggles and lock cleanly upon send (`Reply sent`).
  - Verified optional signature `"Neha"` + `"My notes"` study-group grounding without leaking notes into unrelated `"Namaste..."` greetings, multi-turn follow-up (`"What about Friday at 5 PM?"`), SQLite `History` reload (`24` test entries in Wave B, clearing unsent drafts cleanly), and post-QA restoration of `data/chat.db` (`20,480` bytes).
- **Translate Tab (`_render_translate_tab`):**
  - Verified functional with **Ollama completely offline** across all 6 directions, `Auto` detection, same-language skips, Unicode/currency/dates/phones/`@priya_n`, empty & whitespace validation (`Please enter text to translate.` in both `""` and `"   "` checks), and LRU cache speedup (`7.28s -> 0.49s`).
- **Layout, Overflow & Browser Stability:**
  - `0 px` horizontal overflow and `horizontalOverlap: false` at `1536x864` and `1280x720`; `0` console errors, `0` page errors, `0` Streamlit exceptions.
- **Minor UI Cosmetics Observed:**
  - Markdown `- ` bullets inside `<div style="white-space: pre-wrap;">` introduce extra vertical spacing.
  - When Ollama is offline on Romanized input, the warning banner repeats `"romanized text, meaning may be approximate."` twice.

---

## 5. Offline Claim & Ollama Fallback Honesty Audit

- **Initial Confirmed Defect Found:**
  - Even though the app displays `"100% offline"`, `core/translate.py` called `AutoTokenizer.from_pretrained(self.model_name)` and `AutoModelForSeq2SeqLM.from_pretrained(self.model_name)` without `local_files_only=True`.
  - When tested under blocked network (`HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:59998`, `HF_HUB_OFFLINE` unset), `NLLBTranslator()` **hung and timed out after `90.03s`** retrying `https://huggingface.co` even though the model weights were already cached locally.
- **Minimal Fix Applied (`core/translate.py` lines 96–114 & `tests/test_text_prep.py`):**
  - Updated `NLLBTranslator.__init__` to load with `local_files_only=True` first and fall back to default Hugging Face Hub download only on `(OSError, ValueError)` (incomplete/missing cache).
  - **Re-verification (`offline_test.json`):** `no_hf_offline_blocked_proxy` now passes with `returncode: 0` in **`24.82s`** (`LOAD_S=21.19 | TRANS=Will you come tomorrow?`) without setting `HF_HUB_OFFLINE=1`; `with_hf_hub_offline_1` passes in **`25.60s`** (`LOAD_S=21.97`).
  - Note: When online without `HF_HUB_OFFLINE=1`, `transformers` still spawns a non-blocking background thread (`discussions?p=0` / `refs/pr/45` safetensors check), which does not affect offline operation or block loading.
- **Ollama Availability & Fallback (`core/llm.py`):**
  - Verified online (`Ollama online · qwen2.5:3b` via `http://localhost:11434`) and offline (`Ollama offline · qwen2.5:3b`).
  - When Ollama is stopped, `Conversation & Replies` gracefully displays `"Ollama (qwen2.5:3b) is unavailable at http://localhost:11434; using safe fallback reply templates."`, generates deterministic template replies, and keeps the `Translate` tab 100% functional.
  - After first weight/model download, no external/paid cloud APIs are used (`100%` local CPU inference).

---

## 6. Security & Repository Hygiene

- **Secrets Audit:** Inspected all `32` git-tracked files (`git ls-files`); `0` API keys, tokens, credentials, or private user data found.
- **Path Portability:** Runtime Python modules resolve paths dynamically via `PROJECT_ROOT` (`Path(__file__).resolve().parent`). Two static historical report files (`results/report.json:4` and `demo/final/BhashaSetu_Final_*.md:4`) contain author workstation paths (`C:\Users\aneka\Desktop\BhashaSetu\...`).
- **`.gitignore`:** Properly excludes `.venv/`, `.env`, `*.db`, `hf_cache/`, `demo_output/`, and `demo/final/*.mp4`.
- **Working Tree Changes From This QA Pass:**
  - `M core/translate.py` (`25` insertions/modifications for offline cache-first NLLB loading)
  - `M tests/test_text_prep.py` (`+47` lines unit test `test_nllb_prefers_local_cache_before_hub_fallback`)
  - Untracked QA report: `demo/final/END_TO_END_ACCEPTANCE_REPORT.md`

---

## 7. Acceptance Decision

**Verdict: `ACCEPTED WITH LIMITATIONS`**

BhashaSetu successfully installs cleanly, passes all **62/62** `pytest` checks, runs locally without paid APIs, delivers solid entity-preserving NLLB-200 translations across all six `mr <-> hi <-> en` directions (including long `500+`-word multi-paragraph text), switches live owner languages and reply drafts accurately in Streamlit without UI errors, falls back cleanly when Ollama is offline, and (following the minimal `core/translate.py` cache-first fix) initializes cleanly offline even without `HF_HUB_OFFLINE=1`.

**Conditions / Known Limitations to Accept or Track:**
1. **Romanized Marathi & Complex Romanized Chat Reliability:** Local `qwen2.5:3b` still hallucinates on `6/10` multi-clause Romanized Marathi rows (`data/romanized_eval.csv`) while labeling them `Approximate (Medium)`, and CPU abstention checks take up to ~`64s`. Users should rely on Devanagari or English for critical Romanized Marathi messages.
2. **CPU Latency & Minor Phrasing/Agreement Quirks:** NLLB + `qwen2.5:3b` CPU turn latency ranges ~`3–25s` (~`50s` for `500+` words); minor Hindi plural/preposition slips occur in edge outputs (`मैं ... सकते हैं`, `in ₹1,500`, mixed-script street names).
3. **Environment & Helper Packaging Notes:** Merge/commit the local `core/translate.py` + `tests/test_text_prep.py` fix, align `README.md` Python version note (`3.12` vs `3.14.5`) and `e2e_demo.py`'s optional Playwright dependency note.
