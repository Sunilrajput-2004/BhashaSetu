# BhashaSetu — AI Multilingual Communication Assistant

BhashaSetu is a general-purpose AI Multilingual Communication Assistant (**"Koi bhi use kar paye"**) designed for everyone — students, friends, families, working professionals, and small businesses. Anyone can send a message in **Marathi**, **Hindi**, **English**, or **mixed-language** sentences (with safe checks for Romanized Marathi/Hindi), and BhashaSetu translates it directly into the language you read in while drafting editable replies — 100% locally and offline after initial model download, with zero paid APIs.

It runs in **General Mode** out of the box (handling everyday chats, study/work follow-ups, greetings, meeting/call requests, help requests, travel questions, complaints, and thanks naturally without inventing specifics) with optional **My notes** that inject relevant known facts only when provided. Signature and **My notes** are empty by default.

---

## Architecture

BhashaSetu uses an **English-pivot + human-in-the-loop** pipeline so small local LLMs never struggle with Marathi generation:

```mermaid
flowchart LR
    C["Incoming Message (mr / hi / en / Mixed / Romanized)"] --> D["pipeline.py + detect.py: Sentence-Level Lang Detection"]
    D --> TR1["translate.py: Direct Per-Lang Translation + Domain Glossary -> English Pivot"]
    D --> TR2["translate.py: Direct Per-Lang Translation -> Reader Language ('I read messages in')"]
    TR1 --> GUARD["pipeline.py: Multi-Phrase Ack & Romanized Guards"]
    GUARD --> RAG["rag.py: Optional 'My notes' (top-2 + stemming)"]
    RAG --> LLM["llm.py: Ollama qwen2.5:3b Strict JSON (General Mode)"]
    LLM --> TR3["translate.py: Sentence-Safe Batch + Marathi/Hindi Post-Edit"]
    TR3 --> UI["app.py: Pick/Edit Reply + 'Reply in' Target + Send Lock"]
    UI --> TR4["translate.py: Edited Reply -> Sender's Language"]
    UI --> DB["storage/db.py: SQLite Per-Message History (data/chat.db)"]
    TR4 --> OUT["Sent Reply + Reader Reference"]
```

### Key Design Choices
- **General-Purpose English-Pivot Reasoning:** `qwen2.5:3b` runs locally via Ollama to classify `intent` (`greeting`, `meeting_request`, `help_request`, `general_inquiry`, `complaint`, `thanks`, `acknowledgement`), `sentiment`, and `urgency`, and draft 3 English replies (`Formal`, `Friendly`, `Short`). If optional **My notes** are empty or unrelated, the LLM responds naturally without inventing schedules, prices, addresses, or commitments. Optional **My signature** is blank by default so personal chats never force a sign-off unless you set one.
- **Mixed-Language Support:** Multi-language messages such as `"Hi, मला उद्या भेटायचं आहे. Are you free in the evening?"` are split into sentences, detected per sentence, translated from each segment's own language into a coherent English pivot, displayed as `"Mixed: Marathi + English"` in **Translation & insights**, and prefilled into a **Reply in** target selector cleanly.
- **Entity Protection & Direct 6-Direction Translation:** `core/text_prep.py` + `core/translate.py` translate directly across `EN ↔ HI`, `EN ↔ MR`, and `HI ↔ MR` via `facebook/nllb-200-distilled-600M`, mask dates, times (`6 PM`), currencies, phones, URLs, emails, and IDs (`#ORD-4052`, `INV-2026-089`) cleanly without eating trailing punctuation, retry/recover dropped placeholders, normalize Devanagari numerals into English outputs, and include a standalone offline **Translate** tab that skips identical source/target languages immediately.
- **Safe Draft State & Send Protection:** Versioned Streamlit editor state guarantees fresh drafts across every new analysis, tone switch (`Formal` / `Friendly` / `Short`), card click, and **History** reload while preserving manual edits across secondary controls (`Reply in`). `storage/db.py` persists full session payloads in SQLite (`data/chat.db`) with idempotent double-send guards.
- **Honest Romanized Safety:** Clear Romanized messages show `"Translation confidence: Approximate"`, while uncertain Romanized Marathi inputs conservatively abstain and ask the sender to rephrase in Devanagari script or clear English instead of guessing.

---

## Setup & Installation (Python 3.12 + CPU)

> **Prerequisites:** Python 3.12 and [Ollama](https://ollama.com/) installed locally.

1. **Create and activate the Python 3.12 virtual environment:**
   ```powershell
   cd BhashaSetu
   .\.venv\Scripts\Activate.ps1
   ```
   *(If setting up from scratch: `py -3.12 -m venv .venv`, activate it, then install dependencies via `pip install -r requirements.txt`.)*

2. **Start Ollama and pull the local LLM (in a separate terminal):**
   ```powershell
   ollama serve
   ollama pull qwen2.5:3b
   ```

3. **Run the Streamlit app:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   > On the very first run, HuggingFace downloads `facebook/nllb-200-distilled-600M` (~2.4 GB) once into the local cache. Subsequent runs work offline.

---

## Testing & Evaluation

### Unit & Integration Tests (`pytest`)
All LLM and NLLB calls are mocked in `tests/` so the full suite runs offline in seconds:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Covers `core/detect.py`, `core/rag.py` (optional notes + stemming), `core/llm.py` (general prompt rules, JSON validation/retry/Devanagari guard, follow-up memory gating), `core/pipeline.py` (mixed-language handling, multi-phrase ack fast-path, Romanized guard, `DOMAIN_GLOSSARY`, Marathi post-editing), `storage/db.py` (clickable history & idempotent outbound saves), `evaluate.py`, and an end-to-end Streamlit `AppTest` smoke test.

### Offline Evaluation CLI (`evaluate.py`)
Evaluate detection accuracy (Devanagari + Romanized), Devanagari-to-English `sacrebleu` `chrF`/`BLEU`, stratified 15-row intent accuracy, and per-stage latency against `data/test_set.csv` (40 general messages):

```powershell
# Fast pass (detection + NLLB translation only, no Ollama required)
.\.venv\Scripts\python.exe evaluate.py --skip-llm

# Full end-to-end pass including 15 stratified Ollama LLM runs
.\.venv\Scripts\python.exe evaluate.py

# Optional: pass owner notes file or subset size
.\.venv\Scripts\python.exe evaluate.py --limit 10 --skip-llm
```

Results are written to [results/report.md](results/report.md) and [results/report.json](results/report.json).

---

## Evaluation Results

Measured on [data/test_set.csv](data/test_set.csv) (40 general labeled messages: 14 Marathi Devanagari, 6 Romanized Marathi, 10 Hindi Devanagari, 4 Romanized Hindi, 6 English) on local CPU (`qwen2.5:3b` + `facebook/nllb-200-distilled-600M`):

| Metric | Support | Result |
| :--- | :--- | :--- |
| **Language Detection (Overall)** | 40 rows | **40/40 (100.0%)** |
| — Devanagari (`mr` + `hi`) | 24 rows | **24/24 (100.0%)** (`hi`: 14/14, `mr`: 20/20 overall) |
| — Romanized (all / `mr`+`hi` only) | 16 / 10 rows | **16/16 (100.0%)** / **10/10 (100.0%)** |
| **Translation to English (`chrF`)** | 24 Devanagari rows | **54.59** (`mr`: 53.34, `hi`: 56.30) |
| **Translation to English (`BLEU`)** | 24 Devanagari rows | **34.42** (`mr`: 32.27, `hi`: 37.38) |
| **Intent Classification (`qwen2.5:3b`)** | 15 stratified rows | **12/15 (80.0%)** |

### Stage Latencies (ms, uncached inbound per message)

| Stage | Samples | Mean (ms) | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `detect` | 40 | 4.21 | 0.67 | 14.43 |
| `translate` (non-English) | 34 | 9960.55 | 8566.43 | 18876.12 |
| `llm` (`qwen2.5:3b`) | 15 | 14680.38 | 14403.82 | 22347.48 |
| `total` (full pipeline) | 15 | 24211.10 | 24921.78 | 35597.10 |

See [results/report.md](results/report.md) for the 3x3 confusion matrix, 5 worst-scoring Devanagari translations, per-intent breakdown, and mismatch analysis.

---

## Demo Script (General Sample Messages)

Try these messages in the **Incoming message** column while switching **I read messages in** in **My settings**, toggling **Default reply tone**, or adding optional context in **My notes**:

1. **Marathi (Devanagari — Meetup / Plans):**
   `तुम्ही उद्या मीटिंगला येऊ शकाल का?`
2. **Hindi (Devanagari — Tech / Study Help):**
   `मुझे आपकी मदद चाहिए, मेरा लैपटॉप चालू नहीं हो रहा।`
3. **English (Call Reschedule):**
   `Can we reschedule our call to Friday?`
4. **Mixed English + Marathi (Evening Availability):**
   `Hi, मला उद्या भेटायचं आहे. Are you free in the evening?`
5. **Marathi (Thanks / Appreciation):**
   `वेळेवर मदत केल्याबद्दल मनापासून धन्यवाद!`
6. **Multi-Phrase Acknowledgement (`haan, ok, thanks`) & Romanized Marathi (`tumhi kasa aahat` vs uncertain `mala udya sutti ghyaychi aahe`)**

---

## Known Limitations / Next Steps

- **Romanized Marathi/Hindi Inputs:** `NLLB-200` expects Devanagari (`mar_Deva`, `hin_Deva`) and cannot reliably translate Latin-transliterated text (`"tumhi kasa aahat"`). BhashaSetu currently flags a Romanized warning and prompts for Devanagari or English script. *Next step:* add offline `IndicXlit` transliteration before NLLB translation.
- **NLLB Gender / Grammatical Agreement in Marathi:** `nllb-200-distilled-600M` occasionally produces feminine agreement for neuter Marathi nouns or literal phrasing. `MARATHI_POST_EDIT_MAP` and `DOMAIN_GLOSSARY` patch known issues, while general fluency improves with dedicated Indic translation models. *Next step:* swap `NLLBTranslator` with **AI4Bharat IndicTrans2** via `BaseTranslator`.
- **CPU Inference Latency:** On a laptop CPU (16 GB RAM), uncached NLLB-200 translation averages ~2.9 s and `qwen2.5:3b` averages ~12.1 s (p95 ~18.8 s). Keeping prompts concise, skipping LLM calls on acknowledgements/Romanized inputs, and LRU translation caching help, though cold CPU inference remains measurable. *Next step:* CTranslate2/ONNX quantization or GPU/NPU execution.
- **Audio & Dense Knowledge Retrieval:** Voice notes and multi-document knowledge bases are outside the current scope. *Next step:* optional offline Whisper voice transcription and local semantic embeddings for larger **My notes** knowledge sets.
