# BhashaSetu Evaluation Report

- **Generated (UTC):** `2026-12-04T12:35:37+00:00`
- **Dataset rows evaluated:** `40`
- **Intent evaluation:** `15 stratified rows (qwen2.5:3b)`

## 1. Summary Metrics

| Metric | Result | Notes |
| :--- | :--- | :--- |
| Language detection (overall) | **40/40 (100.0%)** | mr, hi, en across Devanagari + Romanized |
| Language detection (Devanagari) | **24/24 (100.0%)** | Natural Marathi & Hindi script |
| Language detection (Romanized all) | **16/16 (100.0%)** | Indic Romanized + English (10/10 on mr/hi Romanized) |
| Translation to English (`chrF`) | **54.59** | `sacrebleu` corpus chrF on 24 Devanagari rows |
| Translation to English (`BLEU`) | **34.42** | `sacrebleu` corpus BLEU on 24 Devanagari rows |
| Intent classification | **12/15 (80.0%)** | Stratified across all intent labels |

## 2. Language Detection Breakdown & Confusion Matrix

| True Language | Correct | Total | Accuracy |
| :--- | ---: | ---: | ---: |
| `hi` | 14 | 14 | 100.0% |
| `mr` | 20 | 20 | 100.0% |
| `en` | 6 | 6 | 100.0% |

**Confusion Matrix (`true` rows x `predicted` columns):**

| True \ Pred | `hi` | `mr` | `en` |
| :--- | ---: | ---: | ---: |
| **`hi`** | 14 | 0 | 0 |
| **`mr`** | 0 | 20 | 0 |
| **`en`** | 0 | 0 | 6 |

## 3. Translation to English (Devanagari Rows)

| Source Language | Rows | Corpus chrF | Corpus BLEU |
| :--- | ---: | ---: | ---: |
| `mr` | 14 | 53.34 | 32.27 |
| `hi` | 10 | 56.30 | 37.38 |

### 5 Worst-Scoring Devanagari Translations (by sentence chrF)

| # | True -> Pred | Source Text | Reference English | Model English | chrF | BLEU |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: |
| 30 | `hi->hi` | हाँ, ठीक है। | Yes, okay. | Yes, all right. | 22.62 | 23.64 |
| 12 | `mr->mr` | वेळेवर मदत केल्याबद्दल मनापासून आभार! | Heartfelt thanks for helping on time! | Thank you so much for your timely help! | 23.02 | 5.67 |
| 26 | `hi->hi` | शिमला की यात्रा के लिए कौन सा मौसम सबसे अच्छा रहता है? | Which season is best for a trip to Shimla? | What is the best time to visit Shimla? | 27.99 | 10.73 |
| 13 | `mr->mr` | होय, नक्की चालेल. | Yes, that will definitely work. | Yes, it will work. | 30.02 | 20.55 |
| 11 | `mr->mr` | तुमचं काम खूप छान झालं, धन्यवाद! | Your work turned out really well, thank you! | You did a great job, thank you! | 30.49 | 26.71 |

## 4. Intent Classification

| Intent | Correct | Total | Accuracy |
| :--- | ---: | ---: | ---: |
| `thanks` | 3 | 3 | 100.0% |
| `general_inquiry` | 2 | 2 | 100.0% |
| `meeting_request` | 2 | 2 | 100.0% |
| `help_request` | 2 | 2 | 100.0% |
| `complaint` | 1 | 2 | 50.0% |
| `acknowledgement` | 1 | 2 | 50.0% |
| `greeting` | 1 | 2 | 50.0% |

**Intent mismatches:**

| # | Lang / Script | True | Predicted | English Pivot |
| ---: | :--- | :--- | :--- | :--- |
| 2 | `mr/devanagari` | `greeting` | `general_inquiry` | Good morning. Are you all right? |
| 9 | `mr/devanagari` | `complaint` | `help_request` | The file from yesterday hasn't been sent yet, so our work is stuck. |
| 13 | `mr/devanagari` | `acknowledgement` | `meeting_request` | Yes, it will work. |

## 5. Stage Latencies (ms)

_`total` scope: `full_pipeline_15_rows`; `translate` covers non-English rows._

| Stage | Samples | Mean (ms) | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `detect` | 40 | 4.21 | 0.67 | 14.43 |
| `translate` | 34 | 9960.55 | 8566.43 | 18876.12 |
| `llm` | 15 | 14680.38 | 14403.82 | 22347.48 |
| `total` | 15 | 24211.10 | 24921.78 | 35597.10 |
