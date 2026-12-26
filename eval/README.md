# MiniGLM-7M evaluation

## Golden set — `golden_qa.jsonl`
100 short-answer questions grounded in **AIA Engineering Limited Annual Report FY2024-25** (321 pages),
built from the plain PyMuPDF extraction (`data/processed/raw_pages_plain.json`).

| Category | Questions |
|---|---|
| company | 15 |
| financials | 20 |
| governance | 12 |
| brsr | 20 |
| operations | 8 |
| notes | 25 |

Each item: `id, category, unit, type, question, answer, aliases, distractors [3], evidence {page, quote}`.
- `build_golden.py` builds the file and enforces: hint exists on the cited page, quote is a verbatim
  whitespace-normalized window, gold answer/alias appears in that quote, distractors are other real answers
  from the same unit pool (deterministic, seed 1337).
- `verify_golden.py` independently re-checks all 100 items against the raw page text (all checks pass).

## Protocols (`run_eval.py`)
- **A. Closed-book free-form QA**: `Question: {q}\nAnswer: `, max 24 new tokens; greedy (primary) and
  sampled (T=0.7, top-k 50). Metrics: normalized Exact Match, Contains-Match (token-boundary for numbers),
  Token F1, hallucination rate (1 − contains).
- **B. 4-way multiple choice**: gold + 3 same-unit distractors, order shuffled deterministically; option scored by
  teacher-forced NLL (raw sum and length-normalized); chance = 25%.
- **C. Teacher-forced answer recall**: gold-answer NLL conditioned on the question vs `Answer: ` only
  (context gain in nats/token).
- **D. Open-book control**: gold evidence quote prepended as `Context:` — tests copying/reading.
- **E. Language modelling**: 17 held-out chunks (1025-token windows), NLL / ppl / bits-per-byte + loop scaling 1–4.
- **F. Memorization vs generalization**: first 64 tokens → predict next 64; 17 train chunks vs 17 val chunks
  (next-64 token accuracy, exact match, edit similarity).

## Run
```sh
.venv/bin/python eval/build_golden.py
.venv/bin/python eval/verify_golden.py
.venv/bin/python eval/run_eval.py      # writes eval/reports/{mini-glm-7m-eval.md,.json,predictions.jsonl}
```

## Results (MiniGLM-7M, final.pt step 1200, seed 42)
| Metric | Value |
|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) |
| Free-form Contains-Match (greedy) | **1.0%** (1/100, 95% CI 0.2–5.5%) |
| Token F1 (greedy) | **0.014** |
| Hallucination rate (greedy) | **99.0%** |
| Sampled (T=0.7, top-k 50) contains / F1 | **1.0% / 0.026** |
| Multiple choice (length-normalized) | **27.0%** (27/100, 95% CI 19.3–36.4%) — chance 25%, p = 0.358 |
| Multiple choice (raw log-lik) | **26.0%** (26/100) |
| Open-book contains / F1 | **0.0% / 0.014** |
| Answer NLL cond / uncond (nats/token) | **5.845 / 5.956** → answer ppl 183.3 |
| Context gain from question | **+0.111 nats/token** (positive on 55% of questions) |
| Held-out val loss / ppl / bits-per-byte | **2.8957 / 18.10 / 1.0194** (4.098 bytes/token) |
| Loop ppl (1 / 2 / 3 / 4) | 26.51 / 18.89 / 18.10 / 19.81 |
| Next-64 token accuracy (train / val) | **94.0% / 48.4%** (edit sim 0.878 / 0.351) |

**Honest conclusion:** MiniGLM-7M is a good *document compressor / text continuer* (1.02 bits/byte
on held-out text; strong recitation on seen text), but it is **not** a question-answering model:
zero exact matches, 27% MC accuracy not distinguishable from 25% chance (p = 0.36), and even with the gold
quote in the prompt it cannot copy the answer. Base-model completion pretraining on one PDF does not
create instruction-following or retrieval skills. Next step if QA is the goal: fine-tune on synthetic
QA pairs + retrieval-style prompting.


## SFT comparison — base vs closed-book SFT (same golden 100)

| Metric | Base `mini-glm-7m` | SFT `mini-glm-7m-sft` | Δ |
|---|---|---|---|
| Free-form EM (greedy) | 0.0% | 0.0% | 0 |
| Contains-match (greedy) | 1.0% | 0.0% | −1.0 pp |
| Token F1 (greedy) | 0.014 | **0.038** | +0.024 |
| Sampled contains / F1 | 1.0% / 0.026 | 0.0% / 0.017 | − |
| 4-way MC (length-norm) | 27.0% (p=0.358) | **32.0%** (p=0.069) | +5 pp |
| 4-way MC (raw log-lik) | 26.0% | **30.0%** | +4 pp |
| Open-book contains / F1 | 0.0% / 0.014 | 0.0% / 0.046 | F1 +0.032 |
| Answer NLL cond / uncond | 5.845 / 5.956 | **4.995 / 5.233** | −0.85 / −0.72 |
| Answer ppl (cond) | 183.3 | **98.9** | 1.85× lower |
| Context gain (nats/token) | +0.111 (55%) | **+0.237 (66%)** | +0.126 |
| Held-out LM ppl | **18.10** | 20.20 | +2.1 (forgetting) |
| Next-64 token acc train / val | 94.0% / 48.4% | 95.7% / 47.9% | ≈ |

Dev-82 (same distribution as SFT train): EM/contains **11.0%** at step 360.
Honest interpretation: SFT learns the answer format and shifts probability mass toward correct answers
(F1, answer NLL, MC borderline), but it does **not** unlock free-form recall of unseen golden facts —
those answers were deliberately excluded from SFT training (no leakage), and a 7M model can't infer them.
Reports: `mini-glm-7m-sft-eval.md`, `mini-glm-7m-sft-eval-predictions.jsonl`.


## Combined SFT (rule 738 + DataDesigner 352 = 1,090 train / 121 dev) — golden-100 results

| Metric | Base | SFT rule-only | **SFT combined** |
|---|---|---|---|
| EM (greedy) | 0.0% | 0.0% | 0.0% |
| Contains (greedy) | 1.0% | 0.0% | 0.0% |
| Token F1 (greedy) | 0.014 | 0.038 | **0.068** |
| Sampled contains / F1 | 1.0% / 0.026 | 0.0% / 0.017 | 0.0% / **0.043** |
| MC norm (p vs 25%) | 27.0% (.358) | 32.0% (.069) | 31.0% (.104) |
| MC raw | 26.0% | 30.0% | **36.0%** |
| Open-book contains / F1 | 0.0% / 0.014 | 0.0% / 0.046 | **1.0% / 0.054** |
| Answer NLL cond / uncond | 5.845 / 5.956 | 4.995 / 5.233 | **3.864 / 4.665** |
| Answer ppl (cond) | 183.3 | 98.9 | **37.35** |
| Context gain (nats/tok, % pos) | +0.111 (55%) | +0.237 (66%) | **+0.800 (81%)** |
| Held-out LM ppl | 18.10 | 20.20 | 20.28 |

Dev (same distribution): rule-dev 82 → 6.1% EM/contains; DD-dev 39 → 0% EM / 2.6% contains; combined-dev 121 → 4.1% EM / 5.0% contains.
Reports: `mini-glm-7m-sft-dd-eval.md`, `mini-glm-7m-sft-dd-eval-predictions.jsonl`. Model: `models/mini-glm-7m-sft-dd/`.


## Scaled 15M model + 2× QA data (1,425 train / 158 dev = 820 rule + 763 DataDesigner) — golden-100

| Metric | Base 7M | SFT 7M combined | **SFT 15M combined15** |
|---|---|---|---|
| Params | 7.02M | 7.02M | **16.92M** |
| Dev EM / contains | — | 4.1% / 5.0% | **17.1% / 17.1%** |
| Golden EM | 0.0% | 0.0% | 0.0% |
| Golden contains / F1 | 1.0% / 0.014 | 0.0% / 0.068 | **1.0% / 0.065** |
| MC norm (p vs 25%) | 27.0% (.358) | 31.0% (.104) | **33.0% (.0446)** |
| MC raw | 26.0% | 36.0% | 33.0% |
| Answer NLL cond / uncond | 5.845 / 5.956 | 3.864 / 4.665 | **3.741 / 4.709** |
| Answer ppl (cond) | 183.3 | 37.35 | **32.13** |
| Context gain (nats/tok) | +0.111 | +0.800 | **+0.968** |
| Held-out LM ppl | 18.10 | 20.28 | 24.93 |

Reports: `mini-glm-15m-sft-eval.md`, `mini-glm-15m-sft-eval-predictions.jsonl`. Model: `models/mini-glm-15m-sft/`.
