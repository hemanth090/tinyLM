# mini-glm-7m — Golden QA Evaluation Report

- Model: **mini-glm-7m**, 7,016,963 params, checkpoint `models/mini-glm-7m-sft/final.pt` (step 360)
- Device: `mps` · golden set: **100** questions (verified against raw PDF pages) · seed 42
- Prompt template: `Question: {question}\nAnswer: ` · max 24 new tokens · greedy primary

## Headline (100 questions, 95% Wilson CI)

| Metric | Value | 95% CI | Note |
|---|---|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | normalized exact |
| Free-form Contains-Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | gold alias appears in first line |
| Token F1 (greedy) | **0.038** | — | SQuAD-style |
| Hallucination rate (greedy) | **100.0%** | — | 1 − contains-match |
| Sampled (T=0.7, top-k 50) contains / F1 | **0.0% / 0.017** | — | secondary decoding check |
| Multiple choice accuracy (length-normalized) | **32.0%** (32/100) | [0.2367, 0.4166] | chance 25% · one-sided binomial p = 0.069349 |
| Multiple choice accuracy (raw log-lik sum) | **30.0%** (30/100) | [0.2189, 0.3959] | chance 25% |
| Open-book contains / F1 (gold quote in prompt) | **0.0% / 0.046** | — | copying control |
| Teacher-forced answer NLL (conditioned / unconditional) | **4.995 / 5.233** nats/token | — | answer ppl 98.87 |
| Context gain from question (nats/token) | **+0.2374** | — | positive in 66.0% of questions |

## By category

| Category | n | EM | Contains | F1 | Halluc. | MC acc (norm) | MC acc (raw) | Open-book contains | Answer NLL cond | Answer NLL uncond |
|---|---|---|---|---|---|---|---|---|---|---|
| brsr | 20 | 0.0% | 0.0% | 0.076 | 100.0% | 35.0% | 30.0% | 0.0% | 4.64 | 4.27 |
| company | 15 | 0.0% | 0.0% | 0.022 | 100.0% | 46.7% | 53.3% | 0.0% | 5.45 | 5.69 |
| financials | 20 | 0.0% | 0.0% | 0.058 | 100.0% | 25.0% | 25.0% | 0.0% | 5.13 | 5.71 |
| governance | 12 | 0.0% | 0.0% | 0.007 | 100.0% | 41.7% | 16.7% | 0.0% | 4.85 | 5.31 |
| notes | 25 | 0.0% | 0.0% | 0.030 | 100.0% | 32.0% | 36.0% | 0.0% | 3.95 | 4.23 |
| operations | 8 | 0.0% | 0.0% | 0.000 | 100.0% | 0.0% | 0.0% | 0.0% | 8.17 | 8.60 |
## Held-out language modelling (17 val chunks, 1025-token windows)

- Val loss **3.0059** nats/token · **ppl 20.2** · **1.0582 bits/byte** (4.098 bytes/token)
- Loop scaling ppl: loops=1: 31.101, loops=2: 21.494, loops=3: 20.204, loops=4: 22.156
- Supervised token accuracy on the golden set (teacher-forced answer NLL target, not a tuned metric): see below.

## Memorization vs generalization (prefix 64 tokens → predict next 64)

| Split | Chunks | Next-64 token accuracy | Exact match | Edit similarity |
|---|---|---|---|---|
| train | 17 | 95.7% | 23.5% | 0.931 |
| val | 17 | 47.9% | 0.0% | 0.349 |

## Examples — greedy free-form answers

### Correct (contains gold)


### Failures

- **q001** [company] Q: What is the Corporate Identity Number (CIN) of the listed entity?  
  gold: `L29259GJ1991PLC015182` · model: `1,30, and

The Managing Directoruntary of the respective respective respective category of the Company is given`
- **q002** [company] Q: What is the BSE script code of AIA Engineering Limited?  
  gold: `532683` · model: `1, 5)

The Board of Directors of the Company have obtained all such sales for appointment / Non-Executive`
- **q003** [company] Q: What is the NSE symbol of the Company?  
  gold: `AIAENG` · model: `1,75,000 for: If not, provide details in Physical Production of the GHG emissions. The`
- **q004** [company] Q: On what date was the Company incorporated (BRSR disclosure)?  
  gold: `11/03/1991` · model: `1,70,000 (3)

No to Inputation and updated by the Board of Directors viz`
- **q005** [company] Q: What is the PIN code of the Company's registered office in Ahmedabad?  
  gold: `382415` · model: `10,, IV ROUCTION CORPORATE GOVERNANCE: The Board`

## Limitations / honesty notes

- MiniGLM-7M is a base completion model trained on one annual report; it was **not** instruction-tuned, so `Question: … Answer:` is out-of-distribution prompting. Near-zero QA accuracy is the expected honest result, not a harness bug.
- Distractors for multiple choice are other real gold answers from the same answer unit/type pool (numeric vs percent vs text); this checks discrimination against real document facts, not adversarially hard near-misses.
- Closed-book numbers use greedy decoding for determinism; sampled results are reported separately. Open-book uses the gold evidence quote and measures copying/reading rather than recall.
- Token NLL uses the model's own 4,096-vocab BPE; bits/byte accounts for bytes per token on the validation chunks.
- Full per-question outputs: `eval/reports/mini-glm-7m-sft-eval-predictions.jsonl`. JSON metrics: `eval/reports/mini-glm-7m-sft-eval.json`. Runtime: 32.7 s.
