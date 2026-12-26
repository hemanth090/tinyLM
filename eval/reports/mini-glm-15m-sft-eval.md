# mini-glm-15m — Golden QA Evaluation Report

- Model: **mini-glm-15m**, 16,915,586 params, checkpoint `models/mini-glm-15m-sft/final.pt` (step 720)
- Device: `mps` · golden set: **100** questions (verified against raw PDF pages) · seed 42
- Prompt template: `Question: {question}\nAnswer: ` · max 24 new tokens · greedy primary

## Headline (100 questions, 95% Wilson CI)

| Metric | Value | 95% CI | Note |
|---|---|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | normalized exact |
| Free-form Contains-Match (greedy) | **1.0%** (1/100) | [0.0018, 0.0545] | gold alias appears in first line |
| Token F1 (greedy) | **0.065** | — | SQuAD-style |
| Hallucination rate (greedy) | **99.0%** | — | 1 − contains-match |
| Sampled (T=0.7, top-k 50) contains / F1 | **0.0% / 0.032** | — | secondary decoding check |
| Multiple choice accuracy (length-normalized) | **33.0%** (33/100) | [0.2456, 0.4269] | chance 25% · one-sided binomial p = 0.044596 |
| Multiple choice accuracy (raw log-lik sum) | **33.0%** (33/100) | [0.2456, 0.4269] | chance 25% |
| Open-book contains / F1 (gold quote in prompt) | **0.0% / 0.042** | — | copying control |
| Teacher-forced answer NLL (conditioned / unconditional) | **3.741 / 4.709** nats/token | — | answer ppl 32.13 |
| Context gain from question (nats/token) | **+0.9680** | — | positive in 79.0% of questions |

## By category

| Category | n | EM | Contains | F1 | Halluc. | MC acc (norm) | MC acc (raw) | Open-book contains | Answer NLL cond | Answer NLL uncond |
|---|---|---|---|---|---|---|---|---|---|---|
| brsr | 20 | 0.0% | 0.0% | 0.087 | 100.0% | 35.0% | 35.0% | 0.0% | 3.66 | 4.57 |
| company | 15 | 0.0% | 6.7% | 0.057 | 93.3% | 40.0% | 46.7% | 0.0% | 4.18 | 5.13 |
| financials | 20 | 0.0% | 0.0% | 0.125 | 100.0% | 35.0% | 20.0% | 0.0% | 3.57 | 4.41 |
| governance | 12 | 0.0% | 0.0% | 0.039 | 100.0% | 50.0% | 41.7% | 0.0% | 3.26 | 3.85 |
| notes | 25 | 0.0% | 0.0% | 0.036 | 100.0% | 24.0% | 36.0% | 0.0% | 3.44 | 4.78 |
| operations | 8 | 0.0% | 0.0% | 0.000 | 100.0% | 12.5% | 12.5% | 0.0% | 5.21 | 6.06 |
## Held-out language modelling (17 val chunks, 1025-token windows)

- Val loss **3.2162** nats/token · **ppl 24.93** · **1.1787 bits/byte** (3.936 bytes/token)
- Loop scaling ppl: loops=1: 27.863, loops=2: 24.932, loops=3: 27.211, loops=4: 31.194
- Supervised token accuracy on the golden set (teacher-forced answer NLL target, not a tuned metric): see below.

## Memorization vs generalization (prefix 64 tokens → predict next 64)

| Split | Chunks | Next-64 token accuracy | Exact match | Edit similarity |
|---|---|---|---|---|
| train | 17 | 98.0% | 52.9% | 0.874 |
| val | 17 | 47.7% | 0.0% | 0.369 |

## Examples — greedy free-form answers

### Correct (contains gold)

- **q008** [company] Q: On what date was the Annual General Meeting scheduled?  
  gold: `15 September, 2025` · model: `Monday, 15 September, 2025

Regess Quarter

Gr. Positive

B`

### Failures

- **q001** [company] Q: What is the Corporate Identity Number (CIN) of the listed entity?  
  gold: `L29259GJ1991PLC015182` · model: `Number of days of Directors

Number of days of Directors The company have no complaint in listed entities/`
- **q002** [company] Q: What is the BSE script code of AIA Engineering Limited?  
  gold: `532683` · model: `23 May, 2025

Three Note 3(a)

Thendment in Lakhs

`
- **q003** [company] Q: What is the NSE symbol of the Company?  
  gold: `AIAENG` · model: `the ‘G’), who not proceed to the NGRBC

The Company is a`
- **q004** [company] Q: On what date was the Company incorporated (BRSR disclosure)?  
  gold: `11/03/1991` · model: `12 September, 2024

The Company has amended the Investor Education of Women Stock Exchanges 2`
- **q005** [company] Q: What is the PIN code of the Company's registered office in Ahmedabad?  
  gold: `382415` · model: `the year ended 31 March, 2025

Those members’s Management

Tonsolidated AIA Engineering Limited`

## Limitations / honesty notes

- MiniGLM-7M is a base completion model trained on one annual report; it was **not** instruction-tuned, so `Question: … Answer:` is out-of-distribution prompting. Near-zero QA accuracy is the expected honest result, not a harness bug.
- Distractors for multiple choice are other real gold answers from the same answer unit/type pool (numeric vs percent vs text); this checks discrimination against real document facts, not adversarially hard near-misses.
- Closed-book numbers use greedy decoding for determinism; sampled results are reported separately. Open-book uses the gold evidence quote and measures copying/reading rather than recall.
- Token NLL uses the model's own 4,096-vocab BPE; bits/byte accounts for bytes per token on the validation chunks.
- Full per-question outputs: `eval/reports/mini-glm-15m-sft-eval-predictions.jsonl`. JSON metrics: `eval/reports/mini-glm-15m-sft-eval.json`. Runtime: 62.3 s.
