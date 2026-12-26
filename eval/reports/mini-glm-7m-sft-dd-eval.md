# mini-glm-7m — Golden QA Evaluation Report

- Model: **mini-glm-7m**, 7,016,963 params, checkpoint `models/mini-glm-7m-sft-dd/final.pt` (step 360)
- Device: `mps` · golden set: **100** questions (verified against raw PDF pages) · seed 42
- Prompt template: `Question: {question}\nAnswer: ` · max 24 new tokens · greedy primary

## Headline (100 questions, 95% Wilson CI)

| Metric | Value | 95% CI | Note |
|---|---|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | normalized exact |
| Free-form Contains-Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | gold alias appears in first line |
| Token F1 (greedy) | **0.068** | — | SQuAD-style |
| Hallucination rate (greedy) | **100.0%** | — | 1 − contains-match |
| Sampled (T=0.7, top-k 50) contains / F1 | **0.0% / 0.043** | — | secondary decoding check |
| Multiple choice accuracy (length-normalized) | **31.0%** (31/100) | [0.2278, 0.4063] | chance 25% · one-sided binomial p = 0.103787 |
| Multiple choice accuracy (raw log-lik sum) | **36.0%** (36/100) | [0.2727, 0.4576] | chance 25% |
| Open-book contains / F1 (gold quote in prompt) | **1.0% / 0.054** | — | copying control |
| Teacher-forced answer NLL (conditioned / unconditional) | **3.864 / 4.665** nats/token | — | answer ppl 37.35 |
| Context gain from question (nats/token) | **+0.8004** | — | positive in 81.0% of questions |

## By category

| Category | n | EM | Contains | F1 | Halluc. | MC acc (norm) | MC acc (raw) | Open-book contains | Answer NLL cond | Answer NLL uncond |
|---|---|---|---|---|---|---|---|---|---|---|
| brsr | 20 | 0.0% | 0.0% | 0.083 | 100.0% | 25.0% | 25.0% | 0.0% | 3.45 | 4.03 |
| company | 15 | 0.0% | 0.0% | 0.067 | 100.0% | 40.0% | 46.7% | 6.7% | 4.39 | 5.29 |
| financials | 20 | 0.0% | 0.0% | 0.111 | 100.0% | 35.0% | 25.0% | 0.0% | 3.73 | 4.83 |
| governance | 12 | 0.0% | 0.0% | 0.074 | 100.0% | 33.3% | 50.0% | 0.0% | 3.31 | 4.02 |
| notes | 25 | 0.0% | 0.0% | 0.027 | 100.0% | 32.0% | 48.0% | 0.0% | 3.62 | 4.36 |
| operations | 8 | 0.0% | 0.0% | 0.042 | 100.0% | 12.5% | 12.5% | 0.0% | 5.85 | 6.58 |
## Held-out language modelling (17 val chunks, 1025-token windows)

- Val loss **3.0094** nats/token · **ppl 20.28** · **1.0595 bits/byte** (4.098 bytes/token)
- Loop scaling ppl: loops=1: 31.434, loops=2: 21.592, loops=3: 20.276, loops=4: 22.187
- Supervised token accuracy on the golden set (teacher-forced answer NLL target, not a tuned metric): see below.

## Memorization vs generalization (prefix 64 tokens → predict next 64)

| Split | Chunks | Next-64 token accuracy | Exact match | Edit similarity |
|---|---|---|---|---|
| train | 17 | 95.7% | 17.6% | 0.908 |
| val | 17 | 47.1% | 0.0% | 0.353 |

## Examples — greedy free-form answers

### Correct (contains gold)


### Failures

- **q001** [company] Q: What is the Corporate Identity Number (CIN) of the listed entity?  
  gold: `L29259GJ1991PLC015182` · model: `Monday, 15 September, 2025 at 11.00 a.m.

Annexure A

T`
- **q002** [company] Q: What is the BSE script code of AIA Engineering Limited?  
  gold: `532683` · model: `20,000

Mr) 

Mr) TIf you you you you you you`
- **q003** [company] Q: What is the NSE symbol of the Company?  
  gold: `AIAENG` · model: `6.50 Lakhs

The Company has implemented an understanding that transactions that the Company does not have any complaint`
- **q004** [company] Q: On what date was the Company incorporated (BRSR disclosure)?  
  gold: `11/03/1991` · model: `9 October, 2001

The Company has carried out an order to capital expenditure is sufficient and sufficient into the work`
- **q005** [company] Q: What is the PIN code of the Company's registered office in Ahmedabad?  
  gold: `382415` · model: `2021

The Company has a fair approximself for set out of the business by the Company`

## Limitations / honesty notes

- MiniGLM-7M is a base completion model trained on one annual report; it was **not** instruction-tuned, so `Question: … Answer:` is out-of-distribution prompting. Near-zero QA accuracy is the expected honest result, not a harness bug.
- Distractors for multiple choice are other real gold answers from the same answer unit/type pool (numeric vs percent vs text); this checks discrimination against real document facts, not adversarially hard near-misses.
- Closed-book numbers use greedy decoding for determinism; sampled results are reported separately. Open-book uses the gold evidence quote and measures copying/reading rather than recall.
- Token NLL uses the model's own 4,096-vocab BPE; bits/byte accounts for bytes per token on the validation chunks.
- Full per-question outputs: `eval/reports/mini-glm-7m-sft-dd-eval-predictions.jsonl`. JSON metrics: `eval/reports/mini-glm-7m-sft-dd-eval.json`. Runtime: 32.8 s.
