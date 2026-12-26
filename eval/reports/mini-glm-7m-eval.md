# MiniGLM-7M — Golden QA Evaluation Report

- Model: **mini-glm-7m**, 7,016,963 params, checkpoint `models/mini-glm-7m/final.pt` (step 1200)
- Device: `mps` · golden set: **100** questions (verified against raw PDF pages) · seed 42
- Prompt template: `Question: {question}\nAnswer: ` · max 24 new tokens · greedy primary

## Headline (100 questions, 95% Wilson CI)

| Metric | Value | 95% CI | Note |
|---|---|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) | [0.0, 0.037] | normalized exact |
| Free-form Contains-Match (greedy) | **1.0%** (1/100) | [0.0018, 0.0545] | gold alias appears in first line |
| Token F1 (greedy) | **0.014** | — | SQuAD-style |
| Hallucination rate (greedy) | **99.0%** | — | 1 − contains-match |
| Sampled (T=0.7, top-k 50) contains / F1 | **1.0% / 0.026** | — | secondary decoding check |
| Multiple choice accuracy (length-normalized) | **27.0%** (27/100) | [0.1927, 0.3643] | chance 25% · one-sided binomial p = 0.35826 |
| Multiple choice accuracy (raw log-lik sum) | **26.0%** (26/100) | [0.184, 0.3537] | chance 25% |
| Open-book contains / F1 (gold quote in prompt) | **0.0% / 0.014** | — | copying control |
| Teacher-forced answer NLL (conditioned / unconditional) | **5.845 / 5.956** nats/token | — | answer ppl 183.3 |
| Context gain from question (nats/token) | **+0.1111** | — | positive in 55.0% of questions |

## By category

| Category | n | EM | Contains | F1 | Halluc. | MC acc (norm) | MC acc (raw) | Open-book contains | Answer NLL cond | Answer NLL uncond |
|---|---|---|---|---|---|---|---|---|---|---|
| brsr | 20 | 0.0% | 0.0% | 0.021 | 100.0% | 30.0% | 30.0% | 0.0% | 5.26 | 5.20 |
| company | 15 | 0.0% | 6.7% | 0.029 | 93.3% | 33.3% | 46.7% | 0.0% | 6.02 | 6.46 |
| financials | 20 | 0.0% | 0.0% | 0.015 | 100.0% | 25.0% | 10.0% | 0.0% | 5.64 | 6.16 |
| governance | 12 | 0.0% | 0.0% | 0.000 | 100.0% | 33.3% | 25.0% | 0.0% | 6.49 | 5.83 |
| notes | 25 | 0.0% | 0.0% | 0.009 | 100.0% | 24.0% | 28.0% | 0.0% | 5.56 | 5.53 |
| operations | 8 | 0.0% | 0.0% | 0.000 | 100.0% | 12.5% | 12.5% | 0.0% | 7.39 | 7.92 |

## Held-out language modelling (17 val chunks, 1025-token windows)

- Val loss **2.8957** nats/token · **ppl 18.1** · **1.0194 bits/byte** (4.098 bytes/token)
- Loop scaling ppl: loops=1: 26.511, loops=2: 18.886, loops=3: 18.097, loops=4: 19.808
- Supervised token accuracy on the golden set (teacher-forced answer NLL target, not a tuned metric): see below.

## Memorization vs generalization (prefix 64 tokens → predict next 64)

| Split | Chunks | Next-64 token accuracy | Exact match | Edit similarity |
|---|---|---|---|---|
| train | 17 | 94.0% | 11.8% | 0.878 |
| val | 17 | 48.4% | 0.0% | 0.351 |

## Examples — greedy free-form answers

### Correct (contains gold)

- **q015** [company] Q: What is the Company's website?  
  gold: `www.aiaengineering.com` · model: `@aiaengineering.com/ wp-content/uploads/2025/04/Policy-Whistle-Blower-`

### Failures

- **q001** [company] Q: What is the Corporate Identity Number (CIN) of the listed entity?  
  gold: `L29259GJ1991PLC015182` · model: `XURE-“D” FOR THE CONNERATION OF THE FINANCIAL YEAR: The Board`
- **q002** [company] Q: What is the BSE script code of AIA Engineering Limited?  
  gold: `532683` · model: `XITEE: 1. E-MIdentified by the Board of the Company: Sr. No`
- **q003** [company] Q: What is the NSE symbol of the Company?  
  gold: `AIAENG` · model: `XULE: The Board of Directors are held in favor, the Board of Directors are encour,`
- **q004** [company] Q: On what date was the Company incorporated (BRSR disclosure)?  
  gold: `11/03/1991` · model: `XUBE: The Board of Directors is mandated by the Board. (PRA) The Board of`
- **q005** [company] Q: What is the PIN code of the Company's registered office in Ahmedabad?  
  gold: `382415` · model: `XURE: The Board of Directors is mandatory to attended their relatives and is mandated and the Board`

## Limitations / honesty notes

- MiniGLM-7M is a base completion model trained on one annual report; it was **not** instruction-tuned, so `Question: … Answer:` is out-of-distribution prompting. Near-zero QA accuracy is the expected honest result, not a harness bug.
- Distractors for multiple choice are other real gold answers from the same answer unit/type pool (numeric vs percent vs text); this checks discrimination against real document facts, not adversarially hard near-misses.
- Closed-book numbers use greedy decoding for determinism; sampled results are reported separately. Open-book uses the gold evidence quote and measures copying/reading rather than recall.
- Token NLL uses the model's own 4,096-vocab BPE; bits/byte accounts for bytes per token on the validation chunks.
- Full per-question outputs: `eval/reports/predictions.jsonl`. JSON metrics: `eval/reports/mini-glm-7m-eval.json`. Runtime: 32.5 s.
