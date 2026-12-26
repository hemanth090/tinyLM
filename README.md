# TinyLM

TinyLM is a from-scratch decoder-only language model (PyTorch) and a standalone
CPU inference engine written in pure [Blood](https://github.com/anomalyco/blood)
(no Rust, no C, no FFI).

The training corpus is one PDF: the **AIA Engineering Limited Annual Report
2024-25** (321 pages → ~924k characters → 237,184 byte-level BPE tokens).

```
PDF ──pymupdf4llm──▶ corpus.md ──byte BPE (8k)──▶ tokens.bin
      ──PyTorch train──▶ best.pt ──export──▶ manifest.json + model.bin + tokenizer.json
                                               ──Blood──▶ tinylm-infer
```

## Model configurations

The architecture is a config file. The parameter count is computed from the
architecture and asserted against `expected_params` at startup, so the numbers
below cannot drift.

| Config | Layers | d_model | Heads | FFN | Vocab | Params | f32 size |
|---|---|---|---|---|---|---|---|
| `configs/tinylm-1m.toml` | 4 | 128 | 4 × 32 | 512 | 1,024 | **957,184** | 3.8 MB |
| `configs/tinylm-30m.toml` | 8 | 512 | 8 × 64 | 2,048 | 8,192 | **29,545,472** | 118.2 MB |
| `configs/mini-glm-7m.toml` | 7 physical (pre 2 + loop 3×3 + coda 2) | 256 | 4 × 64 | SwiGLU 768 | 4,096 | **7,016,963** | 28.1 MB |

Both use context length 256, learned positional embeddings, pre-norm blocks,
GELU (tanh approximation), dropout 0.1, and tied input/output embeddings
(bias-free head). Attention is implemented from PyTorch tensor primitives.

## Quick start

```sh
# 1. environment (already present in .venv)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch pymupdf4llm numpy pytest
export PYTHONPATH=python

# 2. PDF -> clean Markdown corpus (pymupdf4llm)
python -m tinylm.cli extract --pdf data/raw/aia-annual-report-2024-25.pdf
python -m tinylm.cli clean

# 3. tokenizer (byte-level BPE) + token shards
python -m tinylm.cli tokenize --config configs/tinylm-30m.toml
python -m tinylm.cli prepare  --config configs/tinylm-30m.toml

# 4. train (Apple MPS if available) + sample
python -m tinylm.cli train  --config configs/tinylm-30m.toml
python -m tinylm.cli sample --config configs/tinylm-30m.toml --prompt "AIA Engineering Limited"

# 5. export contract files for Blood
python -m tinylm.cli export --config configs/tinylm-30m.toml

# 6. run inference in pure Blood
export PATH="$HOME/.blood/bin:$PATH"
blood build tinylm.main --release -o blood/tinylm-infer/bin/tinylm-infer
blood/tinylm-infer/bin/tinylm-infer --dir models/tinylm-30m/export \
    --prompt "AIA Engineering Limited" --max-tokens 64
```

The `tinylm-1m` config is a smoke test for the same pipeline (`--config configs/tinylm-1m.toml`).

### HTML + Blood HTTP server

```sh
blood/tinylm-infer/bin/tinylm-infer --serve \
    --dir models/tinylm-30m/export --port 8787 \
    --web blood/tinylm-infer/web/index.html
# open http://127.0.0.1:8787/
```

The pure-Blood server (using Blood's `http` package, loopback only) exposes:

| Route | What it does |
|---|---|
| `GET /` | serves `blood/tinylm-infer/web/index.html` — interactive prompt page |
| `GET /health` | `{"status":"ok","model":"tinylm-30m","vocab_size":8192,"context_length":256}` |
| `POST /generate` | body `{"prompt": str, "max_tokens": 1..512}` → `{"text", "prompt", "prompt_tokens", "generated_tokens", "total_tokens", "elapsed_ms"}` |

The server is stateless and single-threaded event-loop driven: each `/generate` request loads the contract files, encodes the prompt, runs greedy decoding and returns JSON. Invalid JSON → 400, bad `max_tokens` → 400, missing files → 500.

## Layout

```
configs/                  one TOML per model; single source of truth
python/tinylm/
  config.py               load + validate + exact parameter count
  data/extract.py         PDF -> per-page Markdown (pymupdf4llm)
  data/clean.py           drop running headers/footers, repair hyphenation
  data/prepare.py         encode corpus -> tokens.bin + split.json
  data/dataset.py         (x, y) chunks shifted by one token
  tokenizer/bpe.py        from-scratch byte-level BPE (heap + word frequencies)
  tokenizer/io.py         tokenizer.json save/load
  model/                  attention, pre-norm block, TinyLM, MiniGLM loop transformer
  train/                  loop (AdamW, warmup+cosine, clipping), checkpoints
  eval/                   val loss/perplexity, sampling
  export/to_binary.py     checkpoint -> manifest.json + model.bin + tokenizer.json
  cli.py                  extract | clean | clean-lm | tokenize | prepare | train | sample | export
scripts/                  train_sft.py, web_ui.py, colab_*.py, glitch_progress.py
sft/                      SFT datasets (rule + DataDesigner), scripts, stats
eval/                     golden_qa.jsonl (100 Qs), verify/run scripts, reports
web/                      MiniGLM HTML UI
docs/model_cards/         model cards for each released checkpoint
blood/tinylm-infer/       pure-Blood CPU inference engine (package.blood, main.blood, ...)
docs/FORMATS.md           Python <-> Blood contract formats
tests/                    pytest suite (config, tokenizer, model, data, overfit, parity)
data/                     gitignored corpus, tokens, raw PDF copy
models/                   gitignored model bundles: weights, tokenizer, Blood export
runs/                     gitignored training logs, samples, old checkpoints
eval/                     golden Q/A set, harness, reports
```

## Training results

Data: 923,722 chars → 237,184 tokens (3.895 chars/token), 922 chunks of 257
tokens: 876 train / 46 validation. TinyLM-30M trained for 550 steps on Apple MPS
(batch 32, seq 256, AdamW + warmup/cosine, dropout 0.1):

| Step | LR | Train loss | Val loss | Val ppl |
|---|---|---|---|---|
| 100 | 3.00e-4 | 5.281 | 5.219 | 184.69 |
| 200 | 2.97e-4 | 4.206 | 4.305 | 74.05 |
| 300 | 1.88e-4 | 3.589 | 3.970 | 52.98 |
| 400 | 9.75e-5 | 3.273 | 3.778 | 43.71 |
| 500 | 3.81e-5 | 3.165 | 3.702 | 40.54 |
| **550** | **3.00e-5** | **3.044** | **3.680** | **39.64** |

Final exported checkpoint (`models/tinylm-30m/export`): 100 tensors,
29,545,472 params, 118.2 MB, trained step 550. Blood vs PyTorch last-position
logits on `"AIA Engineering Limited"`: **max abs diff 1.14e-5**, same argmax.

Blood generation (`--max-tokens 40`, greedy) produces report-shaped text:

```
AIA Engineering Limited

###### **NOTE 42:  OTHER FINANCIAL RISK MANAGEMENT (CONTD.)**

|||(`in Lakhs)|
|---|---|---|
|**Particulars**|**Year ended**<br>**31 March, 2025**|**Year ended**<
```

Full logs: `runs/tinylm-30m/train_log.csv`, `runs/tinylm-30m/samples.txt`,
`runs/tinylm-30m/blood_sample.txt`.

## MiniGLM-7M: tiny GLM-5.4-style Loop Transformer (clean corpus)

A 4× smaller, modern-architecture model trained on a **cleaner plain-text corpus**:

- **Clean data**: `python -m tinylm.data.extract_plain` (PyMuPDF `get_text`, no table scrambling) →
  `clean_text.py` strips markdown/table/HTML noise + reflows wrapped lines →
  `data/processed/corpus_plain.txt` (**844,057 chars, 127,747 words**, 318 pages).
- **Tokenizer**: byte-level BPE **vocab 4,096** (3,840 merges) → **214,861 tokens**
  (3.928 chars/token), 209 chunks of 1025: **192 train / 17 val**.
- **Architecture** (`python/tinylm/model/mini_glm.py`): prelude 2 layers → shared loop
  block of 3 layers run **3×** with per-token, per-iteration sigmoid gates
  `x = x + σ(W_g[i] x + b_g[i]) · (h − x)` → coda 2 layers. **RMSNorm, RoPE, SwiGLU,
  bias-free linears, tied embeddings**, context **1024**, dropout 0.15, gate bias init −2.
  Effective depth: 2 + 3×3 + 2 = **13 blocks**, 7,016,963 params (verified).
- **Training**: MPS, batch 8×1024 (8,192 tokens/step), AdamW lr 1e-3 → 1e-4 cosine,
  warmup 100, 1,200 steps (~50 epochs, **19.5 min**).

| Step | LR | Train loss | Val loss (fixed weighting) | Val ppl |
|---|---|---|---|---|
| 50 | 5.10e-4 | 6.681 | 6.821 | 916.8 |
| 200 | 9.82e-4 | 4.471 | 4.691 | 108.9 |
| 400 | — | — | — | — |
| 800 | 3.63e-4 | 1.543 | 2.9285 | 18.70 |
| **1200** | **1.00e-4** | **0.679** | **2.8957** | **18.10** |

**Result vs old TinyLM-30M**: **7.0M params, ppl 18.1** vs **29.5M params, ppl 39.6**
(not a controlled A/B — cleaner corpus, 4k vocab, context 1024 and modern architecture all
changed; still the direction is clear). Logged `best.pt` was selected with an unweighted
partial-batch eval; the corrected final evaluation puts `final.pt` (step 1200) at val
2.8957 / ppl 18.10. `evaluate_loss` now weights by batch size.

**Test-time loop scaling** (same `final.pt`): 1 loop → val 3.278 (ppl 26.5);
2 loops → 2.938 (18.9); **3 loops → 2.896 (18.1)**; 4 loops → 2.986 (19.8) — the
gated loop is doing real work and peak is at the trained 3 iterations.

Sample (`final.pt`, prompt `"The Company is engaged in the business of"`, temp 0.7, top-k 50):

```
The Company is engaged in the business of its business model. The Company believes in
business is based on observable position ... Financial assets: A financial asset is
measured at amortised cost if it is measured at FVTPL ...
```

Outputs are still tiny-model imperfect and greedy decoding loops (`We We We…`), so use
temperature 0.6–0.8 + top-k. Checkpoint: `models/mini-glm-7m/final.pt` (28 MB);
full log/samples in `runs/mini-glm-7m/{train_log.csv,samples_final.txt}`.

## Tests

```sh
.venv/bin/python -m pytest -q   # Python pipeline tests (incl. Blood parity)
blood test                      # Blood unit tests
blood check                     # type/ownership check
```

The parity test feeds the same token ids to PyTorch and to the compiled Blood
binary and asserts the 8,192 last-position logits agree (max abs diff < 1e-3;
measured ~1e-5 on the 30M model) and pick the same argmax token.

## Design notes and limitations

- **One PDF = a reciting parrot.** A 30M model on ~237k tokens learns the
  report's style, facts, tables and long passages, but it is not a general
  assistant and does not know anything outside the document.
- **Blood encoding is ASCII-exact.** The Blood pretokenizer reproduces the
  GPT-2 regex for ASCII; non-ASCII bytes in prompts are treated as punctuation.
  Decoding is byte-exact, and token-id mode (`--ids`) bypasses pretokenization
  entirely for parity testing.
- **Blood sampling is greedy.** `--max-tokens` generates greedily; Python
  sampling supports temperature/top-k.
- **No KV cache in Blood.** Each generated token re-runs the prefix; it is
  simple, correct, and still ~0.2 s/token for the 30M model on CPU.
- **Tied embeddings** are exported once (`wte.weight`); the Blood head reuses
  it transposed.


## Honest evaluation — 100-question golden QA set (MiniGLM-7M)

A verified 100-question golden set (`eval/golden_qa.jsonl`) covers the annual report across 6 categories
(company 15, financials 20, governance 12, BRSR 20, operations 8, notes 25). Every evidence quote is verbatim
from the raw PDF page text and every answer appears in its evidence (`eval/verify_golden.py`).

| Metric | Result |
|---|---|
| Free-form Exact Match (greedy) | **0.0%** (0/100) |
| Free-form Contains-Match (greedy) | **1.0%** (1/100, 95% CI 0.2–5.5%) |
| Token F1 (greedy) | **0.014** |
| Hallucination rate | **99.0%** |
| Sampled (T=0.7, top-k 50) contains / F1 | **1.0% / 0.026** |
| 4-way MC accuracy (length-normalized) | **27.0%** (95% CI 19.3–36.4%; chance 25%, p = 0.358) |
| 4-way MC accuracy (raw log-likelihood) | **26.0%** |
| Open-book contains / F1 (gold quote in prompt) | **0.0% / 0.014** |
| Teacher-forced answer NLL cond / uncond | **5.845 / 5.956** nats/token → answer ppl **183.3** |
| Held-out val loss / ppl / bits per byte | **2.8957 / 18.10 / 1.0194** |
| Loop ppl (1 / 2 / 3 / 4 iterations) | 26.51 / 18.89 / **18.10** / 19.81 |
| Next-64 token accuracy, seen train / held-out val | **94.0% / 48.4%** (edit similarity 0.878 / 0.351) |

**Verdict:** MiniGLM-7M is a strong *document compressor / text continuer* (1.02 bits per byte on held-out
text) but **not** a question-answering model: closed-book QA is at chance, and even with the gold evidence
quote in the prompt it cannot copy the answer. Instruction tuning / QA fine-tuning + retrieval would be
required for QA. Full report: `eval/reports/mini-glm-7m-eval.md`; per-question predictions:
`eval/reports/predictions.jsonl`; protocol details: `eval/README.md`.


## MiniGLM-15M + SFT (current best from-scratch model)

To push closed-book QA further we scaled the architecture and the QA data:

- **MiniGLM-15M** (`configs/mini-glm-15m.toml`): **16,915,586 params** — prelude 2 + loop block 4×2 with per-token gates + coda 2 (8 physical / 12 effective layers), d=384, 6 heads, SwiGLU 1152, ctx 512, RoPE, RMSNorm, tied 4,096 BPE. Pretrained 800 steps on clean corpus (MPS, 19 min, val loss 3.0676 / ppl 21.49).
- **QA data**: **1,583 closed-book pairs** — 820 rule-extracted from notes/statements + 763 synthetic pairs from **NVIDIA NeMo DataDesigner** using **DeepSeek V4.1 Flash 1214** via OpenCode Go (two prompt variants, LLM-judge filtered, answer-in-passage verified, golden-answer leakage filtered).
- **SFT**: `scripts/train_sft.py`, 900 steps, 4.4 min MPS, best dev step 720.

| Metric | Base 7M | SFT 7M combined | **SFT 15M** |
|---|---|---|---|
| Dev EM / contains | — | 4.1% / 5.0% | **17.1% / 17.1%** |
| Golden EM | 0.0% | 0.0% | 0.0% |
| Golden contains / F1 | 1.0% / 0.014 | 0.0% / 0.068 | **1.0% / 0.065** |
| Golden MC (norm) | 27.0% (p=.358) | 31.0% (p=.104) | **33.0% (p=.0446)** |
| Golden MC (raw) | 26.0% | 36.0% | 33.0% |
| Answer NLL cond / uncond | 5.845 / 5.956 | 3.864 / 4.665 | **3.741 / 4.709** |
| Answer ppl (cond) | 183.3 | 37.35 | **32.13** |
| Context gain (nats/tok) | +0.111 | +0.800 | **+0.968** |
| Held-out LM ppl | 18.10 | 20.28 | 24.93 |

**Honest verdict:** dev recall (5%→17%), answer likelihood, and MC accuracy (first statistically significant > chance) improved clearly, but **free-form recall of unseen golden facts is still ~1%**. From-scratch 7M–15M models are capacity/coverage-limited for closed-book exact QA on a 300-page document. Reports: `eval/reports/mini-glm-15m-sft-eval.md`; model card: `docs/model_cards/mini-glm-15m-sft.md`.

### SFT datasets (tracked)

- `sft/{sft_all,sft_train,sft_dev}.jsonl` — 820 rule-extracted numeric QA pairs (notes + statements), 738/82 split
- `sft/dd_sft_*.jsonl` — 391 DataDesigner pairs (pass 1); `sft/dd2_sft_*.jsonl` — 372 pairs (pass 2, focused question types)
- `sft/combined15_{train,dev}.jsonl` — 1,425 train / 158 dev used for the 15M SFT
- Dataset generation pipeline: `sft/build_sft.py`, `sft/verify_sft.py`, `sft/build_dd_seeds.py`, `sft/datadesigner_generate.py`, `sft/process_dd_output.py` (see `sft/README.md`); DataDesigner is cloned/installed under gitignored `.tools/` and needs `OPENCODE_API_KEY` + `x-opencode-session` header for the OpenCode Go endpoint.
