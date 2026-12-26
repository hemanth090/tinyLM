# Completed milestones

Each entry records the milestone title, completion date, and a short description.

## Project scaffold and parameter-count check — 2026-12-25
Single TOML configs for `tinylm-1m` (957,184 params) and `tinylm-30m` (29,545,472 params). `config.py` computes the count from the architecture and refuses to start if it disagrees with `expected_params`. Package layout under `python/tinylm/` with `pyproject.toml` and `.gitignore`.

## PDF extraction and cleaning — 2026-12-25
Extracted the AIA Engineering Limited Annual Report FY2024-25 (321 pages) with `pymupdf4llm` into per-page Markdown, then removed running headers/footers, page numbers, and HTML comment residue, and repaired hyphenated line breaks. Result: `data/processed/corpus.md` (923,722 chars, 115,734 words, 318 non-empty pages).

## Byte-level BPE tokenizer — 2026-12-25
From-scratch byte-level BPE (heap + word-frequency table, GPT-2 style pretokenization). Trained vocab 8,192 for 30M (7,936 merges) and vocab 1,024 for the 1M smoke test. Encoded corpus: 237,184 tokens (3.895 chars/token), lossless round-trip verified. Saved as `models/<model>/tokenizer.json`.

## Data shards — 2026-12-25
Encoded corpus to little-endian `uint16` `tokens.bin` and a seeded 95/5 chunk split of 257-token windows (876 train / 46 val chunks for the 30M tokenizer). `TokenChunks` yields `(x, y)` shifted by one token.

## PyTorch TinyLM model — 2026-12-25
Decoder-only transformer with pre-norm blocks, causal multi-head attention written from tensor primitives, learned positions (context 256), tanh-GELU FFN, dropout 0.1, tied embedding/output head (bias-free head). Exact parameter counts verified for both configs; causal-mask, shape and tied-embedding tests pass; one-batch overfit test passes.

## Training loop and 30M run — 2026-12-25
AdamW + linear warmup + cosine decay, gradient clipping, MPS device with CPU fallback, periodic validation loss/perplexity, checkpointing (`best.pt`, `last.pt`), CSV log and text samples. 1M smoke run completed 150 steps (best val loss 4.09). TinyLM-30M trained to step 550: val loss 5.219 (step 100) → 4.305 (200) → 3.970 (300) → 3.778 (400) → 3.702 (500) → **3.680 / ppl 39.64 at step 550**; train loss 3.044. Sample generations produce report-shaped notes and tables.

## Export contract — 2026-12-25
`export/to_binary.py` turns a checkpoint into `manifest.json` (config + ordered tensor table), `model.bin` (little-endian f32), and copies `tokenizer.json`. Final 30M export (best checkpoint, step 550): 100 tensors, 29,545,472 elements, 118.2 MB.

## Pure-Blood inference engine — 2026-12-25
`blood/tinylm-infer` reads the three contract files and runs the full forward pass in pure Blood 0.0.22 (no FFI): tensor dot products with 8-wide SIMD, linear/LayerNorm/GELU, causal attention, tied head, greedy generation, ASCII GPT-2 pretokenizer + BPE encode/decode. Blood parity on 1M export: max abs logit diff 3.3e-6; on final 30M export: **1.14e-5**, identical argmax. `blood test` 5/5, `pytest` 15/15.

## MiniGLM-7M loop transformer on clean plain corpus — 2026-12-26
Added plain PyMuPDF extraction (`extract_plain.py`) + stronger cleaner (`clean_text.py`, reflows wrapped lines) → `data/processed/corpus_plain.txt` (844,057 chars, 127,747 words, 318 pages, zero pipe/bold junk). New architecture `python/tinylm/model/mini_glm.py`: GLM-5.4-style prelude (2) → loop block (3 layers × 3 passes, per-token sigmoid gates `x = x + gate*(h-x)`) → coda (2); RMSNorm, RoPE, SwiGLU, bias-free linears, tied embeddings; `configs/mini-glm-7m.toml` = **7,016,963 params** verified. Trained with 4,096-vocab BPE (214,861 tokens, ctx 1024, 192 train / 17 val chunks) for 1,200 steps on MPS in 19.5 min: final val loss **2.8957 / ppl 18.10** (vs old 30M TinyLM ppl 39.6 on messy corpus). Loop scaling on final checkpoint: 1→26.5, 2→18.9, 3→18.1, 4→19.8 ppl. Fixed `evaluate_loss` to weight partial batches by sample count; tests 22/22 pass. Samples in `runs/mini-glm-7m/samples_final.txt`, final checkpoint `models/mini-glm-7m/final.pt` (28 MB).

## Scaled MiniGLM-15M + second DataDesigner pass + SFT — 2026-12-26
Second DataDesigner pass with focused question types (`datadesigner_generate_v2.py`, DeepSeek V4.1 Flash) added **372 kept pairs** (335 train / 37 dev); combined QA now **1,583 pairs** (`sft/combined15_*`: 1,425 train / 158 dev). Built & pretrained **MiniGLM-15M** (`configs/mini-glm-15m.toml`, 16,915,586 params; 800 steps on MPS in 19 min, val loss 3.0676 / ppl 21.49; `models/mini-glm-15m/best.pt`), then SFT 900 steps in 262 s (best dev step 720: **dev EM/contains 17.1%**, dev NLL 2.242) → `models/mini-glm-15m-sft/final.pt`. Golden-100: EM 0%, contains **1.0%**, F1 0.065, MC norm/raw **33.0% (p=0.0446, first significant > chance)**, answer NLL 3.741/4.709 → answer ppl **32.13**, context gain +0.968 nats/token (79% pos), held-out LM ppl 24.93. Verdict: dev recall and answer likelihood improve clearly; free-form held-out recall remains ~1% — 7M–15M from-scratch closed-book QA is capacity/coverage-capped; recommend pretrained small instruct base for genuinely good QA.

## Combined SFT retrain (rule + DataDesigner) + golden evaluation — 2026-12-26
Combined 738 rule-extracted + 352 DataDesigner pairs → 1,090 train / 121 dev (`sft/combined_{train,dev}.jsonl`). Retrained MiniGLM-7M (`scripts/train_sft.py`, best dev step 360/690, 191 s, MPS) → `models/mini-glm-7m-sft-dd/`. Golden-100: EM 0%, contains 0%, F1 **0.068** (base 0.014 → rule-SFT 0.038 → combined 0.068), MC norm 31.0% (p=0.104) / raw **36.0%**, open-book contains 1.0% / F1 0.054, answer NLL cond/uncond **3.864 / 4.665** → answer ppl **37.35** (base 183.3), context gain **+0.80 nats/token** (81% positive), held-out LM ppl 20.28. Dev: rule-dev 6.1% contains, DD-dev 2.6%, combined 5.0%. Verdict: strong gains in answer likelihood / partial F1 / MC, still zero free-form recall of unseen golden facts. Reports: `eval/reports/mini-glm-7m-sft-dd-eval.md`.

## Data Designer synthetic QA generation with DeepSeek V4.1 Flash — 2026-12-26
Cloned NVIDIA-NeMo/DataDesigner into `.tools/DataDesigner`, installed `data-designer` in `.tools/dd-venv`, wired a custom ModelProvider to OpenCode Go (`https://opencode.ai/inference/go/openai/v1`, model `deepseek-v4.1-flash`) with `x-opencode-session` header. Built 492 cleaned passage seeds (`sft/dd_seeds.parquet`, 314 pages) and ran 2-column pipeline (structured QA generation + LLM judge). 491/492 records completed; post-processing (`sft/process_dd_output.py`) kept **391 verified pairs** (352 train / 39 dev, 353 unique answers, 261 pages): rejected 20 judge fails, 31 answers not literally in passage, 49 golden-answer overlaps (leakage guard). Outputs: `sft/dd_sft_{all,train,dev}.jsonl` (prompt/completion + OpenAI messages format), raw `sft/dd_raw.jsonl`, stats `sft/dd_stats.json`.

## Closed-book SFT fine-tune + golden evaluation — 2026-12-26
Fine-tuned MiniGLM-7M on 738 closed-book QA pairs (`scripts/train_sft.py`, completion-only loss, 20% plain-LM mix, best dev step 360/470, 106 s, dev-82 EM/contains 11.0%, dev NLL 2.060). New bundle `models/mini-glm-7m-sft/`. Golden-100 results (held-out, no answer overlap): EM 0.0%, contains 0.0%, F1 0.038 (base 0.014), MC norm 32.0% (base 27.0%, one-sided p=0.069), answer NLL 4.995 vs 5.233 uncond (answer ppl 98.9 vs 183.3 base), open-book F1 0.046; held-out LM ppl 20.20 (base 18.10, mild forgetting). Report: `eval/reports/mini-glm-7m-sft-eval.md`. Verdict: format + likelihood learning works, closed-book recall of unseen facts does not — needs broader QA coverage/paraphrases, joint pretraining, or bigger model.

## Closed-book SFT dataset from the full 300-page report — 2026-12-26
Built `sft/sft_all.jsonl`: **820** verified closed-book numeric QA pairs (738 train / 82 dev) extracted from the notes to the standalone & consolidated financial statements and the Balance Sheet / P&L line items. 455 unambiguous facts × up to 2 years; disambiguating statement + note number/title + period in every question; all answers verbatim on the cited page; golden-answer leakage filter applied; `verify_sft.py` passes. Details in `sft/README.md`.

## Clean model layout + honest golden-QA evaluation — 2026-12-26
Moved all weights into clean bundles: `models/mini-glm-7m/{final.pt,tokenizer.json}`, `models/tinylm-30m/{best.pt,tokenizer.json,export/}`, `models/tinylm-1m/...`; training logs/samples/old checkpoints → `runs/<name>/`. Updated CLI, web UI, tests and Blood test paths; restarted Blood server (port 8787) and MiniGLM web UI (8791) on new paths. Built a verified **100-question golden QA set** (`eval/golden_qa.jsonl`; 6 categories: company 15, financials 20, governance 12, brsr 20, operations 8, notes 25; every quote verbatim and every answer present in its evidence; `verify_golden.py` passes). Evaluated MiniGLM-7M honestly (`eval/run_eval.py`, seed 42): free-form greedy **EM 0.0%**, contains-match **1.0%** (1/100, CI 0.2–5.5%), token F1 0.014, hallucination 99.0%; sampled contains 1.0%; 4-way MC **27.0%** normalized (CI 19.3–36.4%, chance 25%, p=0.358) and 26.0% raw; open-book (gold quote in prompt) contains 0.0%, F1 0.014; teacher-forced answer NLL 5.845 cond vs 5.956 uncond (answer ppl 183.3, context gain +0.111 nats/token); held-out LM val loss 2.8957, ppl 18.10, bits/byte 1.0194; loop ppl 26.51/18.89/18.10/19.81; memorization train next-64 token acc 94.0% vs val 48.4% (edit sim 0.878 vs 0.351). Conclusion: strong document compressor/continuer, fails closed-book QA and copying — needs SFT/retrieval for QA. Reports in `eval/reports/`. Tests: pytest 22/22, blood test 5/5.

## Blood HTTP server + HTML UI — 2026-12-25
Added Blood's `http` package (v0.0.22) and `server.blood`: loopback-only server on port 8787 with `GET /` (interactive `web/index.html`), `GET /health`, `POST /generate` (JSON prompt + max_tokens → completion + timing), and `GET /favicon.ico`. State re-loads the exported checkpoint per request. Verified with curl: health 200, index 200 HTML, `/generate` 24 tokens in ~1.0 s returning report-shaped output.
