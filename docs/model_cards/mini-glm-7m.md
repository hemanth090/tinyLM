# MiniGLM-7M — model card

- **File**: `models/mini-glm-7m/final.pt` (step 1200), `tokenizer.json` (4,096-vocab byte-level BPE)
- **Params**: 7,016,963 · **Context**: 1,024 tokens · **dtype**: fp32 (~28 MB)
- **Architecture**: GLM-5.4-style Loop Transformer — prelude 2 blocks → loop block of 3 layers
  run 3× with per-token, per-iteration sigmoid gates `x = x + gate·(h−x)` → coda 2 blocks.
  RMSNorm, RoPE, SwiGLU (hidden 768), bias-free linears, tied embeddings, dropout 0.15.
- **Training data**: `data/processed/corpus_plain.txt` — AIA Engineering Annual Report FY2024-25
  cleaned to plain text: 844,057 chars, 127,747 words, 318 pages → 214,861 tokens
  (192 train / 17 val chunks of 1,025).
- **Training**: MPS, batch 8 × 1,024, AdamW lr 1e-3 → 1e-4 cosine, warmup 100, 1,200 steps (~19.5 min).
- **Held-out metrics**: val loss 2.8957 nats/token · ppl 18.10 · 1.0194 bits/byte.
  Loop scaling ppl: 1→26.51, 2→18.89, 3→18.10, 4→19.81.
- **QA evaluation (100-question golden set, honest)**: exact match 0%, contains 1%,
  4-way MC 27% (chance 25%, p=0.36), open-book contains 0%, teacher-forced answer ppl 183.
  See `eval/reports/mini-glm-7m-eval.md`.
- **Use**: base completion model for report-style text. Use temperature 0.6–0.8 + top-k 40–60
  (greedy loops). It is not instruction-tuned and cannot answer questions reliably.
- **Web UI**: `PYTHONPATH=python .venv/bin/python scripts/web_ui.py --port 8791` → http://127.0.0.1:8791/
- **Train logs / samples**: `runs/mini-glm-7m/`.
