# MiniGLM-15M-SFT — scaled-up closed-book QA model

- **Base**: `models/mini-glm-15m/best.pt` — MiniGLM Loop Transformer, **16,915,586 params**
  (prelude 2 + loop block 4×2 with per-token gates + coda 2 = 8 physical / 12 effective layers,
  d=384, 6 heads, SwiGLU 1152, ctx 512, RoPE, RMSNorm, tied 4096 BPE vocab)
- **Base pretraining**: clean report corpus, 800 steps MPS (19 min), batch 16×512, val loss 3.0676 / ppl 21.49
- **SFT data**: `sft/combined15_{train,dev}.jsonl` — **1,425 train / 158 dev** =
  820 rule-extracted + 763 NeMo DataDesigner (DeepSeek V4.1 Flash, two prompt variants covering all pages)
- **SFT**: `scripts/train_sft.py`, 10 epochs = 900 steps, 262 s MPS, best dev step 720
  (**dev EM/contains 17.1%**, dev NLL 2.242)
- **Golden-100 (untouched)**: EM 0.0%, contains **1.0%**, F1 0.065, MC norm/raw **33.0%**
  (one-sided p = 0.0446 — first statistically significant above-chance result),
  answer NLL 3.741 / 4.709 → answer ppl **32.1**, context gain **+0.97 nats/token** (79% pos),
  open-book contains 0.0% / F1 0.042, held-out LM ppl 24.93.
- **Honest verdict**: scaling 7M→15M + doubling QA data clearly improved dev memorisation (5.0%→17.1% EM)
  and pushed MC significantly above chance, but free-form recall of held-out golden facts is still ~1%.
  Closed-book exact recall on one 300-page PDF is capacity/coverage-limited at this scale.
  For genuinely "good" QA: either fine-tune a pretrained small instruct model (recommended) or scale further (30M–50M + much more QA/pretraining).
- Reports: `eval/reports/mini-glm-15m-sft-eval.md`, `eval/reports/mini-glm-15m-sft-eval-predictions.jsonl`.
