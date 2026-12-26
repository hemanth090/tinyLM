# MiniGLM-7M-SFT — closed-book QA fine-tune

- **Base**: `models/mini-glm-7m/final.pt` (step 1200)
- **SFT data**: `sft/sft_train.jsonl` (738 closed-book numeric QA pairs from notes + statements), dev 82
- **Training**: `scripts/train_sft.py` — loss on completion tokens only (answer + newline), 1 in 5 steps a plain-LM batch, AdamW lr 2e-4 cosine, batch 16, MPS, best dev step 360 (~470 steps, 106 s)
- **Dev (82 pairs)**: EM 11.0% = contains 11.0%, dev answer NLL 2.060 (from 2.392)
- **Golden-100 (held-out, never seen in SFT)**: EM 0.0%, contains 0.0%, F1 0.038 (base 0.014), MC norm 32.0% (base 27.0%, p=0.069), answer NLL 4.995 vs 5.233 uncond (answer ppl 98.9 vs 183.3 base), open-book F1 0.046; held-out LM ppl 20.20 (base 18.10)
- **Verdict**: SFT teaches the answer format and raises answer likelihood / MC modestly on held-out facts, but free-form recall of unseen golden facts is still 0%. It mostly memorises the SFT facts (dev 11%), not generalised retrieval. Needs broader QA coverage (BRSR/company/operations + paraphrases), joint pretraining, and/or a larger model.
- Reports: `eval/reports/mini-glm-7m-sft-eval.md`, `eval/reports/mini-glm-7m-sft-eval-predictions.jsonl`
