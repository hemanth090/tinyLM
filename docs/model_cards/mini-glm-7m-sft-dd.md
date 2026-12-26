# MiniGLM-7M-SFT-DD — closed-book QA fine-tune on combined SFT data

- **Base**: `models/mini-glm-7m/final.pt` (step 1200)
- **SFT data**: `sft/combined_train.jsonl` = 738 rule-extracted notes/statements pairs + 352 NeMo DataDesigner (DeepSeek V4.1 Flash) pairs = **1,090 train**; dev **121** (82 rule + 39 DataDesigner)
- **Training**: `scripts/train_sft.py`, completion-only loss (+newline), every 5th step plain-LM batch, AdamW lr 2e-4 cosine, batch 16, 10 epochs = 690 steps in 191 s on MPS; best dev step 360
- **Dev**: overall contains 4.96% (rule-dev 6.1%, DD-dev 2.6%); dev NLL 2.61
- **Golden-100 (untouched)**: EM 0.0%, contains 0.0%, F1 **0.068** (base 0.014, SFT-rule 0.038), MC norm 31.0% (p=0.104) / raw **36.0%**, open-book contains 1.0% / F1 0.054, answer NLL cond/uncond **3.864 / 4.665** → answer ppl **37.35** (base 183.3, SFT-rule 98.9), context gain **+0.80 nats/token** (81% positive), held-out LM ppl 20.28 (base 18.10)
- **Verdict**: combined SFT makes the model much more likely to assign probability to the right answers and improves multiple-choice (raw 36% > chance) but still **zero free-form closed-book recall of unseen golden facts** — format + likelihood learning, not factual recall. Next: bigger model / broader QA coverage / joint pretraining / retrieval-free RL or more epochs.
- Reports: `eval/reports/mini-glm-7m-sft-dd-eval.md`, `eval/reports/mini-glm-7m-sft-dd-eval-predictions.jsonl`
