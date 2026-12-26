#!/usr/bin/env python3
"""Closed-book QA SFT for MiniGLM-7M on sft/sft_train.jsonl.

- loss on completion tokens only (answer + newline terminator)
- 1 in 5 steps swaps in a plain-LM batch to limit forgetting
- dev split (sft/sft_dev.jsonl) for checkpoint selection; golden 100 untouched

Output: models/mini-glm-7m-sft/final.pt (+ tokenizer copy), runs/mini-glm-7m-sft/
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from tinylm.config import load_config
from tinylm.data.dataset import TokenChunks
from tinylm.model.mini_glm import MiniGLM
from tinylm.tokenizer.io import load_tokenizer

BASE_CKPT = ROOT / "models" / "mini-glm-7m" / "final.pt"
TOK_PATH = ROOT / "models" / "mini-glm-7m" / "tokenizer.json"
TRAIN_JSONL = ROOT / "sft" / "sft_train.jsonl"
DEV_JSONL = ROOT / "sft" / "sft_dev.jsonl"
DATA_DIR = ROOT / "data" / "processed" / "mini-glm-7m"
OUT_DIR = ROOT / "models" / "mini-glm-7m-sft"
RUN_DIR = ROOT / "runs" / "mini-glm-7m-sft"


def canon(s: str) -> str:
    return "".join(ch for ch in s.lower().replace(",", "").replace("₹", "") if not ch.isspace()).strip(" .;:")


def pred_first_line(s: str) -> str:
    line = s.strip().splitlines()[0] if s.strip() else ""
    return line.strip()


def score(pred: str, answer: str) -> tuple[bool, bool]:
    line = pred_first_line(pred)
    em = canon(line) == canon(answer)
    ct = canon(answer) in canon(line) if answer else False
    return em, ct


def encode_example(tok, rec, ctx):
    prompt = rec["prompt"]
    target = rec["completion"] + "\n"
    p_ids = tok.encode(prompt)
    full = tok.encode(prompt + target)
    if full[: len(p_ids)] != p_ids:
        full = p_ids + tok.encode(target)
    prompt_len = len(p_ids)
    if len(full) > ctx:
        full = full[:ctx]
    inp = full[:-1]
    lab = list(full[1:])
    for j in range(min(len(lab), prompt_len - 1)):
        lab[j] = -100
    return inp, lab


def collate(batch, pad_id=0):
    maxlen = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        n = maxlen - len(x)
        xs.append(x + [pad_id] * n)
        ys.append(y + [-100] * n)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def dev_eval(model, tok, dev, ctx, device, do_generate=True):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(dev), 16):
        batch = [encode_example(tok, r, ctx) for r in dev[i : i + 16]]
        x, y = collate(batch)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        nt = int((y != -100).sum().item())
        total += loss.item() * nt
        n += nt
    nll = total / max(1, n)
    res = {"dev_nll": round(nll, 4)}
    if do_generate:
        em = ct = 0
        for r in dev:
            out = generate(model, tok, r["prompt"], 20, device, greedy=True)
            e, c = score(out, r["answer"])
            em += e
            ct += c
        res["dev_em"] = round(em / len(dev), 4)
        res["dev_contains"] = round(ct / len(dev), 4)
    model.train()
    return res


@torch.no_grad()
def generate(model, tok, prompt, max_new, device, greedy=True, temperature=0.7, top_k=50):
    ids = tok.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new, temperature=temperature, top_k=top_k, greedy=greedy, loop_iters=3)
    if device == "mps":
        torch.mps.synchronize()
    new_ids = out[0].cpu().tolist()[len(ids):]
    return tok.decode(new_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lm-every", type=int, default=5, help="every Nth step use a plain LM batch instead of QA")
    ap.add_argument("--lm-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--base-ckpt", type=Path, default=BASE_CKPT)
    ap.add_argument("--train-file", type=Path, default=TRAIN_JSONL)
    ap.add_argument("--dev-file", type=Path, default=DEV_JSONL)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mini-glm-7m.toml")
    ap.add_argument("--tokenizer", type=Path, default=TOK_PATH)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = load_config(args.config)
    mc = cfg.model

    base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model = MiniGLM(mc)
    model.load_state_dict(base["state_dict"])
    model.to(device)
    model.train()
    tok = load_tokenizer(args.tokenizer)

    train = [json.loads(l) for l in args.train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev = [json.loads(l) for l in args.dev_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_enc = [encode_example(tok, r, mc.context_length) for r in train]
    lm_ds = TokenChunks(args.data_dir, "train")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_enc) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch  # LM batches replace every Nth QA step

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = min(1.0, (step - args.warmup) / max(1, total_steps - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

    out_dir = args.out_dir
    run_dir = args.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.tokenizer, out_dir / "tokenizer.json")
    logf = (run_dir / "sft_log.csv").open("w", newline="", encoding="utf-8")
    writer = csv.writer(logf)
    writer.writerow(["step", "lr", "qa_loss", "lm_loss", "dev_nll", "dev_em", "dev_contains", "elapsed_s"])
    sample_path = run_dir / "samples.txt"

    def save(path, step, dev_nll):
        torch.save({
            "format_version": 1, "model_config": asdict(mc), "step": int(step),
            "val_loss": float(dev_nll), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }, path)

    step = 0
    best_score = (-1.0, -1.0, -1e9)
    t0 = time.time()
    print(f"SFT on {device}: {len(train)} train / {len(dev)} dev, epochs={args.epochs}, "
          f"batch={args.batch_size}, lr={args.lr}, total_steps≈{total_steps}", flush=True)
    for epoch in range(args.epochs):
        order = list(range(len(train_enc)))
        random.Random(args.seed + epoch).shuffle(order)
        qa_losses, lm_losses = [], []
        for bstart in range(0, len(order), args.batch_size):
            step += 1
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            if args.lm_every > 0 and step % args.lm_every == 0:
                idxs = random.sample(range(len(lm_ds)), min(args.lm_batch, len(lm_ds)))
                xs, ys = zip(*[lm_ds[i] for i in idxs])
                x = torch.stack(xs).to(device)
                y = torch.stack(ys).to(device)
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                lm_loss = loss.item()
                qa_loss = float("nan")
            else:
                batch = [train_enc[i] for i in order[bstart : bstart + args.batch_size]]
                x, y = collate(batch)
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                qa_loss = loss.item()
                lm_loss = float("nan")
                qa_losses.append(qa_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % args.eval_every == 0:
                ev = dev_eval(model, tok, dev, mc.context_length, device, do_generate=True)
                elapsed = time.time() - t0
                writer.writerow([step, f"{lr:.3g}", f"{qa_losses[-1] if qa_losses else float('nan'):.4f}",
                                 f"{lm_losses[-1] if lm_losses else float('nan'):.4f}", ev["dev_nll"],
                                 ev["dev_em"], ev["dev_contains"], f"{elapsed:.1f}"])
                logf.flush()
                print(f"step {step:4d} ep {epoch+1} lr {lr:.2e} qa {qa_losses[-1] if qa_losses else float('nan'):.4f} "
                      f"| dev nll {ev['dev_nll']:.4f} em {ev['dev_em']*100:.1f}% contains {ev['dev_contains']*100:.1f}% | {elapsed:.0f}s", flush=True)
                key = (ev["dev_contains"], ev["dev_em"], -ev["dev_nll"])
                if key > best_score:
                    best_score = key
                    save(out_dir / "final.pt", step, ev["dev_nll"])
                    with sample_path.open("a", encoding="utf-8") as sf:
                        sf.write(f"\n=== step {step} dev nll {ev['dev_nll']} em {ev['dev_em']} contains {ev['dev_contains']} ===\n")
                        for r in dev[:6]:
                            sf.write(f"Q: {r['question']}\nA_gold: {r['answer']}\nModel: {generate(model, tok, r['prompt'], 20, device)[:160]!r}\n")
                    print(f"  -> new best saved (dev_contains {ev['dev_contains']}, em {ev['dev_em']}, nll {ev['dev_nll']})", flush=True)
    logf.close()
    print(f"SFT done: {step} steps in {time.time()-t0:.1f}s, best dev (contains, em, -nll)={best_score}", flush=True)


if __name__ == "__main__":
    main()
