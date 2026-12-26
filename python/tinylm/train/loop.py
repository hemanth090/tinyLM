"""Training loop: AdamW + warmup/cosine LR + grad clipping, with val loss and samples."""

from __future__ import annotations

import csv
import math
import random
import time
from itertools import cycle
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.dataset import TokenChunks
from ..eval.metrics import evaluate_loss
from ..eval.sample import generate_text
from ..model import build_model
from ..tokenizer.io import load_tokenizer
from .checkpoint import save_checkpoint


def lr_at(step: int, cfg: Config, total_steps: int | None = None) -> float:
    tr = cfg.train
    total = tr.max_steps if total_steps is None else total_steps
    if step < tr.warmup_steps:
        return tr.lr * (step + 1) / max(1, tr.warmup_steps)
    progress = min(1.0, (step - tr.warmup_steps) / max(1, total - tr.warmup_steps))
    return tr.min_lr + 0.5 * (tr.lr - tr.min_lr) * (1.0 + math.cos(math.pi * progress))


def train_model(
    cfg: Config,
    data_dir: str | Path,
    artifacts_dir: str | Path,
    resume: str | Path | None = None,
    max_steps: int | None = None,
    prompts: list[str] | None = None,
) -> dict:
    tr = cfg.train
    random.seed(tr.seed)
    torch.manual_seed(tr.seed)
    if tr.device == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif tr.device == "mps":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = tr.device
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    print(f"training on {device} (amp={use_amp})")

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(artifacts_dir / "tokenizer.json")

    train_ds = TokenChunks(data_dir, "train")
    val_ds = TokenChunks(data_dir, "val")
    gen = torch.Generator().manual_seed(tr.seed)
    train_loader = DataLoader(
        train_ds, batch_size=tr.batch_size, shuffle=True, drop_last=True, generator=gen
    )
    val_loader = DataLoader(val_ds, batch_size=tr.batch_size, shuffle=False, drop_last=False)

    model = build_model(cfg.model).to(device)
    start_step = 0
    best_val = float("inf")
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        start_step = int(ckpt.get("step", 0))
        if ckpt.get("val_loss") is not None:
            best_val = float(ckpt["val_loss"])
        print(f"resumed from {resume} at step {start_step} (best_val={best_val:.4f})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.lr, betas=(0.9, 0.95), weight_decay=tr.weight_decay)
    total_steps = tr.max_steps if max_steps is None else max_steps
    prompts = prompts or ["AIA Engineering Limited", "Notes to the standalone financial statements"]

    log_path = artifacts_dir / "train_log.csv"
    sample_path = artifacts_dir / "samples.txt"
    write_header = not log_path.exists() or start_step == 0
    log_f = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if write_header:
        writer.writerow(["step", "lr", "train_loss", "val_loss", "val_ppl", "elapsed_s"])

    def run_eval(step: int, train_loss: float, t0: float) -> float:
        nonlocal best_val
        val_loss, val_ppl = evaluate_loss(model, val_loader, device, tr.eval_batches)
        elapsed = time.time() - t0
        writer.writerow([step, f"{lr_at(step, cfg, total_steps):.6g}", f"{train_loss:.4f}", f"{val_loss:.4f}", f"{val_ppl:.3f}", f"{elapsed:.1f}"])
        log_f.flush()
        print(f"step {step:5d} | lr {lr_at(step, cfg, total_steps):.2e} | train {train_loss:.4f} | val {val_loss:.4f} (ppl {val_ppl:.2f}) | {elapsed:.0f}s")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(artifacts_dir / "best.pt", model, cfg, step, val_loss)
            print(f"  -> new best saved (val {val_loss:.4f})")
        save_checkpoint(artifacts_dir / "last.pt", model, cfg, step, None)
        return val_loss

    def run_sample(step: int) -> None:
        with sample_path.open("a", encoding="utf-8") as sf:
            sf.write(f"\n=== step {step} ===\n")
            for p in prompts:
                text = generate_text(model, tokenizer, p, device=device, max_new_tokens=80, temperature=0.8, top_k=50)
                sf.write(f"[prompt] {p!r}\n{text}\n")
                print(f"  sample: {text[:180]!r}")

    t0 = time.time()
    model.train()
    batches = cycle(train_loader)
    train_loss = 0.0
    for step in range(start_step, total_steps):
        x, y = next(batches)
        x, y = x.to(device), y.to(device)
        lr = lr_at(step, cfg, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, loss = model(x, y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
            optimizer.step()
        train_loss = loss.item()

        next_step = step + 1
        if next_step % tr.eval_every == 0 or next_step == total_steps:
            run_eval(next_step, train_loss, t0)
        if next_step % tr.sample_every == 0 or next_step == total_steps:
            run_sample(next_step)

    save_checkpoint(artifacts_dir / "last.pt", model, cfg, total_steps, None)
    log_f.close()
    print(f"done: {total_steps} steps in {time.time() - t0:.1f}s, best val {best_val:.4f}")
    return {"best_val": best_val, "steps": total_steps}
