"""Validation loss / perplexity."""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def evaluate_loss(model, loader, device: str, max_batches: int | None = None):
    was_training = model.training
    model.eval()
    use_amp = device == "cuda" and torch.cuda.is_available()
    total = 0.0
    n = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        # weight by number of examples so the last partial batch doesn't skew the mean
        total += loss.item() * x.size(0)
        n += x.size(0)
    if was_training:
        model.train()
    if n == 0:
        raise ValueError("empty evaluation loader")
    mean = total / n
    return mean, math.exp(mean)
