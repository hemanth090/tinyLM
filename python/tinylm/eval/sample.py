"""Text generation helpers."""

from __future__ import annotations

import torch

from ..tokenizer.io import load_tokenizer


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    device: str = "cpu",
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    top_k: int | None = 50,
    greedy: bool = False,
) -> str:
    was_training = model.training
    model.eval()
    ids = tokenizer.encode(prompt) if prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        greedy=greedy,
    )
    if was_training:
        model.train()
    return tokenizer.decode(out[0].tolist())


__all__ = ["generate_text", "load_tokenizer"]
