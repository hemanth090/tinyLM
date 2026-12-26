"""Checkpoint save/load. Checkpoints hold model weights + config + step + val loss."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from ..config import Config
from ..model import build_model


def save_checkpoint(path: str | Path, model, cfg: Config, step: int, val_loss: float | None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "format_version": 1,
            "model_config": asdict(cfg.model),
            "step": int(step),
            "val_loss": None if val_loss is None else float(val_loss),
            "state_dict": state,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    from ..config import ModelConfig

    cfg = ModelConfig(**ckpt["model_config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    return model, ckpt
