"""Parity: the same prompt must give the same next-token logits in PyTorch and Blood."""

import subprocess
from pathlib import Path

import numpy as np
import torch

from tinylm.tokenizer.io import load_tokenizer
from tinylm.train.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BLOOD_BIN = ROOT / "blood" / "tinylm-infer" / "bin" / "tinylm-infer"


def test_blood_parity_on_smoke_model():
    export_dir = ROOT / "models" / "tinylm-1m" / "export"
    ckpt = ROOT / "models" / "tinylm-1m" / "best.pt"
    tok_path = ROOT / "models" / "tinylm-1m" / "tokenizer.json"
    if not (export_dir / "manifest.json").exists() or not ckpt.exists() or not BLOOD_BIN.exists():
        return

    model, ck = load_checkpoint(ckpt, "cpu")
    model.eval()
    tok = load_tokenizer(tok_path)
    ids = tok.encode("AIA Engineering Limited")
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
    ref = logits[0, -1].numpy()

    out = subprocess.run(
        [str(BLOOD_BIN), "--dir", str(export_dir), "--ids", ",".join(map(str, ids)), "--dump-logits"],
        check=True,
        capture_output=True,
        text=True,
    )
    got = np.array([float(line) for line in out.stdout.split()], dtype=np.float32)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 1e-3, f"max diff {np.abs(got - ref).max()}"
    assert int(got.argmax()) == int(ref.argmax())
