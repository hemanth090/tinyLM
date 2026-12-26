"""Torch Dataset over tokens.bin + split.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenChunks(Dataset):
    """Yields (x, y) of length context_length; y is x shifted by one token."""

    def __init__(self, data_dir: str | Path, split: str = "train"):
        data_dir = Path(data_dir)
        meta = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
        self.context_length = int(meta["context_length"])
        self.chunk_len = int(meta["chunk_len"])
        self.vocab_size = int(meta["vocab_size"])
        n_tokens = int(meta["n_tokens"])
        # memmap: works for small local shards and 600M-token (1.2 GB) shards alike
        self.tokens = np.memmap(
            data_dir / "tokens.bin", dtype="<u2", mode="r", shape=(n_tokens,)
        )
        n_chunks = int(meta["n_chunks"])
        val_set = set(int(i) for i in meta["val_chunks"])
        if split == "val":
            self.indices = sorted(val_set)
        elif split == "train":
            self.indices = [i for i in range(n_chunks) if i not in val_set]
        else:
            self.indices = list(range(n_chunks))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.indices[i] * self.chunk_len
        chunk = self.tokens[start : start + self.chunk_len].astype(np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y
