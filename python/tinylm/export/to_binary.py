"""Export a PyTorch checkpoint into the Blood-readable contract files.

Outputs (in out_dir):
  - manifest.json : format version, model config, ordered tensor table
  - model.bin     : raw little-endian f32 tensors, laid out in manifest order
  - tokenizer.json: copied tokenizer (same contract Blood loads)
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

MANIFEST_FORMAT_VERSION = 1


def export_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    tokenizer_src: str | Path | None = None,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    state = ckpt["state_dict"]

    tensors_meta = []
    offset = 0
    with (out_dir / "model.bin").open("wb") as f:
        for name, tensor in state.items():
            arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
            data = arr.tobytes(order="C")
            shape = list(arr.shape)
            tensors_meta.append(
                {
                    "name": name,
                    "shape": shape,
                    "offset": offset,
                    "n_elements": int(arr.size),
                }
            )
            f.write(data)
            offset += len(data)

    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "model": {
            "name": mc["name"],
            "vocab_size": mc["vocab_size"],
            "context_length": mc["context_length"],
            "n_layers": mc["n_layers"],
            "d_model": mc["d_model"],
            "n_heads": mc["n_heads"],
            "head_dim": mc["d_model"] // mc["n_heads"],
            "ffn_hidden": mc["ffn_hidden"],
            "tie_embeddings": mc["tie_embeddings"],
            "layernorm_eps": mc["layernorm_eps"],
            "activation": "gelu_tanh",
            "positional": "learned",
            "head_bias": False,
        },
        "dtype": "f32",
        "byte_order": "little",
        "total_elements": sum(t["n_elements"] for t in tensors_meta),
        "total_bytes": offset,
        "tensors": tensors_meta,
        "tokenizer": "tokenizer.json",
        "checkpoint_step": int(ckpt.get("step", 0)),
        "val_loss": ckpt.get("val_loss"),
    }
    if tokenizer_src is not None:
        shutil.copyfile(tokenizer_src, out_dir / "tokenizer.json")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"exported {len(tensors_meta)} tensors, {manifest['total_elements']:,} elements, "
        f"{offset / 1e6:.1f} MB -> {out_dir}"
    )
    return manifest_path
