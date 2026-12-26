"""Step 3: corpus.md -> tokens.bin (uint16 ids) + split.json.

Chunks are contiguous windows of `context_length + 1` tokens. Validation chunks
are picked at random (seeded) across the whole document, so the validation set
looks like the document instead of just its last section.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from tinylm.tokenizer.io import load_tokenizer


def prepare(
    corpus_path: Path,
    tokenizer_path: Path,
    out_dir: Path,
    context_length: int = 256,
    val_fraction: float = 0.05,
    seed: int = 1337,
) -> dict:
    tok = load_tokenizer(tokenizer_path)
    text = corpus_path.read_text(encoding="utf-8")
    ids = tok.encode(text)
    if not ids:
        raise ValueError("tokenizer produced zero tokens")
    if max(ids) >= tok.vocab_size:
        raise ValueError("token id out of vocabulary range")
    ids_arr = np.asarray(ids, dtype="<u2")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokens.bin").write_bytes(ids_arr.tobytes())

    chunk_len = context_length + 1
    n_chunks = len(ids) // chunk_len
    n_val = max(1, int(round(n_chunks * val_fraction)))
    rng = random.Random(seed)
    val_chunks = sorted(rng.sample(range(n_chunks), n_val))
    meta = {
        "format_version": 1,
        "dtype": "uint16",
        "vocab_size": tok.vocab_size,
        "n_tokens": len(ids),
        "chars": len(text),
        "chars_per_token": round(len(text) / len(ids), 3),
        "context_length": context_length,
        "chunk_len": chunk_len,
        "n_chunks": n_chunks,
        "val_fraction": val_fraction,
        "val_chunks": val_chunks,
        "seed": seed,
    }
    (out_dir / "split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"prepared {len(ids):,} tokens ({meta['chars_per_token']} chars/token), "
        f"{n_chunks} chunks of {chunk_len}: "
        f"{n_chunks - n_val} train / {n_val} val -> {out_dir}"
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Encode corpus.md into tokens.bin + split.json")
    ap.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.md"))
    ap.add_argument("--tokenizer", type=Path, default=Path("models/tinylm-30m/tokenizer.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--context-length", type=int, default=256)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)
    prepare(
        args.corpus,
        args.tokenizer,
        args.out_dir,
        args.context_length,
        args.val_fraction,
        args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
