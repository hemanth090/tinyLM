"""Save/load the tokenizer contract file `tokenizer.json` (shared with Blood)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .bpe import ByteLevelBPE

FORMAT_VERSION = 1


def save_tokenizer(tok: ByteLevelBPE, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "type": "byte_level_bpe",
        "pretokenizer": tok.pretokenizer,
        "vocab_size": tok.vocab_size,
        "num_merges": len(tok.merges),
        # merges in rank order; token id = 256 + rank
        "merges": [[a, b] for a, b in tok.merges],
        # human/debug convenience only: each token's raw bytes, base64-encoded
        "tokens_b64": [
            base64.b64encode(tok._id_to_bytes[i]).decode("ascii")
            for i in range(tok.vocab_size)
        ],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def load_tokenizer(path: str | Path) -> ByteLevelBPE:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") != "byte_level_bpe":
        raise ValueError(f"unsupported tokenizer type: {payload.get('type')}")
    merges = [(int(a), int(b)) for a, b in payload["merges"]]
    vocab_size = int(payload.get("vocab_size", 256 + len(merges)))
    if vocab_size != 256 + len(merges):
        raise ValueError("tokenizer vocab_size does not match 256 + len(merges)")
    return ByteLevelBPE(
        vocab_size=vocab_size,
        merges=merges,
        pretokenizer=payload.get("pretokenizer", "gpt2"),
    )
