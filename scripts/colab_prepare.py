#!/usr/bin/env python3
"""Colab / remote prep: stream FineWeb-Edu, train byte-level BPE 8192, encode ~600M tokens.

Runs inside the Colab VM. Outputs (in --out-dir, default /content/data):
  tokenizer.json  - contract-compatible with python/tinylm + Blood
  tokens.bin      - little-endian uint16 token ids (~1.2 GB for 600M tokens)
  split.json      - chunk metadata + validation chunk indices
  stats.json      - summary

We use HuggingFace `tokenizers` only for speed at this scale:
  - BPE model, vocab 8192, ByteLevel pretokenizer (GPT-2 regex), initial alphabet = 256 bytes
  - then convert its merges into our contract format (ids 0..255 = raw bytes, id = 256 + rank)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATASET = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"


def train_tokenizer(docs: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


def _byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    # GPT-2 byte-level mapping: unicode char <-> byte
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}
    char_to_byte = {byte_to_char[b]: b for b in range(256)}
    return byte_to_char, char_to_byte


def hf_to_contract(tok: Tokenizer, vocab_size: int) -> tuple[dict, np.ndarray]:
    """Convert an HF ByteLevel BPE tokenizer into our tokenizer.json contract.

    Returns (contract_json, remap_array) where remap_array maps HF token ids
    (base byte ids sorted by unicode char) to contract ids (base byte ids =
    raw byte value 0..255; merged ids 256+rank are unchanged).
    """
    byte_to_char, char_to_byte = _byte_maps()

    def decode_piece(piece: str) -> bytes:
        return bytes(char_to_byte[ch] for ch in piece)

    vocab = tok.get_vocab()  # token str -> id
    # The 256 single-byte tokens must be exactly HF ids 0..255 (in some order).
    byte_hf_id = {b: vocab[byte_to_char[b]] for b in range(256)}
    if set(byte_hf_id.values()) != set(range(256)):
        raise RuntimeError("HF base byte tokens are not ids 0..255")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    tok.save(tmp_path)
    merges_raw = json.loads(Path(tmp_path).read_text(encoding="utf-8"))["model"]["merges"]
    os.unlink(tmp_path)
    id_of_bytes: dict[bytes, int] = {bytes([b]): byte_hf_id[b] for b in range(256)}
    pairs_by_hf_id: dict[int, tuple[int, int]] = {}
    for left, right in merges_raw:
        lb = decode_piece(left)
        rb = decode_piece(right)
        if lb not in id_of_bytes or rb not in id_of_bytes:
            raise RuntimeError(f"merge refers to unknown piece: {left!r} {right!r}")
        a = id_of_bytes[lb]
        b = id_of_bytes[rb]
        full = lb + rb
        if (left + right) not in vocab:
            raise RuntimeError(f"merged piece missing from vocab: {left + right!r}")
        hf_id = vocab[left + right]
        pairs_by_hf_id[hf_id] = (a, b)
        id_of_bytes[full] = hf_id

    n_merges = len(merges_raw)
    expected_ids = list(range(256, 256 + n_merges))
    if sorted(pairs_by_hf_id.keys()) != expected_ids:
        raise RuntimeError("HF merged token ids are not contiguous 256..256+num_merges")

    # Our contract: base ids are raw bytes 0..255, merged ids stay 256 + rank.
    remap_base = {byte_hf_id[b]: b for b in range(256)}
    final_pairs = []
    for hf_id in expected_ids:
        a, b = pairs_by_hf_id[hf_id]
        final_pairs.append([remap_base.get(a, a), remap_base.get(b, b)])

    vocab_size_actual = 256 + len(final_pairs)
    contract = {
        "format_version": 1,
        "type": "byte_level_bpe",
        "pretokenizer": "gpt2",
        "vocab_size": vocab_size_actual,
        "num_merges": len(final_pairs),
        "merges": final_pairs,
        "tokens_b64": [],
    }
    remap = np.arange(vocab_size_actual, dtype="<u2")
    for b in range(256):
        remap[byte_hf_id[b]] = b
    return contract, remap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/data"))
    ap.add_argument("--tokens", type=int, default=600_000_000)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--context-length", type=int, default=256)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tok-docs", type=int, default=4000)
    args = ap.parse_args()

    from datasets import load_dataset

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"streaming {DATASET}/{DATASET_CONFIG} ...", flush=True)
    ds = load_dataset(DATASET, name=DATASET_CONFIG, split="train", streaming=True)

    # 1) collect ~tok-docs documents (~50-150 MB) to train the tokenizer
    tok_docs: list[str] = []
    for i, ex in enumerate(ds):
        tok_docs.append(ex["text"])
        if len(tok_docs) >= args.tok_docs:
            break
    chars = sum(len(d) for d in tok_docs)
    print(f"tokenizer training docs: {len(tok_docs)} ({chars/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    hf_tok = train_tokenizer(tok_docs, args.vocab_size)
    contract, hf_to_our = hf_to_contract(hf_tok, args.vocab_size)
    print(f"tokenizer trained: vocab={contract['vocab_size']} merges={contract['num_merges']} ({time.time()-t0:.1f}s)", flush=True)
    (args.out_dir / "tokenizer.json").write_text(json.dumps(contract, separators=(",", ":")), encoding="utf-8")

    # verify our from-scratch loader accepts it (if the tinylm package is present)
    try:
        import sys
        sys.path.insert(0, "/content/tinylm_code/python")
        from tinylm.tokenizer.io import load_tokenizer
        our = load_tokenizer(args.out_dir / "tokenizer.json")
        sample = tok_docs[0][:500]
        ids_ours = our.encode(sample)
        assert our.decode(ids_ours) == sample
        ids_hf_remapped = [int(hf_to_our[i]) for i in hf_tok.encode(sample).ids]
        print(f"contract tokenizer roundtrip OK; our_ids={len(ids_ours)} hf_remapped={len(ids_hf_remapped)} match={ids_ours == ids_hf_remapped}", flush=True)
        if ids_ours != ids_hf_remapped:
            print("WARNING: our encoding differs from remapped HF encoding on sample", flush=True)
    except ImportError:
        print("tinylm package not on path; skipping contract loader check", flush=True)

    # 2) stream again from the start and encode until target tokens
    ds = load_dataset(DATASET, name=DATASET_CONFIG, split="train", streaming=True)
    hf_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    target = args.tokens
    out_path = args.out_dir / "tokens.bin"
    tokens = np.memmap(out_path, dtype="<u2", mode="w+", shape=(target + 100000,))
    filled = 0
    docs_seen = 0
    batch: list[str] = []
    batch_size = 256

    def flush(buf: list[str]) -> None:
        nonlocal filled
        if not buf:
            return
        encs = hf_tok.encode_batch(buf)
        for e in encs:
            ids = hf_to_our[np.asarray(e.ids, dtype="<u2")]
            take = min(len(ids), target - filled)
            if take > 0:
                tokens[filled : filled + take] = ids[:take]
                filled += take
            if filled >= target:
                break

    t1 = time.time()
    for ex in ds:
        batch.append(ex["text"])
        docs_seen += 1
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
            if filled >= target:
                break
            if docs_seen % 20000 < batch_size:
                rate = filled / max(1e-9, time.time() - t1)
                eta = (target - filled) / max(1e-9, rate)
                print(f"  encoded {filled/1e6:.1f}M/{target/1e6:.0f}M tokens ({filled/target*100:.1f}%) docs={docs_seen} rate={rate/1e3:.0f}k tok/s eta={eta/60:.1f}min", flush=True)
    if filled < target:
        flush(batch)
    tokens.flush()
    del tokens
    print(f"encoded {filled:,} tokens from {docs_seen:,} docs in {time.time()-t1:.1f}s -> {out_path} ({os.path.getsize(out_path)/1e6:.0f} MB)", flush=True)

    # 3) split.json
    chunk_len = args.context_length + 1
    n_chunks = filled // chunk_len
    n_val = max(1, int(round(n_chunks * args.val_fraction)))
    rng = random.Random(args.seed)
    val_chunks = sorted(rng.sample(range(n_chunks), n_val))
    meta = {
        "format_version": 1,
        "dtype": "uint16",
        "vocab_size": contract["vocab_size"],
        "n_tokens": int(filled),
        "context_length": args.context_length,
        "chunk_len": chunk_len,
        "n_chunks": n_chunks,
        "val_fraction": args.val_fraction,
        "val_chunks": val_chunks,
        "seed": args.seed,
        "source": f"{DATASET}/{DATASET_CONFIG}",
    }
    (args.out_dir / "split.json").write_text(json.dumps(meta), encoding="utf-8")
    stats = {
        "tokens": int(filled),
        "docs": docs_seen,
        "n_chunks": n_chunks,
        "val_chunks": n_val,
        "vocab_size": contract["vocab_size"],
        "num_merges": contract["num_merges"],
        "seconds": round(time.time() - t0, 1),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
