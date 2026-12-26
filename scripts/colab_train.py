#!/usr/bin/env python3
"""Colab / remote trainer for TinyLM on a pre-tokenized corpus.

Example (inside Colab VM, after python/tinylm_code was unpacked):
  python /content/tinylm_code/scripts/colab_train.py \
      --config /content/tinylm_code/configs/tinylm-30m-600m.toml \
      --data /content/data --artifacts /content/artifacts --benchmark 20

Runs full training when --benchmark is omitted. Uses CUDA + fp16 autocast when
available (our train loop handles that automatically for device = "cuda").
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "tinylm-30m-600m.toml")
    ap.add_argument("--data", type=Path, default=Path("/content/data"))
    ap.add_argument("--artifacts", type=Path, default=Path("/content/artifacts"))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--benchmark", type=int, default=None, help="run this many steps then exit (timing test)")
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    from tinylm.config import load_config
    from tinylm.train.loop import train_model

    cfg = load_config(args.config)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    tok_src = args.data / "tokenizer.json"
    tok_dst = args.artifacts / "tokenizer.json"
    if tok_src.exists() and not tok_dst.exists():
        shutil.copyfile(tok_src, tok_dst)

    prompts = [
        "The history of the Roman Empire",
        "In a recent study, researchers found that",
        "The company reported revenue of",
    ]
    max_steps = args.max_steps
    if args.benchmark is not None:
        max_steps = args.benchmark
        print(f"BENCHMARK: {max_steps} steps", flush=True)
    print(f"config={cfg.model.name} params={cfg.model.expected_params:,} steps={max_steps or cfg.train.max_steps}", flush=True)
    train_model(cfg, args.data, args.artifacts, resume=args.resume, max_steps=max_steps, prompts=prompts)
    print("TRAIN_SCRIPT_DONE", flush=True)


if __name__ == "__main__":
    main()
