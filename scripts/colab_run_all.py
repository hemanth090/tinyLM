#!/usr/bin/env python3
"""Colab all-in-one driver (runs inside the Colab VM kernel, prints live).

Phases:
  1. prepare: stream FineWeb-Edu -> /content/data (600M tokens)       [skipped if data already there]
  2. benchmark: 30 training steps to measure T4 throughput
  3. full train: 36,622 steps (600M tokens) with checkpointing
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

CODE = "/content/tinylm_code"
DATA = "/content/data"
ART = "/content/artifacts"
TARGET_TOKENS = 600_000_000
FULL_STEPS = 36_622


def run_stream(cmd: str) -> int:
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    rc = p.wait()
    print(f"[exit {rc}] {cmd}", flush=True)
    return rc


def main() -> None:
    t0 = time.time()
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(ART, exist_ok=True)

    # 1) data prep
    prep_ok = (
        os.path.exists(f"{DATA}/tokens.bin")
        and os.path.exists(f"{DATA}/split.json")
        and os.path.exists(f"{DATA}/tokenizer.json")
    )
    if not prep_ok:
        rc = run_stream(
            f"cd {CODE} && python -u scripts/colab_prepare.py --out-dir {DATA} --tokens {TARGET_TOKENS}"
        )
        if rc != 0:
            print("PREP_FAILED", flush=True)
            return
    else:
        print("data already prepared, skipping prep", flush=True)

    tok_dst = f"{ART}/tokenizer.json"
    if not os.path.exists(tok_dst):
        shutil.copyfile(f"{DATA}/tokenizer.json", tok_dst)

    # 2) benchmark 30 steps
    bench_art = "/content/bench_artifacts"
    shutil.rmtree(bench_art, ignore_errors=True)
    os.makedirs(bench_art, exist_ok=True)
    shutil.copyfile(f"{DATA}/tokenizer.json", f"{bench_art}/tokenizer.json")
    print("=== BENCHMARK 30 steps ===", flush=True)
    tb = time.time()
    rc = run_stream(
        f"cd {CODE} && python -u scripts/colab_train.py --data {DATA} --artifacts {bench_art} --benchmark 30"
    )
    bench_s = time.time() - tb
    if rc != 0:
        print("BENCHMARK_FAILED", flush=True)
        return
    sec_per_step = bench_s / 30.0
    steps_per_s = 1.0 / max(sec_per_step, 1e-9)
    tokens_per_s = steps_per_s * 64 * 256
    eta_h = FULL_STEPS * sec_per_step / 3600.0
    print(
        f"BENCHMARK: {sec_per_step:.3f} s/step · {steps_per_s:.2f} steps/s · {tokens_per_s/1e3:.1f}k tok/s · "
        f"full {FULL_STEPS} steps ETA {eta_h:.2f} h",
        flush=True,
    )
    shutil.rmtree(bench_art, ignore_errors=True)

    # 3) full training
    print("=== FULL TRAINING ===", flush=True)
    rc = run_stream(
        f"cd {CODE} && python -u scripts/colab_train.py --data {DATA} --artifacts {ART} --max-steps {FULL_STEPS}"
    )
    if rc != 0:
        print("TRAIN_FAILED", flush=True)
        return
    print(f"ALL_DONE in {(time.time()-t0)/3600.0:.2f} h", flush=True)
    print("files:", sorted(os.listdir(ART)), flush=True)


if __name__ == "__main__":
    main()
