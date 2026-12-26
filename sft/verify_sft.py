#!/usr/bin/env python3
"""Verify the SFT dataset: verbatim answers, no golden-set leakage, clean splits."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "sft"
PAGES = ROOT / "data" / "processed" / "raw_pages_plain.json"
GOLD = ROOT / "eval" / "golden_qa.jsonl"


def canon(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace(",", "").replace("₹", ""))


def load(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    pages = {p["page"]: re.sub(r"\s+", " ", p["text"]) for p in json.loads(PAGES.read_text(encoding="utf-8"))}
    gold = load(GOLD)
    gold_forms = set()
    for g in gold:
        for a in [g["answer"]] + g["aliases"]:
            gold_forms.add(canon(a))
    all_rows = load(SFT / "sft_all.jsonl")
    train = load(SFT / "sft_train.jsonl")
    dev = load(SFT / "sft_dev.jsonl")
    errs = []
    ids = [r["id"] for r in all_rows]
    if len(set(ids)) != len(ids):
        errs.append("duplicate ids")
    if len({r["question"] for r in all_rows}) != len(all_rows):
        errs.append("duplicate questions")
    train_ids = {r["id"] for r in train}
    dev_ids = {r["id"] for r in dev}
    if train_ids & dev_ids:
        errs.append("train/dev overlap")
    if train_ids | dev_ids != set(ids):
        errs.append("train+dev != all")
    for r in all_rows:
        if r["answer"] not in pages.get(r["page"], ""):
            errs.append(f"{r['id']}: answer not literal on page {r['page']}")
        if not r["question"].endswith("?"):
            errs.append(f"{r['id']}: question does not end with ?")
        if r["prompt"] != f"Question: {r['question']}\nAnswer: ":
            errs.append(f"{r['id']}: prompt mismatch")
        if r["completion"] != r["answer"]:
            errs.append(f"{r['id']}: completion mismatch")
        if canon(r["answer"]) in gold_forms:
            errs.append(f"{r['id']}: leaks a golden answer ({r['answer']})")
    if errs:
        print("SFT VERIFY FAILED:")
        for e in errs[:30]:
            print("  -", e)
        return 1
    print(f"SFT VERIFY OK: {len(all_rows)} pairs ({len(train)} train / {len(dev)} dev), "
          f"sources={dict(Counter(r['source'] for r in all_rows))}, "
          f"statements={dict(Counter(r['statement'] for r in all_rows))}, no golden leakage, all answers verbatim on cited pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
