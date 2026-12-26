#!/usr/bin/env python3
"""Independent verification of eval/golden_qa.jsonl against the raw PDF page text."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval" / "golden_qa.jsonl"
PAGES = ROOT / "data" / "processed" / "raw_pages_plain.json"


def nws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def nans(s: str) -> str:
    return re.sub(r"\s+", "", s.lower()).replace(",", "")


def main() -> int:
    items = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    pages = {p["page"]: nws(p["text"]) for p in json.loads(PAGES.read_text(encoding="utf-8"))}
    errs = []
    if len(items) != 100:
        errs.append(f"expected 100 items, got {len(items)}")
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        errs.append("duplicate ids")
    req = {"id", "category", "unit", "type", "question", "answer", "aliases", "evidence", "distractors"}
    for it in items:
        qid = it.get("id", "?")
        if not req.issubset(it):
            errs.append(f"{qid}: missing fields {req - set(it)}")
            continue
        page = it["evidence"]["page"]
        quote = nws(it["evidence"]["quote"])
        if page not in pages:
            errs.append(f"{qid}: bad page {page}")
            continue
        if quote not in pages[page]:
            errs.append(f"{qid}: quote not verbatim on page {page}")
        if not any(nans(a) in nans(quote) for a in [it["answer"]] + it["aliases"]):
            errs.append(f"{qid}: answer/alias not in quote")
        al = [nans(x) for x in [it["answer"]] + it["aliases"]]
        if len(it["distractors"]) != 3:
            errs.append(f"{qid}: needs 3 distractors")
        dset = [nans(d) for d in it["distractors"]]
        if len(set(dset)) != len(dset):
            errs.append(f"{qid}: duplicate distractors")
        if any(d in al or a in [d] for d in dset for a in al):
            errs.append(f"{qid}: distractor overlaps answer")
        if not it["question"].strip().endswith("?"):
            errs.append(f"{qid}: question should end with ?")
    if errs:
        print("VERIFY FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    print(f"VERIFY OK: {len(items)} items, all quotes verbatim, all answers in evidence, categories={cats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
