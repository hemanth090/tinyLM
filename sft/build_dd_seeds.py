#!/usr/bin/env python3
"""Build passage-level seed dataset for NeMo Data Designer from the cleaned annual report."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tinylm.data.clean import clean_page
from tinylm.data.clean_text import clean_markdown_noise, reflow_paragraphs

RAW = ROOT / "data" / "processed" / "raw_pages_plain.json"
OUT = ROOT / "sft" / "dd_seeds.parquet"
MAX_CHARS = 2400


def chunk_paragraphs(text: str, max_chars: int) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > max_chars:
            # split long paragraph by sentences
            sents = re.split(r"(?<=[.!?])\s+", p)
            for s in sents:
                if len(cur) + len(s) + 1 > max_chars and cur:
                    chunks.append(cur.strip()); cur = ""
                cur = (cur + " " + s).strip()
            continue
        if len(cur) + len(p) + 2 > max_chars and cur:
            chunks.append(cur.strip()); cur = ""
        cur = (cur + "\n\n" + p).strip() if cur else p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def main():
    pages = json.loads(RAW.read_text(encoding="utf-8"))
    rows = []
    sid = 0
    for p in pages:
        txt = reflow_paragraphs(clean_markdown_noise(clean_page(p["text"])))
        if len(txt) < 250:
            continue
        for ch in chunk_paragraphs(txt, MAX_CHARS):
            if len(ch) < 250:
                continue
            sid += 1
            rows.append({"seed_id": f"seed{sid:04d}", "page": int(p["page"]), "passage": ch})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} passages from {df['page'].nunique()} pages; "
          f"chars min/median/max = {df['passage'].str.len().min()}/{int(df['passage'].str.len().median())}/{df['passage'].str.len().max()}")


if __name__ == "__main__":
    main()
