"""Step 1: PDF -> per-page Markdown using pymupdf4llm.

pymupdf4llm keeps headings, lists and tables in readable Markdown order,
which matters for a table-heavy annual report. Output goes to
`data/processed/raw_pages.json` (one entry per page) plus a stats line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def extract(pdf_path: str | Path, out_dir: str | Path) -> Path:
    import pymupdf4llm

    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "raw_pages.json"

    t0 = time.time()
    chunks = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True,
        write_images=False,
        show_progress=False,
    )
    pages = []
    for i, chunk in enumerate(chunks):
        text = chunk["text"] if isinstance(chunk, dict) else str(chunk)
        meta = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
        pages.append({"page": i + 1, "text": text, "metadata": meta})

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)

    total_chars = sum(len(p["text"]) for p in pages)
    print(
        f"extracted {len(pages)} pages, {total_chars:,} chars "
        f"in {time.time() - t0:.1f}s -> {out_path}"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract a PDF to per-page Markdown with pymupdf4llm")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args(argv)
    if not args.pdf.exists():
        print(f"PDF not found: {args.pdf}", file=sys.stderr)
        return 1
    extract(args.pdf, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
