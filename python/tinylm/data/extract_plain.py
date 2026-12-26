"""Plain text PDF extraction with PyMuPDF (reading order), one entry per page.

ppymupdf4llm is great for Markdown, but its table detector sometimes scrambles
prose into column-soup (e.g. "Pursu Regul instruc electro Securi"). For tiny
language-model training we prefer clean natural reading order, so this extractor
uses `page.get_text()` directly and leaves cleaning to clean_text.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def extract_plain(pdf_path: str | Path, out_path: str | Path) -> Path:
    import pymupdf

    pdf_path = Path(pdf_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    doc = pymupdf.open(str(pdf_path))
    pages = [{"page": i + 1, "text": page.get_text("text")} for i, page in enumerate(doc)]
    out_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print(
        f"plain extracted {len(pages)} pages, "
        f"{sum(len(p['text']) for p in pages):,} chars in {time.time()-t0:.1f}s -> {out_path}"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/processed/raw_pages_plain.json"))
    args = ap.parse_args(argv)
    extract_plain(args.pdf, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
