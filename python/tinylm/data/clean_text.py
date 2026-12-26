"""Stronger cleaner for language-model training: raw pages -> plain clean text.

Goes beyond clean.py (which keeps pymupdf4llm Markdown): removes markdown/HTML
table syntax, bold hashes, <br>, <sup>, link syntax, separator rows and
collapses whitespace, while keeping the actual words, numbers and headings.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

from .clean import clean_page

_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_ONLY_TABLE_JUNK = re.compile(r"^[\s|:\-]+$")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HEADING = re.compile(r"^\s*#{1,6}\s*")
_TAGS = re.compile(r"<[^>]+>")
_SUP = re.compile(r"<sup>.*?</sup>", re.S)
_PLAIN_FOOTER = re.compile(r"^(?:AIA Engineering Limited\s+\d{1,3}|Annual Report\s+2024-25(?:\s+\d{1,3})?)$")
_SECTION_WORDS = ("Statutory Reports", "Corporate Overview", "Financial Statements")


def _is_running_header_plain(s: str) -> bool:
    if len(s) > 180:
        return False
    hits = sum(1 for w in _SECTION_WORDS if w in s)
    return hits >= 2


def clean_markdown_noise(text: str) -> str:
    text = _SUP.sub("", text)
    text = text.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    text = _MD_LINK.sub(r"\1", text)
    text = _TAGS.sub(" ", text)
    text = html.unescape(text)

    out: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            out.append("")
            continue
        s = s.replace("\t", " ")
        if _TABLE_SEP.match(s) or _ONLY_TABLE_JUNK.match(s):
            continue
        if _PLAIN_FOOTER.match(s) or _is_running_header_plain(s):
            continue
        s = _HEADING.sub("", s)
        s = s.replace("**", "").replace("__", "")
        if "|" in s:
            cells = [c.strip() for c in s.strip("|").split("|")]
            cells = [c for c in cells if c and not _ONLY_TABLE_JUNK.match(c)]
            s = " ".join(cells)
        s = re.sub(r"[ \t]+", " ", s).strip()
        if not s:
            continue
        if _ONLY_TABLE_JUNK.match(s):
            continue
        out.append(s)

    # collapse runs of blank lines
    collapsed: list[str] = []
    for line in out:
        if line == "" and collapsed and collapsed[-1] == "":
            continue
        collapsed.append(line)
    return "\n".join(collapsed).strip()


def reflow_paragraphs(text: str) -> str:
    """Join hard-wrapped lines inside each blank-line-separated block."""
    blocks = re.split(r"\n\s*\n", text)
    out: list[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        out.append(re.sub(r"[ \t]+", " ", " ".join(lines)).strip())
    return "\n\n".join(out)


def clean_corpus_plain(raw_pages_path: str | Path, out_txt: str | Path) -> dict:
    pages = json.loads(Path(raw_pages_path).read_text(encoding="utf-8"))
    cleaned_pages = []
    for p in pages:
        base = clean_page(p["text"])
        txt = clean_markdown_noise(base)
        txt = reflow_paragraphs(txt)
        if txt.strip():
            cleaned_pages.append(txt)
    corpus = "\n\n".join(cleaned_pages) + "\n"
    out = Path(out_txt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(corpus, encoding="utf-8")
    stats = {
        "pages_in": len(pages),
        "pages_kept": len(cleaned_pages),
        "chars": len(corpus),
        "words": len(corpus.split()),
        "lines": corpus.count("\n"),
    }
    print(
        f"cleaned plain {stats['pages_kept']}/{stats['pages_in']} pages -> {out} "
        f"({stats['chars']:,} chars, {stats['words']:,} words)"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean raw pages into plain text for LM training")
    ap.add_argument("--raw", type=Path, default=Path("data/processed/raw_pages.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/corpus_clean.txt"))
    args = ap.parse_args(argv)
    clean_corpus_plain(args.raw, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
