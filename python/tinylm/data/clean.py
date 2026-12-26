"""Step 2: clean the per-page Markdown from pymupdf4llm into one corpus file.

Removes page furniture that would otherwise teach the model nonsense:
  - running headers ("Statutory Reports | Corporate Overview | Financial Statements")
  - running footers ("AIA Engineering Limited<sup>47</sup>", "Annual Report **2024-25**")
  - bare page numbers and HTML comments
Also repairs hyphenated line breaks and collapses whitespace.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_SECTION = r"(?:Financial Statements|Corporate Overview|Statutory Reports)"
_RUNNING_HEADER = re.compile(
    rf"^(?:<mark>\s*)?{_SECTION}(?:\s*</mark>)?"
    rf"(?:\s*(?:<mark>\s*)?{_SECTION}(?:\s*</mark>)?)*$"
)
_FOOTER_COMPANY = re.compile(r"^AIA Engineering Limited\s*<sup>\d+</sup>$")
_FOOTER_ANNUAL = re.compile(r"^Annual Report\s+\*\*2024-25\*\*$")
_MARK_JUNK = re.compile(r"^<mark>\s*[`'\".,]*\s*</mark>$")
_PAGE_NUMBER = re.compile(r"^(?:\d{1,3}|[ivxlcdm]{1,6})$")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_EMPTY_TAG_LINE = re.compile(r"^<mark>\s*</mark>$")


def clean_page(text: str) -> str:
    text = _HTML_COMMENT.sub("", text)
    out: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        if (
            _RUNNING_HEADER.match(stripped)
            or _FOOTER_COMPANY.match(stripped)
            or _FOOTER_ANNUAL.match(stripped)
            or _MARK_JUNK.match(stripped)
            or _EMPTY_TAG_LINE.match(stripped)
            or _PAGE_NUMBER.match(stripped)
            or stripped in {"*", "`"}
        ):
            continue
        out.append(line)

    # Join hyphenated word breaks, but never touch markdown table rows.
    joined: list[str] = []
    i = 0
    while i < len(out):
        cur = out[i]
        if (
            cur
            and not cur.lstrip().startswith("|")
            and cur.rstrip().endswith("-")
            and i + 1 < len(out)
            and out[i + 1][:1].islower()
        ):
            nxt = out[i + 1].lstrip()
            joined.append(cur.rstrip()[:-1] + nxt)
            i += 2
            continue
        joined.append(cur)
        i += 1

    # Collapse runs of blank lines to a single blank line.
    collapsed: list[str] = []
    for line in joined:
        if line == "" and collapsed and collapsed[-1] == "":
            continue
        collapsed.append(line)
    while collapsed and collapsed[0] == "":
        collapsed.pop(0)
    while collapsed and collapsed[-1] == "":
        collapsed.pop()
    return "\n".join(collapsed)


def clean_corpus(raw_pages_path: str | Path, out_md: str | Path) -> dict:
    pages = json.loads(Path(raw_pages_path).read_text(encoding="utf-8"))
    cleaned_pages = []
    for p in pages:
        c = clean_page(p["text"])
        if c.strip():
            cleaned_pages.append(c)
    corpus = "\n\n".join(cleaned_pages) + "\n"
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(corpus, encoding="utf-8")
    stats = {
        "pages_in": len(pages),
        "pages_kept": len(cleaned_pages),
        "chars": len(corpus),
        "words": len(corpus.split()),
        "lines": corpus.count("\n"),
    }
    print(
        f"cleaned {stats['pages_kept']}/{stats['pages_in']} pages -> {out_md} "
        f"({stats['chars']:,} chars, {stats['words']:,} words)"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean raw per-page Markdown into corpus.md")
    ap.add_argument("--raw", type=Path, default=Path("data/processed/raw_pages.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/corpus.md"))
    args = ap.parse_args(argv)
    clean_corpus(args.raw, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
