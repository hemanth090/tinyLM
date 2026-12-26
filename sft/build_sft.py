#!/usr/bin/env python3
"""Build a high-quality closed-book SFT dataset from the AIA Engineering annual report.

Sources (all numeric/factual, verified verbatim against raw PyMuPDF page text):
  1. Notes to the standalone & consolidated financial statements: label + value rows.
  2. Standalone & consolidated Balance Sheet and Statement of Profit and Loss line items.

Each (statement, note, label) is kept only if unambiguous (exactly one current-year value across
all occurrences). Current-year and previous-year question variants are generated when both values
are present. All facts colliding with any golden-100 answer are removed (no test leakage).

Outputs:
  sft/sft_all.jsonl   all pairs
  sft/sft_train.jsonl 90% deterministic split
  sft/sft_dev.jsonl   10% deterministic split (for early stopping)
  sft/stats.json
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "processed" / "raw_pages_plain.json"
GOLD = ROOT / "eval" / "golden_qa.jsonl"
OUT_DIR = ROOT / "sft"

NUM_RE = re.compile(r"^(?:\d[\d,]*(?:\.\d+)?)$")
STOP_START = re.compile(
    r"^(?:of|and|or|for|to|in|on|at|the|as|with|from|by|is|are|being|representing|including|excluding|"
    r"less|add|note|particulars|as at|year ended|during the|previous)\b",
    re.I,
)
STOP_END = re.compile(r"(?:\b(?:of|and|to|the|for|in|a|an|with|by|from|on|at|or)|/)$", re.I)
GENERIC_LABELS = {
    "total", "total:", "sub total", "subtotal", "others", "other", "balance", "gross", "net",
    "opening balance", "closing balance", "total assets", "total liabilities", "total equity", "total income",
    "total expenses", "additions", "deletions", "additions during the year", "deletions during the year",
    "depreciation for the year", "impairment for the year", "balance at the beginning of the year",
    "balance at the end of the year", "profit for the year", "profit for the period",
}
SKIP_NOTE_TITLES = (
    "INVESTMENTS", "RATIOS", "EARNINGS PER SHARE", "SHARE CAPITAL", "RELATIONSHIP WITH STRUCK OFF",
    "FINANCIAL RISK MANAGEMENT", "FAIR VALUE MEASUREMENTS", "AGEING OF",
)
BAD_SUBSTR = ("face value", "fully paid", "previous year", "(contd", "refer note", "note ", "(`", "rs.", "`", "[", "]", " each")
RANGE_LABEL = re.compile(r"^(?:\d+\s*[-–]\s*\d+|\d+\s*(?:days?|months?|years?)|up to\b|above\b|below\b)", re.I)


def nws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def canon(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace(",", "").replace("₹", ""))


def clean_label(s: str) -> str:
    s = nws(s)
    s = re.sub(r"[*#]+$", "", s).strip()
    s = re.sub(r"\s*\(see note.*$", "", s, flags=re.I).strip()
    return s


def label_ok(s: str) -> bool:
    s = clean_label(s)
    if not (5 <= len(s) <= 95):
        return False
    if not re.search(r"[A-Za-z]", s):
        return False
    if NUM_RE.match(s):
        return False
    low = s.lower()
    if low in GENERIC_LABELS:
        return False
    if not s[0].isupper():
        return False
    if RANGE_LABEL.match(s):
        return False
    if STOP_START.search(s) or STOP_END.search(s):
        return False
    if any(b in low for b in BAD_SUBSTR):
        return False
    if len(s.split()) == 1 and low in {"income", "expenses", "assets", "liabilities", "equity", "provisions"}:
        return False
    return True


def clean_title(t: str) -> str:
    t = re.sub(r"\s*\(CONTD\.?\)\s*$", "", t.strip(), flags=re.I)
    t = re.sub(r"\s*CONT['’]?D\.?\s*$", "", t, flags=re.I)
    t = re.sub(r"[*#]+$", "", t).strip()
    return nws(t)


def parse_notes(pages, page_range, statement):
    """Yield dicts: page, note, title, label, cur, prev, period."""
    out = []
    cur_note, cur_title = None, ""
    for pn in page_range:
        lines = [l.strip() for l in pages[pn - 1]["text"].splitlines() if l.strip()]
        blocks, cur = [], []
        for ln in lines:
            m = re.match(r"^NOTE\s*(\d+)\s*[:\-]?\s*(.*)$", ln)
            if m:
                if cur:
                    blocks.append((cur_note, cur_title, cur))
                cur_note = int(m.group(1))
                cur_title = clean_title(m.group(2)) or cur_title
                cur = []
            else:
                cur.append(ln)
        if cur:
            blocks.append((cur_note, cur_title, cur))
        for nn, title, blk in blocks:
            if nn is None:
                continue
            if any(x in title.upper() for x in SKIP_NOTE_TITLES):
                continue
            bl = "\n".join(blk)
            if "Lakhs" not in bl:
                continue
            for i, ln in enumerate(blk[:-1]):
                if not label_ok(ln):
                    continue
                if re.match(r"^(NOTE|Particulars|As at|Year ended|31 March|Annual Report|Statutory Reports|Corporate Overview|Financial Statements)\b", ln):
                    continue
                nxt = blk[i + 1]
                if not NUM_RE.match(nxt):
                    continue
                prev = None
                if i + 2 < len(blk) and NUM_RE.match(blk[i + 2]):
                    prev = blk[i + 2]
                # period: nearest backwards table header ("Year ended" vs "As at")
                period = "year" if re.search(r"year ended", bl, re.I) else "asat"
                for k in range(i - 1, max(-1, i - 16), -1):
                    lk = blk[k].lower()
                    if "year ended" in lk:
                        period = "year"; break
                    if re.match(r"^as at\b", lk):
                        period = "asat"; break
                out.append({
                    "page": pn, "note": nn, "title": title, "label": clean_label(ln),
                    "cur": nxt, "prev": prev, "period": period, "statement": statement,
                })
    return out


def parse_statement(pages, pn, statement, period):
    lines = [l.strip() for l in pages[pn - 1]["text"].splitlines() if l.strip()]
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if (
            3 <= len(ln) <= 95
            and re.search(r"[A-Za-z]", ln)
            and not NUM_RE.match(ln)
            and not re.match(
                r"^(Particulars|Note|As at|Year ended|31 March|Annual Report|Standalone|Consolidated|"
                r"Financial Statements|Statutory Reports|Corporate Overview|AIA Engineering)", ln
            )
        ):
            j = i + 1
            if j < len(lines) and re.match(r"^\d+(\s*\([a-z]\))?$", lines[j]):
                j += 1
            if j + 1 < len(lines) and NUM_RE.match(lines[j]) and NUM_RE.match(lines[j + 1]):
                v1, v2 = lines[j], lines[j + 1]
                if label_ok(ln):
                    out.append({
                        "page": pn, "note": None, "title": statement, "label": clean_label(ln),
                        "cur": v1, "prev": v2, "period": period, "statement": statement,
                    })
                    i = j + 2
                    continue
        i += 1
    return out


def make_pairs(fact, idx_start, gold_forms):
    stmt_word = fact["statement"]  # "standalone" or "consolidated"
    title = fact["title"]
    label = fact["label"]
    pairs = []
    if fact["note"] is not None:
        ctx = f"{stmt_word} financial statements, Note {fact['note']} — {title}"
    else:
        ctx = title
    if fact["period"] == "year":
        q_cur = f"In the {ctx}, what was '{label}' for FY 2024-25 (₹ in Lakhs)?"
        q_prev = f"In the {ctx}, what was '{label}' for FY 2023-24 (₹ in Lakhs)?"
    else:
        q_cur = f"In the {ctx}, what was '{label}' as at 31 March, 2025 (₹ in Lakhs)?"
        q_prev = f"In the {ctx}, what was '{label}' as at 31 March, 2024 (₹ in Lakhs)?"
    for q, a in [(q_cur, fact["cur"]), (q_prev, fact["prev"])]:
        if a is None:
            continue
        if canon(a) in gold_forms:
            continue  # never leak a golden answer into SFT
        pairs.append({
            "statement": stmt_word, "source": "notes" if fact["note"] is not None else "statement",
            "page": fact["page"], "label": label, "question": q, "answer": a, "unit": "₹ in Lakhs",
        })
    return pairs


def main() -> None:
    pages = json.loads(PAGES.read_text(encoding="utf-8"))
    gold = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_forms = set()
    for g in gold:
        for a in [g["answer"]] + g["aliases"]:
            gold_forms.add(canon(a))

    # ---- notes: keep only unambiguous (statement, note, label)
    facts = []
    for statement, rng in [("standalone", range(180, 227)), ("consolidated", range(256, 304))]:
        raw = parse_notes(pages, rng, statement)
        by_key = defaultdict(list)
        for f in raw:
            by_key[(f["statement"], f["note"], f["label"].lower())].append(f)
        for key, lst in by_key.items():
            curs = {x["cur"] for x in lst}
            prevs = {x["prev"] for x in lst if x["prev"]}
            if len(curs) != 1:
                continue  # ambiguous: same label, different values in same note
            f = dict(lst[0])
            if f["prev"] is not None and len(prevs) != 1:
                f["prev"] = None  # drop ambiguous prior-year variant, keep current-year
            facts.append(f)
    n_notes_facts = len(facts)

    # ---- primary statements
    stmt_specs = [
        (164, "standalone", "Standalone Balance Sheet", "asat"),
        (165, "standalone", "Standalone Statement of Profit and Loss", "year"),
        (236, "consolidated", "Consolidated Balance Sheet", "asat"),
        (237, "consolidated", "Consolidated Statement of Profit and Loss", "year"),
    ]
    big_label_skip = {"particulars", "note", "income", "expenses", "assets", "equity", "liabilities", "total"}
    for pn, statement, title, period in stmt_specs:
        got = parse_statement(pages, pn, statement, period)
        for f in got:
            if f["label"].lower() in big_label_skip:
                continue
            f["title"] = title
            facts.append(f)

    # dedupe facts by (statement,title,label,cur,prev)
    seen = set()
    uniq = []
    for f in facts:
        k = (f["statement"], f["title"], f["label"].lower(), f["cur"], f["prev"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(f)

    pairs = []
    for f in uniq:
        pairs.extend(make_pairs(f, len(pairs), gold_forms))
    # dedupe identical questions
    seenq = set()
    final = []
    for p in pairs:
        if p["question"] in seenq:
            continue
        seenq.add(p["question"])
        final.append(p)

    # attach ids, prompt/completion, deterministic train/dev split
    rng = random.Random(42)
    order = list(range(len(final)))
    rng.shuffle(order)
    dev_ids = set(order[: max(1, int(round(len(final) * 0.1)))])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {"all": (OUT_DIR / "sft_all.jsonl").open("w", encoding="utf-8"),
             "train": (OUT_DIR / "sft_train.jsonl").open("w", encoding="utf-8"),
             "dev": (OUT_DIR / "sft_dev.jsonl").open("w", encoding="utf-8")}
    by_source = defaultdict(int)
    by_year = defaultdict(int)
    for i, p in enumerate(final):
        rec = {
            "id": f"sft{i+1:05d}", "question": p["question"], "answer": p["answer"],
            "prompt": f"Question: {p['question']}\nAnswer: ",
            "completion": p["answer"],
            "text": f"Question: {p['question']}\nAnswer: {p['answer']}",
            "source": p["source"], "statement": p["statement"], "page": p["page"], "unit": p["unit"],
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        files["all"].write(line)
        if i in dev_ids:
            files["dev"].write(line); rec_split = "dev"
        else:
            files["train"].write(line); rec_split = "train"
        by_source[p["source"]] += 1
        by_year["2024-25" if i % 2 == 0 else "check"] += 1
    for f in files.values():
        f.close()

    stats = {
        "total_pairs": len(final),
        "train": len(final) - len(dev_ids),
        "dev": len(dev_ids),
        "notes_facts_unambiguous": n_notes_facts,
        "facts_total": len(uniq),
        "by_source": dict(by_source),
        "categories": ["notes", "statement"],
        "leakage_filter": f"removed any pair whose answer matches one of {len(gold_forms)} golden answer forms",
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print("\nSamples:")
    for p in final[:8]:
        print(" Q:", p["question"])
        print(" A:", p["answer"])


if __name__ == "__main__":
    main()
