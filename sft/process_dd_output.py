#!/usr/bin/env python3
"""Post-process NeMo Data Designer output → fine-tuning-ready JSONL (SFT prompt + chat format).

Filters:
  - judge says grounded=Yes, self_contained=Yes, concise=Yes
  - question != NOT_ANSWERABLE and ends with '?'
  - answer is short and its normalized form literally occurs in the seed passage
  - no overlap with golden-100 answers / near-duplicate questions (leakage guard)
  - dedupe questions
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "sft" / "dd_artifacts"
GOLD = ROOT / "eval" / "golden_qa.jsonl"
OUT = ROOT / "sft"


def canon(s: str) -> str:
    s = s.lower().replace("₹", "").replace("`", "").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", s).strip(" .;:\"'")


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", nargs="+", type=Path, default=[ART])
    ap.add_argument("--prefix", type=str, default="dd_sft")
    args = ap.parse_args()
    # find final dataset parquet files
    candidates = sorted(p.resolve() for art in args.art for p in Path(art).rglob("*.parquet"))
    if not candidates:
        raise SystemExit(f"no parquet files under {ART}")
    # choose the largest/most recent dataset parquet (exclude config/etc)
    parquet_files = [p for p in candidates if "final_dataset" in str(p).lower() or "dataset" in p.name.lower()]
    files = parquet_files or candidates
    print("reading:", [str(p.relative_to(ROOT)) for p in files])
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

    def field(v, key):
        if isinstance(v, dict):
            return v.get(key, "")
        try:
            return v[key]
        except Exception:
            return ""

    gold = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_ans = {canon(a) for g in gold for a in [g["answer"]] + g["aliases"]}
    gold_qwords = [words(g["question"]) for g in gold]

    stats = Counter()
    raw_rows, kept = [], []
    seen_q = set()
    for i, r in df.iterrows():
        stats["raw"] += 1
        qa = r["question_answer"]
        qc = r["qa_check"]
        question = str(field(qa, "question")).strip()
        answer = str(field(qa, "answer")).strip()
        passage = str(r["passage"])
        page = int(r["page"])
        judge = {k: str(field(qc, k)) for k in ("grounded", "self_contained", "concise", "reason")}
        rec = {"seed_id": str(r.get("seed_id", "")), "page": page, "passage": passage,
               "question_answer": {"question": question, "answer": answer}, "qa_check": judge}
        raw_rows.append(rec)
        if judge["grounded"] != "Yes" or judge["self_contained"] != "Yes" or judge["concise"] != "Yes":
            stats["rejected_judge"] += 1; continue
        if not question or question == "NOT_ANSWERABLE" or not question.endswith("?") or not answer:
            stats["rejected_format"] += 1; continue
        if canon(answer) not in canon(passage):
            stats["rejected_answer_not_in_passage"] += 1; continue
        if len(answer.split()) > 14:
            stats["rejected_answer_too_long"] += 1; continue
        if canon(answer) in gold_ans:
            stats["rejected_golden_answer_overlap"] += 1; continue
        qw = words(question)
        dup = False
        for gqw in gold_qwords:
            j = len(qw & gqw) / max(1, len(qw | gqw))
            if j >= 0.72:
                dup = True; break
        if dup:
            stats["rejected_golden_question_overlap"] += 1; continue
        qkey = canon(question)
        if qkey in seen_q:
            stats["rejected_duplicate_question"] += 1; continue
        seen_q.add(qkey)
        stats["kept"] += 1
        kept.append({
            "question": question, "answer": answer, "page": page, "seed_id": rec["seed_id"],
            "passage": passage, "judge_reason": judge["reason"],
        })

    rng = random.Random(42)
    order = list(range(len(kept))); rng.shuffle(order)
    dev_idx = set(order[: max(1, int(round(len(kept) * 0.1)))] if kept else set())
    OUT.mkdir(parents=True, exist_ok=True)
    pref = args.prefix
    f_all = (OUT / f"{pref}_all.jsonl").open("w", encoding="utf-8")
    f_tr = (OUT / f"{pref}_train.jsonl").open("w", encoding="utf-8")
    f_dv = (OUT / f"{pref}_dev.jsonl").open("w", encoding="utf-8")
    by_cat = Counter()
    for i, k in enumerate(kept):
        q, a = k["question"], k["answer"]
        rec = {
            "id": f"{pref}{i+1:05d}", "question": q, "answer": a,
            "prompt": f"Question: {q}\nAnswer: ", "completion": a,
            "text": f"Question: {q}\nAnswer: {a}",
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "source": "datadesigner_deepseek-v4.1-flash", "page": k["page"], "seed_id": k["seed_id"],
            "passage": k["passage"], "judge_reason": k["judge_reason"],
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        f_all.write(line)
        (f_dv if i in dev_idx else f_tr).write(line)
        by_cat[k["page"] // 50 * 50] += 1
    for f in (f_all, f_tr, f_dv):
        f.close()
    with (OUT / f"{pref}_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats_d = {
        "raw_records": stats["raw"], "kept": len(kept),
        "train": len(kept) - len(dev_idx), "dev": len(dev_idx),
        "filter": dict(stats),
        "unique_answers": len({canon(k["answer"]) for k in kept}),
        "pages_covered": len({k["page"] for k in kept}),
    }
    (OUT / f"{pref}_stats.json").write_text(json.dumps(stats_d, indent=2), encoding="utf-8")
    print(json.dumps(stats_d, indent=2))
    for k in kept[:8]:
        print(f"\nQ: {k['question']}\nA: {k['answer']}   [p{k['page']}]")


if __name__ == "__main__":
    main()
