# SFT dataset — closed-book numeric QA from the AIA Engineering annual report

Built by `build_sft.py`, audited by `verify_sft.py`.

## Files
- `sft_all.jsonl` — **820** quality closed-book SFT pairs
- `sft_train.jsonl` — **738** pairs (90%, deterministic shuffle seed 42)
- `sft_dev.jsonl` — **82** pairs (10%, for early stopping — not the test set)
- `stats.json` — counts

## Where the pairs come from
| Source | Facts (unique) | Pairs |
|---|---|---|
| Notes to standalone & consolidated financial statements (pages 180–303) | 353 unambiguous label/value facts | 648 |
| Standalone & consolidated Balance Sheet + Statement of Profit & Loss (p164, 165, 236, 237) | 102 line items | 172 |
| **Total** | **455** | **820** |

Each fact yields up to two pairs: current year (FY 2024-25 / as at 31 March 2025) and previous year
(FY 2023-24 / as at 31 March 2024).

## Quality rules (enforced in code)
1. **Verbatim answers**: every answer string must literally appear on the cited PDF page (`verify_sft.py`).
2. **Unambiguous**: a `(statement, note, label)` is kept only if all its occurrences agree on exactly
   one current-year value; prior-year variant is dropped if prior values disagree.
3. **Label hygiene**: drop generic/header labels (`Total`, `Particulars`, `As at`, …), labels that start
   lowercase / end with stopwords, range labels (`3 - 6 months`), and complex table notes
   (investments, share capital, ratios, EPS, financial risk management, fair value, ageing).
4. **No test leakage**: any pair whose answer matches any golden-100 answer/alias (162 canonical forms)
   is removed. Golden 100 stays an untouched test set.
5. **Disambiguating context in every question**: statement (standalone/consolidated) + Note number + note
   title (or statement name), plus the period.

## Record format
```json
{"id": "sft00001",
 "question": "In the standalone financial statements, Note 14 — INVENTORIES, what was 'Raw materials' as at 31 March, 2025 (₹ in Lakhs)?",
 "answer": "11,777.03",
 "prompt": "Question: In the standalone financial statements, Note 14 — INVENTORIES, what was 'Raw materials' as at 31 March, 2025 (₹ in Lakhs)?\nAnswer: ",
 "completion": "11,777.03",
 "text": "Question: ...\nAnswer: 11,777.03",
 "source": "notes", "statement": "standalone", "page": 186, "unit": "₹ in Lakhs"}
```
Use **loss on completion tokens only**; prompt format matches `eval/run_eval.py` exactly.


## NeMo Data Designer generated set (DeepSeek V4.1 Flash 1214 via OpenCode Go)

Generated with NVIDIA's `NVIDIA-NeMo/DataDesigner` (installed in `.tools/dd-venv`) using a custom
OpenAI-compatible provider pointed at `https://opencode.ai/inference/go/openai/v1`, model
`deepseek-v4.1-flash`:

- Seed: `sft/dd_seeds.parquet` — 492 cleaned passages (250–2,600 chars) from 314 pages of the report
- Columns: structured `question_answer` generation + strict `qa_check` judge (grounded / self-contained / concise)
- Raw run: `sft/dd_artifacts/aia_qa_dd/parquet-files/batch_00000.parquet` → `sft/dd_raw.jsonl` (491 records)
- Post-filter (`sft/process_dd_output.py`): kept **391** pairs (352 train / 39 dev after deterministic 90/10 split)
  - rejected: 20 judge fail, 31 answer not literally in passage, **49 golden-answer overlap (no leakage)**
  - 353 unique answers, 261 pages covered
- Files: `sft/dd_sft_all.jsonl`, `sft/dd_sft_train.jsonl`, `sft/dd_sft_dev.jsonl`
- Record fields: `question`, `answer`, `prompt` (`Question: …\nAnswer: `), `completion`, `text`,
  `messages` (OpenAI chat format `[{"role":"user","content":question},{"role":"assistant","content":answer}]`),
  `page`, `seed_id`, `passage` evidence, `judge_reason`.

Scripts: `sft/build_dd_seeds.py`, `sft/datadesigner_generate.py`, `sft/process_dd_output.py`.
