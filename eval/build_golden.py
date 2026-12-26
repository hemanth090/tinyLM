#!/usr/bin/env python3
"""Build the 100-question golden QA set for the AIA Engineering FY2024-25 annual report.

Every item is verified against the plain PyMuPDF page text (`data/processed/raw_pages_plain.json`):
  - `hint` must occur in the cited page
  - the extracted evidence quote is a verbatim window around `hint`
  - the gold answer (or an alias) must appear in that evidence quote
Distractors are sampled deterministically from other gold answers with the same unit/type.

Output: eval/golden_qa.jsonl, data/eval/golden_stats.json
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "processed" / "raw_pages_plain.json"
OUT = ROOT / "eval" / "golden_qa.jsonl"
STATS = ROOT / "data" / "eval" / "golden_stats.json"

# (category, unit, type, question, answer, aliases, page, hint)
ITEMS = [
    # ---------------- Company & corporate identity (15) ----------------
    ("company", "text", "text", "What is the Corporate Identity Number (CIN) of the listed entity?", "L29259GJ1991PLC015182", ["L29259GJ1991PLC015182"], 4, "CIN"),
    ("company", "count", "number", "What is the BSE script code of AIA Engineering Limited?", "532683", ["532683"], 4, "BSE Code"),
    ("company", "text", "text", "What is the NSE symbol of the Company?", "AIAENG", ["AIAENG"], 4, "NSE Symbol"),
    ("company", "text", "text", "On what date was the Company incorporated (BRSR disclosure)?", "11/03/1991", ["11/03/1991", "11 March 1991"], 38, "Year of incorporation"),
    ("company", "count", "number", "What is the PIN code of the Company's registered office in Ahmedabad?", "382415", ["382415", "382 415"], 38, "Registered office address"),
    ("company", "text", "text", "In which locality is the Company's corporate office located?", "Bodakdev", ["Bodakdev"], 36, "Bodakdev"),
    ("company", "amount", "number", "What was the market capitalisation as of 31 March, 2025?", "₹ 31,237.59 Crores", ["31,237.59", "₹ 31,237.59 Crores"], 4, "Market Capitalisation"),
    ("company", "text", "text", "On what date was the Annual General Meeting scheduled?", "15 September, 2025", ["15 September, 2025", "15 September 2025"], 4, "AGM Date"),
    ("company", "text", "text", "In what mode was the 2025 Annual General Meeting to be held?", "Video Conferencing (VC) and Other Audio-Visual Means (OAVM)", ["Video Conferencing (VC) and Other Audio-Visual Means (OAVM)", "Video Conferencing", "VC and OAVM"], 4, "AGM Mode"),
    ("company", "amount", "number", "What is the face value of each equity share of the Company?", "₹ 2", ["2", "₹ 2"], 103, "face \nvalue of ` 2/- each"),
    ("company", "count", "number", "How many permanent employees did the Company have, according to the Highlights of the Year?", "1,306", ["1,306", "1306"], 6, "Permanent Employees"),
    ("company", "count", "number", "What was the total number of employees (permanent + other than permanent) as at the end of FY 2024-25 (BRSR)?", "1,320", ["1,320", "1320"], 40, "Total employees (D + E)"),
    ("company", "count", "number", "What was the total number of workers (permanent + other than permanent) as at the end of FY 2024-25 (BRSR)?", "2,366", ["2,366", "2366"], 40, "Total Workers (F + G)"),
    ("company", "text", "text", "Who is the Registrar and Share Transfer Agent of the Company?", "MUFG Intime India Private Limited", ["MUFG Intime India Private Limited"], 36, "Registrar and"),
    ("company", "text", "text", "What is the Company's website?", "www.aiaengineering.com", ["www.aiaengineering.com", "aiaengineering.com"], 38, "Website"),

    # ---------------- Financial highlights & Board's Report (20) ----------------
    ("financials", "amount", "number", "According to the Highlights of the Year, what was revenue from operations for FY 2024-25?", "₹ 4,28,744 Lakhs", ["4,28,744", "₹ 4,28,744 Lakhs"], 6, "Revenue from Operations"),
    ("financials", "amount", "number", "According to the Highlights of the Year, what was EBITDA for FY 2024-25?", "₹ 1,49,260 Lakhs", ["1,49,260", "₹ 1,49,260 Lakhs"], 6, "EBITDA\n` 1,49,260"),
    ("financials", "percent", "number", "According to the Highlights of the Year, what was the EBITDA margin?", "35.31%", ["35.31%", "35.31"], 6, "EBITDA Margin"),
    ("financials", "amount", "number", "According to the Highlights of the Year, what was PAT for FY 2024-25?", "₹ 1,06,074 Lakhs", ["1,06,074", "₹ 1,06,074 Lakhs"], 6, "PAT\n` 1,06,074"),
    ("financials", "percent", "number", "According to the Highlights of the Year, what was the PAT margin?", "25.09%", ["25.09%", "25.09"], 6, "PAT Margin"),
    ("financials", "amount", "number", "In the Board's Report financial highlights table, what was standalone Revenue from Operations for FY 2024-25 (₹ in Lakhs)?", "3,42,564.41", ["3,42,564.41"], 102, "3,42,564.41"),
    ("financials", "amount", "number", "What was the standalone Profit After Tax (PAT) for FY 2024-25 (₹ in Lakhs)?", "1,02,150.88", ["1,02,150.88"], 102, "Profit Before Tax (PBT) of ` 1,32,046.32"),
    ("financials", "amount", "number", "What was the consolidated Net Profit after Non-Controlling Interest for FY 2024-25 (₹ in Lakhs)?", "1,06,073.60", ["1,06,073.60"], 102, "Net Profit after Non-Controlling"),
    ("financials", "amount", "number", "What was the standalone exports turnover for FY 2024-25 (₹ in Lakhs)?", "1,99,639.28", ["1,99,639.28"], 102, "Exports Turnover"),
    ("financials", "amount", "number", "What dividend per equity share did the Board recommend for FY 2024-25?", "₹ 16.00 per equity share", ["16.00", "₹ 16.00", "16"], 103, "Dividend of ` 16.00"),
    ("financials", "amount", "number", "What is the total amount of the recommended dividend for FY 2024-25?", "₹ 149.31 Lakhs", ["149.31", "₹ 149.31 Lakhs"], 103, "amounting to ` 149.31"),
    ("financials", "amount", "number", "At what price per equity share did the Company buy back shares in FY 2024-25?", "₹ 5,000", ["5,000", "₹ 5,000"], 103, "price of ` 5,000/-"),
    ("financials", "count", "number", "How many equity shares did the Company buy back during FY 2024-25?", "10,00,000", ["10,00,000", "1000000", "1,000,000"], 103, "buyback 10,00,000"),
    ("financials", "amount", "number", "What was the aggregate amount of the buyback?", "₹ 500 Crores", ["500 Crores", "₹ 500 Crores", "500"], 103, "aggregating to ` 500 Crores"),
    ("financials", "amount", "number", "What was the paid-up equity share capital of the Company as on 31 March, 2025?", "₹ 1,866.41 Lakhs", ["1,866.41", "₹ 1,866.41 Lakhs"], 103, "paid up Equity Share Capital"),
    ("financials", "text", "text", "What long-term credit rating did CRISIL reaffirm for the Company?", "CRISIL AA+/Positive", ["CRISIL AA+/Positive", "CRISIL AA+"], 104, "Long Term rating"),
    ("financials", "text", "text", "What Dun & Bradstreet rating was reassigned to the Company in September 2024?", "5A I", ["5A I", "5A1"], 104, "Dun Bradstreet Rating"),
    ("financials", "amount", "number", "What was the consolidated Total Income for FY 2024-25 in the Board's Report financial highlights (₹ in Lakhs)?", "4,61,907.18", ["4,61,907.18"], 102, "Total Income"),
    ("financials", "percent", "number", "What EBITDA margin range does the Managing Director's message cite for FY 2024-25?", "34-35%", ["34-35%", "34–35%", "34 to 35%"], 23, "margin in the range of 34-35%"),
    ("financials", "amount", "number", "What was the total CSR obligation for FY 2024-25?", "₹ 2,096.55 Lakhs", ["2,096.55", "₹ 2,096.55 Lakhs"], 120, "Total CSR obligation"),

    # ---------------- Board, governance & auditors (12) ----------------
    ("governance", "text", "text", "Who is the Chairman of AIA Engineering Limited?", "Mr. Rajendra S. Shah", ["Mr. Rajendra S. Shah", "Rajendra S. Shah", "Rajendra Shah"], 36, "Chairman: Non-Independent"),
    ("governance", "text", "text", "Who is the Managing Director of the Company?", "Mr. Bhadresh K. Shah", ["Mr. Bhadresh K. Shah", "Bhadresh K. Shah", "Bhadresh Shah"], 36, "Managing Director: Executive-Promoter"),
    ("governance", "text", "text", "Who is the Chief Financial Officer of the Company?", "Mr. Viren K. Thakkar", ["Mr. Viren K. Thakkar", "Viren K. Thakkar", "Viren Thakkar"], 36, "Chief Financial Officer"),
    ("governance", "text", "text", "Who is the Company Secretary of the Company?", "Mr. S. N. Jetheliya", ["Mr. S. N. Jetheliya", "S. N. Jetheliya", "S N Jetheliya"], 36, "Company Secretary"),
    ("governance", "text", "text", "Who are the Statutory Auditors of the Company?", "B S R & CO. LLP", ["B S R & CO. LLP", "BSR & Co. LLP", "B S R and Co LLP"], 36, "Statutory Auditors"),
    ("governance", "text", "text", "Who are the Cost Auditors of the Company?", "Kiran J. Mehta & Co.", ["Kiran J. Mehta & Co.", "Kiran J Mehta and Co"], 36, "Cost Auditors"),
    ("governance", "text", "text", "Who are the Secretarial Auditors of the Company?", "Tushar Vora & Associates", ["Tushar Vora & Associates", "Tushar Vora and Associates"], 36, "Secretarial Auditors"),
    ("governance", "text", "text", "What is the Firm Registration number of the Statutory Auditors?", "101248W/W-100022", ["101248W/W-100022"], 110, "Firm \nRegistration"),
    ("governance", "count", "number", "How many directors are on the Board of Directors of the Company (BRSR)?", "9", ["9", "nine"], 41, "Board of Directors"),
    ("governance", "count", "number", "How many women directors are on the Board of Directors (BRSR)?", "3", ["3", "three"], 41, "33.33%"),
    ("governance", "count", "number", "How many Key Managerial Personnel (KMP) does the Company have (BRSR)?", "4", ["4", "four"], 41, "Key Management Personnel"),
    ("governance", "text", "text", "Which firm was appointed as Internal Auditors of the Company for FY 2025-26?", "Talati & Talati LLP", ["Talati & Talati LLP", "Talati and Talati LLP"], 110, "Talati & Talati"),

    # ---------------- BRSR / ESG / people (20) ----------------
    ("brsr", "percent", "number", "What was the contribution of exports as a percentage of total turnover (BRSR)?", "58.28%", ["58.28%", "58.28"], 40, "58.28%"),
    ("brsr", "metric", "number", "What were the total Scope 1 greenhouse gas emissions in FY 2024-25 (TCO2e)?", "28,902.21", ["28,902.21"], 81, "Total Scope 1 emissions"),
    ("brsr", "metric", "number", "What were the total Scope 2 greenhouse gas emissions in FY 2024-25 (TCO2e)?", "1,47,511.55", ["1,47,511.55"], 81, "Total Scope 2 emissions"),
    ("brsr", "metric", "number", "What was the total energy consumed in FY 2024-25 (GJ)?", "15,51,013.11", ["15,51,013.11"], 79, "Total energy consumed (A+B+C+D+E+F)"),
    ("brsr", "metric", "number", "How much energy was consumed from renewable sources in FY 2024-25 (GJ)?", "3,10,004.45", ["3,10,004.45"], 79, "Total energy consumed from renewable sources"),
    ("brsr", "metric", "number", "What was the total volume of water withdrawal in FY 2024-25 (kilolitres)?", "2,49,578.00", ["2,49,578.00"], 80, "Total volume of water withdrawal"),
    ("brsr", "metric", "number", "What was the total volume of water consumption in FY 2024-25 (kilolitres)?", "2,90,947.00", ["2,90,947.00"], 80, "Total volume of water consumption"),
    ("brsr", "metric", "number", "What was the total waste generated in FY 2024-25 (metric tonnes)?", "1,34,380.48", ["1,34,380.48"], 82, "1,34,380.48"),
    ("brsr", "percent", "number", "What percentage of inputs were sourced sustainably (BRSR Principle 2)?", "47.39%", ["47.39%", "47.39"], 62, "47.39%"),
    ("brsr", "percent", "number", "Approximately what percentage of total product composition is scrap steel?", "76.45%", ["76.45%", "76.45"], 62, "76.45%"),
    ("brsr", "percent", "number", "What percentage of capital expenditure (capex) went to technologies improving environmental and social impacts in FY 2024-25?", "0.32%", ["0.32%", "0.32"], 62, "Capex"),
    ("brsr", "percent", "number", "What was the spending on employee and worker well-being measures as a percentage of total revenue in FY 2024-25?", "0.22%", ["0.22%", "0.22"], 66, "0.22%"),
    ("brsr", "percent", "number", "What were gross wages paid to females as a percentage of total wages in FY 2024-25?", "0.48%", ["0.48%", "0.48"], 76, "0.48%"),
    ("brsr", "count", "number", "How many permanent employees did the Company have at the end of FY 2024-25 (BRSR)?", "1,207", ["1,207", "1207"], 40, "Permanent (D)"),
    ("brsr", "percent", "number", "What percentage of total employees received training on human rights issues in FY 2024-25?", "7.20%", ["7.20%", "7.20"], 75, "Total employees"),
    ("brsr", "amount", "number", "What was the average net profit of the Company under Section 135(5) for CSR purposes (₹ in Lakhs)?", "₹ 1,04,827.49 Lakhs", ["1,04,827.49", "₹ 1,04,827.49 Lakhs"], 120, "Average Net Profit"),
    ("brsr", "count", "number", "How many complaints were filed by customers in FY 2024-25 (BRSR)?", "23", ["23"], 43, "Customers"),
    ("brsr", "percent", "number", "What percentage of value chain partners (by value of business) were assessed for child labour?", "62.75%", ["62.75%", "62.75"], 78, "62.75%"),
    ("brsr", "metric", "number", "What was the energy intensity in terms of physical output in FY 2024-25 (GJ/MT Production)?", "6.50", ["6.50", "6.5"], 79, "Energy intensity in terms of physical output"),
    ("brsr", "metric", "number", "What was the water intensity in terms of physical output in FY 2024-25 (KL/MT Production)?", "1.22", ["1.22"], 80, "Water intensity in terms of physical output"),

    # ---------------- Operations & products (8) ----------------
    ("operations", "text", "text", "Which three industries are served by AIA Engineering's grinding equipment products?", "cement, mining, and quarry", ["cement, mining, and quarry", "cement mining and quarry", "cement mining quarry"], 8, "cement, mining, and quarry"),
    ("operations", "text", "text", "What is the name of the Company's global marketing arm?", "Vega Industries", ["Vega Industries"], 8, "Vega Industries"),
    ("operations", "text", "text", "Which two countries did the Board shortlist for satellite manufacturing operations outside India?", "China and Ghana", ["China and Ghana", "China, Ghana"], 24, "China and Ghana"),
    ("operations", "text", "text", "A new facility was set up for which products, backed by in-house R&D?", "rubber and composite liners", ["rubber and composite liners", "rubber and composite liner"], 5, "rubber and\ncomposite liners"),
    ("operations", "text", "text", "Which subsidiary's proposed delisting did not proceed?", "Welcast Limited", ["Welcast Limited", "Welcast Ltd", "Welcast Steels Ltd"], 24, "Welcast Limited"),
    ("operations", "text", "text", "Which three ores are the focus of the Company's mining market?", "copper, gold, and iron ore", ["copper, gold, and iron ore", "copper gold and iron ore", "copper, gold, iron ore"], 23, "copper, gold, and iron ore"),
    ("operations", "percent", "number", "What is the level of penetration of High Chrome Grinding Media in the mining industry?", "less than 25%", ["less than 25%", "25%", "<25%"], 105, "less than 25%"),
    ("operations", "metric", "number", "What is the addressable market opportunity (annual consumption) for the three ores the Company focuses on?", "around 2 million tonnes", ["2 million tonnes", "2 million", "around 2 million tonnes"], 105, "around 2 million tonnes"),

    # ---------------- Standalone financial statement notes (25) ----------------
    ("notes", "amount", "number", "What was the total value of inventories as at 31 March, 2025 (₹ in Lakhs)?", "61,561.48", ["61,561.48"], 186, "61,561.48"),
    ("notes", "amount", "number", "What was the value of raw materials in inventories as at 31 March, 2025 (₹ in Lakhs)?", "11,777.03", ["11,777.03"], 186, "Raw materials"),
    ("notes", "amount", "number", "What was the value of work-in-progress in inventories as at 31 March, 2025 (₹ in Lakhs)?", "23,065.85", ["23,065.85"], 186, "Work-in-progress"),
    ("notes", "amount", "number", "What was the value of finished goods in inventories as at 31 March, 2025 (₹ in Lakhs)?", "14,226.12", ["14,226.12"], 186, "Finished goods"),
    ("notes", "count", "number", "How many equity shares were issued, subscribed and fully paid up as at 31 March, 2025?", "93,320,370", ["93,320,370", "93320370"], 189, "93,320,370 equity shares"),
    ("notes", "count", "number", "How many equity shares were in the authorised share capital as at 31 March, 2025?", "230,000,000", ["230,000,000", "230000000", "23,00,00,000"], 189, "230,000,000"),
    ("notes", "amount", "number", "What were the non-current lease liabilities as at 31 March, 2025 (₹ in Lakhs)?", "200.38", ["200.38"], 192, "Non current lease liabilities"),
    ("notes", "amount", "number", "What was the non-current provision for warranties as at 31 March, 2025 (₹ in Lakhs)?", "573.20", ["573.20"], 192, "Provision for warranties"),
    ("notes", "amount", "number", "What were the total current borrowings as at 31 March, 2025 (₹ in Lakhs)?", "48,500.00", ["48,500.00", "48,500"], 193, "48,500.00"),
    ("notes", "amount", "number", "What were the total current provisions as at 31 March, 2025 (₹ in Lakhs)?", "548.22", ["548.22"], 195, "548.22"),
    ("notes", "amount", "number", "What was total revenue from operations (standalone, Note 32) for FY 2024-25 (₹ in Lakhs)?", "3,48,644.76", ["3,48,644.76"], 195, "3,48,644.76"),
    ("notes", "amount", "number", "What was the employee benefits expense for FY 2024-25 (standalone, ₹ in Lakhs)?", "12,999.49", ["12,999.49"], 197, "12,999.49"),
    ("notes", "amount", "number", "What were salaries, wages and bonus for FY 2024-25 (standalone, ₹ in Lakhs)?", "11,586.80", ["11,586.80"], 197, "Salaries, wages and bonus"),
    ("notes", "amount", "number", "What were the total finance costs for FY 2024-25 (standalone, ₹ in Lakhs)?", "2,101.66", ["2,101.66"], 197, "2,101.66"),
    ("notes", "amount", "number", "What was the depreciation and amortisation expense for FY 2024-25 (standalone, ₹ in Lakhs)?", "10,068.21", ["10,068.21"], 197, "10,068.21"),
    ("notes", "amount", "number", "What was the total tax expense for FY 2024-25 (standalone, ₹ in Lakhs)?", "29,895.44", ["29,895.44"], 199, "Tax expense for the year"),
    ("notes", "amount", "number", "What was the provision for current tax for FY 2024-25 (standalone, ₹ in Lakhs)?", "25,462.35", ["25,462.35"], 199, "Provision for current tax"),
    ("notes", "percent", "number", "What statutory income tax rate in India was used in the effective tax reconciliation?", "25.168%", ["25.168%", "25.168"], 200, "25.168%"),
    ("notes", "amount", "number", "What was the contingent liability for Central Excise, Service tax and GST as at 31 March, 2025 (₹ in Lakhs)?", "228.62", ["228.62"], 204, "Central Excise, Service tax and Goods and Services tax"),
    ("notes", "amount", "number", "What was the CSR expenditure on promoting education in FY 2024-25 (₹ in Lakhs)?", "1,211.00", ["1,211.00", "1,211"], 224, "Promoting education"),
    ("notes", "percent", "number", "What was the Net Profit Ratio for FY 2024-25 (standalone, %)?", "29.82%", ["29.82", "29.82%"], 225, "Net Profit Ratio"),
    ("notes", "percent", "number", "What was the Return on Equity Ratio for FY 2024-25 (standalone, %)?", "15.52%", ["15.52", "15.52%"], 225, "Return on Equity Ratio"),
    ("notes", "metric", "number", "What was the inventory turnover ratio (times) for FY 2024-25?", "5.23", ["5.23"], 225, "Inventory turnover ratio"),
    ("notes", "metric", "number", "What was the trade payables turnover ratio (times) for FY 2024-25?", "15.98", ["15.98"], 225, "Trade payables turnover ratio"),
    ("notes", "text", "text", "In which business does the Company mainly operate, according to Note 46 on operating segments?", "High Chrome Mill Internals (Castings)", ["High Chrome Mill Internals (Castings)", "High Chrome Mill Internals", "manufacturing of High Chrome Mill Internals"], 211, "High Chrome Mill Internals"),
]


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def norm_ans(s: str) -> str:
    return re.sub(r"\s+", "", s.lower()).replace(",", "")


def main() -> None:
    pages = json.loads(PAGES.read_text(encoding="utf-8"))
    assert len(ITEMS) == 100, f"expected 100 items, got {len(ITEMS)}"
    by_page = {p["page"]: norm_ws(p["text"]) for p in pages}

    items = []
    for idx, (cat, unit, typ, question, answer, aliases, page, hint) in enumerate(ITEMS, start=1):
        text = by_page[page]
        nhint = norm_ws(hint)
        pos = text.find(nhint)
        if pos < 0:
            # case-insensitive fallback
            low = text.lower()
            pos = low.find(nhint.lower())
            if pos < 0:
                raise SystemExit(f"q{idx:03d}: hint not found on page {page}: {hint!r}")
        start = max(0, pos - 170)
        end = min(len(text), pos + len(nhint) + 170)
        quote = text[start:end].strip()
        if not any(norm_ans(a) in norm_ans(quote) for a in [answer] + aliases):
            raise SystemExit(f"q{idx:03d}: answer {answer!r} not in evidence quote for page {page}: {quote[:220]!r}")
        items.append({
            "id": f"q{idx:03d}", "category": cat, "unit": unit, "type": typ,
            "question": question, "answer": answer, "aliases": aliases,
            "evidence": {"page": page, "quote": quote},
        })

    # deterministic, same-unit distractor sampling
    rng = random.Random(1337)
    for idx, it in enumerate(items):
        gold_forms = {norm_ans(a) for a in [it["answer"]] + it["aliases"]}
        pool = [o for j, o in enumerate(items)
                if j != idx and o["unit"] == it["unit"]
                and not ({norm_ans(x) for x in [o["answer"]] + o["aliases"]} & gold_forms)]
        # dedupe pool by normalized answer
        seen = set()
        dedup = []
        rng.shuffle(pool)
        for o in pool:
            k = norm_ans(o["answer"])
            if k not in seen:
                seen.add(k)
                dedup.append(o["answer"])
        if len(dedup) < 3:
            # fallback: same answer type from anywhere
            fb = [o["answer"] for j, o in enumerate(items)
                  if j != idx and o["type"] == it["type"] and norm_ans(o["answer"]) not in gold_forms]
            for x in fb:
                if norm_ans(x) not in seen:
                    seen.add(norm_ans(x)); dedup.append(x)
        it["distractors"] = dedup[:3]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    STATS.parent.mkdir(parents=True, exist_ok=True)
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    STATS.write_text(json.dumps({"total": len(items), "by_category": cats}, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({len(items)} items) categories={cats}")


if __name__ == "__main__":
    main()
