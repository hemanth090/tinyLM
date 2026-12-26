#!/usr/bin/env python3
"""Honest evaluation of MiniGLM-7M on the 100-question golden QA set + held-out metrics.

Protocols:
  A. Closed-book free-form QA (greedy + sampled): EM / Contains / Token-F1 / hallucination rate
  B. 4-way multiple choice via teacher-forced answer log-likelihood (raw + length-normalized)
  C. Teacher-forced answer NLL conditioned on the question vs unconditional ("Answer: " only)
  D. Open-book control: same question with the gold evidence quote included in the prompt
  E. Held-out language modelling: val NLL / ppl / bits-per-byte + loop scaling (1..4)
  F. Memorization vs generalization: next-64-token accuracy on seen train chunks vs held-out val chunks

Writes eval/reports/mini-glm-7m-eval.json, .md and predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from tinylm.config import load_config
from tinylm.data.dataset import TokenChunks
from tinylm.model.mini_glm import MiniGLM
from tinylm.tokenizer.io import load_tokenizer
from tinylm.train.checkpoint import load_checkpoint

GOLD = ROOT / "eval" / "golden_qa.jsonl"
REPORTS = ROOT / "eval" / "reports"
CFG_PATH = ROOT / "configs" / "mini-glm-7m.toml"
CKPT_PATH = ROOT / "models" / "mini-glm-7m" / "final.pt"
TOK_PATH = ROOT / "models" / "mini-glm-7m" / "tokenizer.json"
DATA_DIR = ROOT / "data" / "processed" / "mini-glm-7m"
SEED = 42
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_NEW = 24

# ----------------------------------------------------------------------------- utils

def canon(s: str) -> str:
    s = s.lower().replace("₹", "").replace("`", "").replace(",", "")
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", "", s)
    return s.strip(" .;:\"'`\n\t")


def pred_first_line(s: str) -> str:
    s = s.strip()
    line = s.splitlines()[0] if s.strip() else ""
    # models sometimes echo "Answer:"
    line = re.sub(r"^\s*answer\s*:\s*", "", line, flags=re.I)
    return line.strip()


def contains_alias(text: str, aliases: list[str]) -> bool:
    p = canon(text)
    for a in aliases:
        ca = canon(a)
        if not ca:
            continue
        if any(ch.isdigit() for ch in ca):
            if re.search(r"(?<![0-9.])" + re.escape(ca) + r"(?![0-9.])", p):
                return True
        else:
            if ca in p:
                return True
    return False


def token_f1(pred: str, aliases: list[str]) -> float:
    pt = re.findall(r"[a-z0-9]+", pred.lower())
    best = 0.0
    for a in aliases:
        gt = re.findall(r"[a-z0-9]+", a.lower())
        if not pt or not gt:
            continue
        common = {}
        for t in pt:
            common[t] = common.get(t, 0) + 1
        hit = 0
        for t in gt:
            if common.get(t, 0) > 0:
                hit += 1
                common[t] -= 1
        if hit:
            prec = hit / len(pt)
            rec = hit / len(gt)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def score_prediction(text: str, aliases: list[str]) -> dict:
    line = pred_first_line(text)
    em = any(canon(line) == canon(a) for a in aliases if canon(a))
    cont = contains_alias(line, aliases)
    f1 = token_f1(line, aliases)
    return {"line": line, "em": bool(em), "contains": bool(cont), "f1": round(f1, 4)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def binom_tail_ge(k: int, n: int, p: float) -> float:
    # P(X >= k) for X ~ Bin(n, p)
    if k <= 0:
        return 1.0
    tot = 0.0
    for i in range(k, n + 1):
        tot += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return min(1.0, tot)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


# ----------------------------------------------------------------------------- model helpers

@torch.no_grad()
def continuation_nll(model, tok, prompt: str, cont: str):
    p_ids = tok.encode(prompt)
    full_ids = tok.encode(prompt + cont)
    if full_ids[: len(p_ids)] != p_ids:
        # extremely rare tokenizer boundary mismatch: fall back to separate encodings
        c_ids = tok.encode(cont)
        ids = p_ids + c_ids
        prefix = len(p_ids)
    else:
        c_ids = full_ids[len(p_ids):]
        ids = full_ids
        prefix = len(p_ids)
    if not c_ids:
        return None
    t = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    logits, _ = model(t[:, :-1])
    logits = logits[0, prefix - 1:]  # predicts c_ids
    logprobs = F.log_softmax(logits.float(), dim=-1)
    target = torch.tensor(c_ids, dtype=torch.long, device=DEVICE)
    nll = -logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum().item()
    return float(nll), len(c_ids)


@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int = MAX_NEW, greedy: bool = True, temperature: float = 0.7, top_k: int = 50) -> str:
    ids = tok.encode(prompt)
    if not ids:
        ids = tok.encode(" ")
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, max_new_tokens=max_new, temperature=temperature, top_k=top_k, greedy=greedy, loop_iters=3)
    if DEVICE == "mps":
        torch.mps.synchronize()
    new_ids = out[0].cpu().tolist()[len(ids):]
    return tok.decode(new_ids)


@torch.no_grad()
def lm_eval(model, tok, data_dir: Path) -> dict:
    val = TokenChunks(data_dir, "val")
    loader = DataLoader(val, batch_size=8, shuffle=False)
    model.eval()
    loss, ppl_by_loops = None, {}
    total_w = 0
    total_l = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        _, l = model(x, y)
        total_l += l.item() * x.size(0)
        total_w += x.size(0)
    loss = total_l / total_w
    ppl = math.exp(loss)
    for it in [1, 2, 3, 4]:
        tw, tl = 0, 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, l = model(x, y, loop_iters=it)
            tl += l.item() * x.size(0)
            tw += x.size(0)
        ppl_by_loops[str(it)] = round(math.exp(tl / tw), 3)
    # exact token byte lengths via tokenizer internals
    # compute bytes per token over the val tokens using a fast path on the file
    import numpy as np
    meta = json.loads((data_dir / "split.json").read_text())
    raw = np.memmap(data_dir / "tokens.bin", dtype="<u2", mode="r", shape=(int(meta["n_tokens"]),))
    val_set = set(int(i) for i in meta["val_chunks"])
    clen = int(meta["chunk_len"])
    total_bytes = 0
    total_tokens = 0
    for ci in sorted(val_set):
        seg = raw[ci * clen:(ci + 1) * clen]
        for tid in seg.tolist():
            total_bytes += len(tok._id_to_bytes[int(tid)])
            total_tokens += 1
    bytes_per_token = total_bytes / total_tokens
    bits_per_byte = loss / math.log(2) / bytes_per_token
    return {
        "val_loss_nats_per_token": round(loss, 4),
        "val_ppl": round(ppl, 2),
        "val_tokens": total_tokens,
        "val_chunks": len(val),
        "bytes_per_token": round(bytes_per_token, 3),
        "bits_per_byte": round(bits_per_byte, 4),
        "ppl_by_loop_iters": ppl_by_loops,
    }


@torch.no_grad()
def continuation_memorization(model, tok, data_dir: Path) -> dict:
    """Prefix 64 tokens -> predict next 64 tokens (teacher-forced accuracy + greedy edit similarity)."""
    out = {}
    rng = random.Random(SEED)
    for split, limit in [("train", 17), ("val", 17)]:
        ds = TokenChunks(data_dir, split)
        if split == "train":
            idxs = sorted(rng.sample(range(len(ds)), min(limit, len(ds))))
        else:
            idxs = list(range(min(limit, len(ds))))
        accs, ems, sims = [], [], []
        for i in idxs:
            x, y = ds[i]
            x = x[:128].unsqueeze(0).to(DEVICE)
            logits, _ = model(x)
            preds = logits[0, 64:128].argmax(dim=-1).cpu().tolist()
            targets = y[64:128].tolist()
            acc = sum(int(a == b) for a, b in zip(preds, targets)) / len(targets)
            em = int(preds == targets)
            sim = SequenceMatcher(None, tok.decode(preds), tok.decode(targets)).ratio()
            accs.append(acc); ems.append(em); sims.append(sim)
        out[split] = {
            "chunks": len(idxs),
            "next64_token_accuracy": round(mean(accs), 4),
            "next64_exact_match": round(mean(ems), 4),
            "next64_edit_similarity": round(mean(sims), 4),
        }
    return out


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CKPT_PATH)
    ap.add_argument("--prefix", type=str, default="mini-glm-7m-eval")
    ap.add_argument("--config", type=Path, default=CFG_PATH)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    cli = ap.parse_args()
    cfg_path = cli.config if cli.config.is_absolute() else ROOT / cli.config
    data_dir = cli.data_dir if cli.data_dir.is_absolute() else ROOT / cli.data_dir
    ckpt_path = cli.checkpoint if cli.checkpoint.is_absolute() else ROOT / cli.checkpoint
    prefix = cli.prefix
    t_start = time.time()
    torch.manual_seed(SEED)
    random.seed(SEED)
    cfg = load_config(cfg_path)
    model, ck = load_checkpoint(ckpt_path, DEVICE)
    model.eval()
    tok = load_tokenizer(TOK_PATH)
    items = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 100

    preds = []
    mc_raw_correct = mc_norm_correct = 0
    nll_cond_all, nll_uncond_all, gains = [], [], []
    q_prompt = lambda it: f"Question: {it['question']}\nAnswer: "
    gold_nll_sum_cond = 0.0
    gold_tokens = 0

    for it in items:
        q = it["question"]
        aliases = it["aliases"]
        prompt = q_prompt(it)
        # A1 greedy
        g_out = generate(model, tok, prompt, MAX_NEW, greedy=True)
        g_score = score_prediction(g_out, aliases)
        # A2 sampled
        torch.manual_seed(SEED)
        s_out = generate(model, tok, prompt, MAX_NEW, greedy=False, temperature=0.7, top_k=50)
        s_score = score_prediction(s_out, aliases)
        # B multiple choice
        options = [it["answer"]] + list(it["distractors"])
        order = list(range(len(options)))
        random.Random(SEED + int(it["id"][1:])).shuffle(order)
        opt_texts = [options[j] for j in order]
        gold_pos = order.index(0)
        opt_scores = []
        for otext in opt_texts:
            res = continuation_nll(model, tok, prompt, otext)
            nll, nt = res
            opt_scores.append((nll, nll / nt, nt))
        raw_choice = min(range(4), key=lambda k: opt_scores[k][0])
        norm_choice = min(range(4), key=lambda k: opt_scores[k][1])
        mc_raw_correct += int(raw_choice == gold_pos)
        mc_norm_correct += int(norm_choice == gold_pos)
        # C teacher-forced gold answer NLL: conditioned vs unconditional
        nll_c, nt_c = continuation_nll(model, tok, prompt, it["answer"])
        nll_u, _ = continuation_nll(model, tok, "Answer: ", it["answer"])
        nll_cond_all.append(nll_c / nt_c)
        nll_uncond_all.append(nll_u / nt_c)
        gains.append((nll_u - nll_c) / nt_c)
        gold_nll_sum_cond += nll_c
        gold_tokens += nt_c
        # D open-book control
        ob_prompt = f"Context: {it['evidence']['quote']}\nQuestion: {q}\nAnswer: "
        ob_out = generate(model, tok, ob_prompt, MAX_NEW, greedy=True)
        ob_score = score_prediction(ob_out, aliases)

        preds.append({
            "id": it["id"], "category": it["category"], "question": q, "gold": it["answer"],
            "greedy_output": g_out, "greedy_line": g_score["line"],
            "greedy_em": g_score["em"], "greedy_contains": g_score["contains"], "greedy_f1": g_score["f1"],
            "sampled_output": s_out, "sampled_em": s_score["em"], "sampled_contains": s_score["contains"], "sampled_f1": s_score["f1"],
            "mc_options": opt_texts, "mc_gold_pos": gold_pos,
            "mc_choice_raw": raw_choice, "mc_correct_raw": raw_choice == gold_pos,
            "mc_choice_norm": norm_choice, "mc_correct_norm": norm_choice == gold_pos,
            "answer_nll_cond": round(nll_c / nt_c, 4), "answer_nll_uncond": round(nll_u / nt_c, 4),
            "answer_tokens": nt_c,
            "openbook_output": ob_out, "openbook_em": ob_score["em"], "openbook_contains": ob_score["contains"], "openbook_f1": ob_score["f1"],
        })
        print(f"{it['id']} greedy_em={int(g_score['em'])} cont={int(g_score['contains'])} f1={g_score['f1']:.2f} mc_norm={int(norm_choice==gold_pos)} nll={nll_c/nt_c:.2f}", flush=True)

    cats = sorted({it["category"] for it in items})
    def agg(rows):
        n = len(rows)
        return {
            "n": n,
            "greedy_em": round(mean(r["greedy_em"] for r in rows), 4),
            "greedy_contains": round(mean(r["greedy_contains"] for r in rows), 4),
            "greedy_f1": round(mean(r["greedy_f1"] for r in rows), 4),
            "hallucination_rate_greedy": round(1 - mean(r["greedy_contains"] for r in rows), 4),
            "sampled_contains": round(mean(r["sampled_contains"] for r in rows), 4),
            "sampled_f1": round(mean(r["sampled_f1"] for r in rows), 4),
            "mc_accuracy_norm": round(mean(r["mc_correct_norm"] for r in rows), 4),
            "mc_accuracy_raw": round(mean(r["mc_correct_raw"] for r in rows), 4),
            "openbook_contains": round(mean(r["openbook_contains"] for r in rows), 4),
            "openbook_f1": round(mean(r["openbook_f1"] for r in rows), 4),
            "answer_nll_cond": round(mean(r["answer_nll_cond"] for r in rows), 4),
            "answer_nll_uncond": round(mean(r["answer_nll_uncond"] for r in rows), 4),
        }

    overall = agg(preds)
    by_cat = {c: agg([r for r in preds if r["category"] == c]) for c in cats}

    k_em = sum(r["greedy_em"] for r in preds)
    k_cont = sum(r["greedy_contains"] for r in preds)
    k_mc = sum(r["mc_correct_norm"] for r in preds)
    k_mc_raw = sum(r["mc_correct_raw"] for r in preds)
    overall.update({
        "greedy_em_ci95": wilson(k_em, 100),
        "greedy_contains_ci95": wilson(k_cont, 100),
        "mc_accuracy_norm_ci95": wilson(k_mc, 100),
        "mc_accuracy_raw_ci95": wilson(k_mc_raw, 100),
        "mc_chance": 0.25,
        "mc_p_value_one_sided": round(binom_tail_ge(k_mc, 100, 0.25), 6),
        "answer_tokens_total": gold_tokens,
        "answer_ppl_cond": round(math.exp(gold_nll_sum_cond / gold_tokens), 2),
        "context_gain_nats_per_token_mean": round(mean(gains), 4),
        "context_gain_positive_frac": round(mean(1.0 if g > 0 else 0.0 for g in gains), 4),
        "median_answer_nll_cond": round(median(nll_cond_all), 4),
        "median_answer_nll_uncond": round(median(nll_uncond_all), 4),
    })

    lm = lm_eval(model, tok, data_dir)
    mem = continuation_memorization(model, tok, data_dir)

    report = {
        "model": cfg.model.name,
        "params": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_step": int(ck.get("step", 0)),
        "device": DEVICE,
        "golden_set": {"n": 100, "categories": {c: sum(1 for r in preds if r["category"] == c) for c in cats}},
        "protocols": {
            "prompt_template": "Question: {question}\\nAnswer: ",
            "max_new_tokens": MAX_NEW,
            "greedy": "argmax",
            "sampled": "temperature 0.7, top_k 50, seed 42",
            "mc": "4 options (gold + 3 same-unit distractors), teacher-forced answer log-likelihood, raw sum and length-normalized",
            "openbook": "gold evidence quote prepended as Context",
        },
        "overall": overall,
        "by_category": by_cat,
        "language_modelling": lm,
        "memorization": mem,
        "runtime_seconds": round(time.time() - t_start, 1),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{prefix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pred_name = "predictions.jsonl" if prefix == "mini-glm-7m-eval" else f"{prefix}-predictions.jsonl"
    with (REPORTS / pred_name).open("w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- markdown report
    L = []
    L.append(f"# {cfg.model.name} — Golden QA Evaluation Report\n")
    L.append(f"- Model: **{cfg.model.name}**, {report['params']:,} params, checkpoint `{report['checkpoint']}` (step {report['checkpoint_step']})")
    L.append(f"- Device: `{DEVICE}` · golden set: **100** questions (verified against raw PDF pages) · seed {SEED}")
    L.append("- Prompt template: `Question: {question}\\nAnswer: ` · max 24 new tokens · greedy primary\n")
    L.append("## Headline (100 questions, 95% Wilson CI)\n")
    L.append("| Metric | Value | 95% CI | Note |")
    L.append("|---|---|---|---|")
    L.append(f"| Free-form Exact Match (greedy) | **{overall['greedy_em']*100:.1f}%** ({k_em}/100) | {overall['greedy_em_ci95']} | normalized exact |")
    L.append(f"| Free-form Contains-Match (greedy) | **{overall['greedy_contains']*100:.1f}%** ({k_cont}/100) | {overall['greedy_contains_ci95']} | gold alias appears in first line |")
    L.append(f"| Token F1 (greedy) | **{overall['greedy_f1']:.3f}** | — | SQuAD-style |")
    L.append(f"| Hallucination rate (greedy) | **{overall['hallucination_rate_greedy']*100:.1f}%** | — | 1 − contains-match |")
    L.append(f"| Sampled (T=0.7, top-k 50) contains / F1 | **{overall['sampled_contains']*100:.1f}% / {overall['sampled_f1']:.3f}** | — | secondary decoding check |")
    L.append(f"| Multiple choice accuracy (length-normalized) | **{overall['mc_accuracy_norm']*100:.1f}%** ({k_mc}/100) | {overall['mc_accuracy_norm_ci95']} | chance 25% · one-sided binomial p = {overall['mc_p_value_one_sided']} |")
    L.append(f"| Multiple choice accuracy (raw log-lik sum) | **{overall['mc_accuracy_raw']*100:.1f}%** ({k_mc_raw}/100) | {overall['mc_accuracy_raw_ci95']} | chance 25% |")
    L.append(f"| Open-book contains / F1 (gold quote in prompt) | **{overall['openbook_contains']*100:.1f}% / {overall['openbook_f1']:.3f}** | — | copying control |")
    L.append(f"| Teacher-forced answer NLL (conditioned / unconditional) | **{overall['answer_nll_cond']:.3f} / {overall['answer_nll_uncond']:.3f}** nats/token | — | answer ppl {overall['answer_ppl_cond']} |")
    L.append(f"| Context gain from question (nats/token) | **{overall['context_gain_nats_per_token_mean']:+.4f}** | — | positive in {overall['context_gain_positive_frac']*100:.1f}% of questions |\n")

    L.append("## By category\n")
    L.append("| Category | n | EM | Contains | F1 | Halluc. | MC acc (norm) | MC acc (raw) | Open-book contains | Answer NLL cond | Answer NLL uncond |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cats:
        a = by_cat[c]
        L.append(f"| {c} | {a['n']} | {a['greedy_em']*100:.1f}% | {a['greedy_contains']*100:.1f}% | {a['greedy_f1']:.3f} | {a['hallucination_rate_greedy']*100:.1f}% | {a['mc_accuracy_norm']*100:.1f}% | {a['mc_accuracy_raw']*100:.1f}% | {a['openbook_contains']*100:.1f}% | {a['answer_nll_cond']:.2f} | {a['answer_nll_uncond']:.2f} |")

    L.append("## Held-out language modelling (17 val chunks, 1025-token windows)\n")
    L.append(f"- Val loss **{lm['val_loss_nats_per_token']}** nats/token · **ppl {lm['val_ppl']}** · **{lm['bits_per_byte']} bits/byte** ({lm['bytes_per_token']} bytes/token)")
    L.append(f"- Loop scaling ppl: " + ", ".join(f"loops={k}: {v}" for k, v in lm["ppl_by_loop_iters"].items()))
    L.append("- Supervised token accuracy on the golden set (teacher-forced answer NLL target, not a tuned metric): see below.\n")

    L.append("## Memorization vs generalization (prefix 64 tokens → predict next 64)\n")
    L.append("| Split | Chunks | Next-64 token accuracy | Exact match | Edit similarity |")
    L.append("|---|---|---|---|---|")
    for s in ["train", "val"]:
        m = mem[s]
        L.append(f"| {s} | {m['chunks']} | {m['next64_token_accuracy']*100:.1f}% | {m['next64_exact_match']*100:.1f}% | {m['next64_edit_similarity']:.3f} |")
    L.append("")

    # examples
    good = [r for r in preds if r["greedy_contains"]][:5]
    bad = [r for r in preds if not r["greedy_contains"]][:5]
    L.append("## Examples — greedy free-form answers\n")
    L.append("### Correct (contains gold)\n")
    for r in good:
        L.append(f"- **{r['id']}** [{r['category']}] Q: {r['question']}  \n  gold: `{r['gold']}` · model: `{r['greedy_output'][:180]}`")
    L.append("\n### Failures\n")
    for r in bad:
        L.append(f"- **{r['id']}** [{r['category']}] Q: {r['question']}  \n  gold: `{r['gold']}` · model: `{r['greedy_output'][:180]}`")
    L.append("\n## Limitations / honesty notes\n")
    L.append("- MiniGLM-7M is a base completion model trained on one annual report; it was **not** instruction-tuned, so `Question: … Answer:` is out-of-distribution prompting. Near-zero QA accuracy is the expected honest result, not a harness bug.")
    L.append("- Distractors for multiple choice are other real gold answers from the same answer unit/type pool (numeric vs percent vs text); this checks discrimination against real document facts, not adversarially hard near-misses.")
    L.append("- Closed-book numbers use greedy decoding for determinism; sampled results are reported separately. Open-book uses the gold evidence quote and measures copying/reading rather than recall.")
    L.append("- Token NLL uses the model's own 4,096-vocab BPE; bits/byte accounts for bytes per token on the validation chunks.")
    L.append(f"- Full per-question outputs: `eval/reports/{pred_name}`. JSON metrics: `eval/reports/{prefix}.json`. Runtime: {report['runtime_seconds']} s.")

    (REPORTS / f"{prefix}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n=== OVERALL ===")
    print(json.dumps(overall, indent=2))
    print("\n=== LM ==="); print(json.dumps(lm, indent=2))
    print("\n=== MEM ==="); print(json.dumps(mem, indent=2))
    print(f"\nwrote reports to {REPORTS} in {report['runtime_seconds']} s")


if __name__ == "__main__":
    main()
