#!/usr/bin/env python3
"""Render a self-contained glitchy CRT progress dashboard to docs/progress.html.

Reads the live training log + samples and embeds them into an animated page.
Usage: python scripts/glitch_progress.py [--total-steps 550]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "tinylm-30m"

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="20">
<title>TINYLM // PROGRESS SIGNAL</title>
<style>
  :root {
    --bg: #04060a;
    --cyan: #00fff9;
    --magenta: #ff2bd6;
    --green: #7dff6a;
    --amber: #ffd166;
    --dim: #123238;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0; background: var(--bg); color: var(--cyan);
    font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, "Courier New", monospace;
    overflow-x: hidden; min-height: 100vh;
    text-shadow: 0 0 6px rgba(0,255,249,.55);
  }
  /* CRT scanlines + vignette + flicker */
  body::before {
    content: ""; position: fixed; inset: 0; z-index: 9; pointer-events: none;
    background: repeating-linear-gradient(to bottom, rgba(255,255,255,.045) 0 1px, transparent 1px 3px);
    mix-blend-mode: overlay;
  }
  body::after {
    content: ""; position: fixed; inset: 0; z-index: 10; pointer-events: none;
    background: radial-gradient(ellipse at center, transparent 55%, rgba(0,0,0,.72) 100%);
    animation: flicker 4.2s infinite steps(1);
  }
  @keyframes flicker {
    0%, 100% { opacity: 1; }
    8% { opacity: .82; } 9% { opacity: 1; }
    37% { opacity: .93; } 38% { opacity: 1; }
    71% { opacity: .78; } 72% { opacity: 1; }
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 22px 70px; position: relative; z-index: 2; }
  header { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; flex-wrap: wrap; border-bottom: 1px dashed var(--dim); padding-bottom: 12px; }
  .tag { color: var(--magenta); font-size: 12px; letter-spacing: .22em; text-shadow: 0 0 8px rgba(255,43,214,.7); }
  .live { font-size: 12px; letter-spacing: .14em; color: var(--green); animation: blink 1.1s infinite steps(1); }
  @keyframes blink { 50% { opacity: .25; } }

  /* RGB-split glitch title */
  .glitch {
    position: relative; display: inline-block; font-size: clamp(34px, 7vw, 84px);
    font-weight: 900; letter-spacing: .06em; line-height: 1; color: #fff; margin: 18px 0 6px;
    text-shadow: 0 0 18px rgba(0,255,249,.5);
  }
  .glitch::before, .glitch::after {
    content: attr(data-text); position: absolute; inset: 0; overflow: hidden;
  }
  .glitch::before {
    color: var(--magenta); z-index: -1; text-shadow: -2px 0 var(--magenta);
    animation: glitchA 2.4s infinite linear alternate-reverse;
  }
  .glitch::after {
    color: var(--cyan); z-index: -2; text-shadow: 2px 0 var(--cyan);
    animation: glitchB 1.9s infinite linear alternate-reverse;
  }
  @keyframes glitchA {
    0% { clip-path: inset(12% 0 72% 0); transform: translate(-4px, -2px); }
    12% { clip-path: inset(64% 0 8% 0); transform: translate(5px, 1px); }
    25% { clip-path: inset(34% 0 42% 0); transform: translate(-6px, 2px); }
    38% { clip-path: inset(82% 0 4% 0); transform: translate(3px, -1px); }
    50% { clip-path: inset(4% 0 86% 0); transform: translate(-3px, 1px); }
    63% { clip-path: inset(48% 0 30% 0); transform: translate(6px, -2px); }
    76% { clip-path: inset(22% 0 60% 0); transform: translate(-5px, 0); }
    88% { clip-path: inset(70% 0 14% 0); transform: translate(4px, 2px); }
    100% { clip-path: inset(10% 0 78% 0); transform: translate(-2px, -1px); }
  }
  @keyframes glitchB {
    0% { clip-path: inset(70% 0 12% 0); transform: translate(4px, 1px); }
    14% { clip-path: inset(18% 0 64% 0); transform: translate(-5px, -1px); }
    29% { clip-path: inset(42% 0 36% 0); transform: translate(6px, 2px); }
    43% { clip-path: inset(6% 0 84% 0); transform: translate(-3px, 0); }
    57% { clip-path: inset(56% 0 24% 0); transform: translate(5px, -2px); }
    71% { clip-path: inset(28% 0 56% 0); transform: translate(-6px, 1px); }
    85% { clip-path: inset(80% 0 6% 0); transform: translate(3px, -1px); }
    100% { clip-path: inset(48% 0 32% 0); transform: translate(-4px, 2px); }
  }
  .subtitle { color: var(--amber); font-size: 13px; letter-spacing: .12em; text-shadow: 0 0 8px rgba(255,209,102,.45); }

  /* Progress bar */
  .bar-shell {
    margin: 22px 0 8px; border: 1px solid var(--cyan); padding: 4px; position: relative;
    box-shadow: 0 0 18px rgba(0,255,249,.25), inset 0 0 12px rgba(0,255,249,.12);
    animation: barjitter 3.1s infinite steps(1);
  }
  @keyframes barjitter {
    0%,100% { transform: translate(0,0) skewX(0); }
    31% { transform: translate(1px,0) skewX(-.6deg); }
    32% { transform: translate(-2px,0) skewX(.8deg); }
    33% { transform: translate(0,0) skewX(0); }
    67% { transform: translate(0,1px); }
    68% { transform: translate(0,0); }
  }
  .bar-fill {
    height: 34px; width: var(--pct); position: relative; overflow: hidden;
    background: repeating-linear-gradient(90deg, var(--cyan) 0 10px, #009e9b 10px 14px);
    box-shadow: 0 0 22px rgba(0,255,249,.7);
  }
  .bar-fill::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.75), transparent);
    transform: translateX(-100%); animation: sweep 1.8s infinite linear;
  }
  @keyframes sweep { to { transform: translateX(100%); } }
  .bar-meta { display: flex; justify-content: space-between; font-size: 13px; letter-spacing: .12em; margin-top: 6px; }
  .pct { font-size: clamp(30px, 5vw, 56px); font-weight: 900; color: #fff; text-shadow: 3px 0 var(--magenta), -3px 0 var(--cyan); }

  /* Cards grid */
  .grid { display: grid; grid-template-columns: repeat(12, 1fr); gap: 14px; margin-top: 22px; }
  .card {
    border: 1px solid var(--dim); background: rgba(0,30,36,.28); padding: 14px 16px; position: relative;
    box-shadow: inset 0 0 24px rgba(0,255,249,.05);
  }
  .card::before { content: ""; position: absolute; top: -1px; left: -1px; width: 10px; height: 10px; border-top: 2px solid var(--magenta); border-left: 2px solid var(--magenta); }
  .card::after { content: ""; position: absolute; bottom: -1px; right: -1px; width: 10px; height: 10px; border-bottom: 2px solid var(--magenta); border-right: 2px solid var(--magenta); }
  .card h3 { margin: 0 0 8px; font-size: 11px; letter-spacing: .22em; color: var(--magenta); font-weight: 700; text-shadow: 0 0 6px rgba(255,43,214,.55); }
  .big { font-size: 26px; font-weight: 800; color: #fff; text-shadow: 2px 0 rgba(255,43,214,.7), -2px 0 rgba(0,255,249,.7); }
  .card small { color: #6fd9d3; font-size: 11px; letter-spacing: .06em; }
  .span4 { grid-column: span 4; } .span3 { grid-column: span 3; } .span6 { grid-column: span 6; } .span8 { grid-column: span 8; } .span12 { grid-column: span 12; }
  @media (max-width: 820px) { .span4,.span3,.span6,.span8 { grid-column: span 12; } }

  canvas { width: 100%; height: 230px; display: block; }
  .legend { display: flex; gap: 16px; font-size: 11px; letter-spacing: .12em; margin-top: 6px; }
  .dot { display: inline-block; width: 9px; height: 9px; margin-right: 6px; }

  .milestones { display: flex; flex-wrap: wrap; gap: 8px 10px; margin-top: 6px; }
  .ms { font-size: 12px; padding: 4px 8px; border: 1px solid var(--dim); letter-spacing: .08em; }
  .ms.done { color: var(--green); border-color: rgba(125,255,106,.45); text-shadow: 0 0 7px rgba(125,255,106,.5); }
  .ms.wip { color: var(--amber); border-color: rgba(255,209,102,.5); animation: blink 1.2s infinite steps(1); }
  .ms.todo { color: #4d6f73; }

  .sample { white-space: pre-wrap; word-break: break-word; font-size: 13px; line-height: 1.55; color: #c8fffb; max-height: 190px; overflow: hidden; mask-image: linear-gradient(to bottom, #000 70%, transparent); }
  .ticker { position: fixed; left: 0; right: 0; bottom: 0; background: #020406; border-top: 1px solid var(--dim); padding: 7px 0; overflow: hidden; z-index: 5; }
  .ticker span { display: inline-block; white-space: nowrap; font-size: 12px; letter-spacing: .12em; color: var(--magenta); animation: marquee 26s linear infinite; }
  @keyframes marquee { from { transform: translateX(0); } to { transform: translateX(-50%); } }
  .jitter { animation: tj 2.7s infinite steps(1); }
  @keyframes tj { 0%,100% { transform: translate(0,0);} 41% { transform: translate(-2px,1px);} 42% { transform: translate(2px,-1px);} 43% { transform: translate(0,0);} 78% { transform: translate(1px,0);} 79% { transform: translate(-1px,0);} 80% { transform: translate(0,0);} }
  .tiny { font-size: 11px; color: #4d6f73; letter-spacing: .1em; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="tag">// TINYLM-30M :: TRAINING TELEMETRY</span>
    <span class="live">__STATUS__</span>
  </header>

  <div class="glitch" data-text="PROGRESS SIGNAL">PROGRESS SIGNAL</div>
  <div class="subtitle">AIA ENGINEERING ANNUAL REPORT FY2024-25 · __PAGES__ PAGES · __CHARS__ CHARS → __TOKENS__ TOKENS</div>

  <div class="bar-shell jitter">
    <div class="bar-fill" style="--pct: __PCT__%"></div>
  </div>
  <div class="bar-meta">
    <span class="pct">__PCT__%</span>
    <span>STEP __STEP__ / __TOTAL__ &nbsp;·&nbsp; __ETA__</span>
  </div>

  <div class="grid">
    <div class="card span3"><h3>PARAMS</h3><div class="big">__PARAMS__</div><small>8L × 512d · 8 heads · FFN 2048</small></div>
    <div class="card span3"><h3>VAL LOSS</h3><div class="big">__VAL_LOSS__</div><small>val ppl __VAL_PPL__ · best so far</small></div>
    <div class="card span3"><h3>TOKENS</h3><div class="big">__TOKENS__</div><small>vocab __VOCAB__ · ctx 256</small></div>
    <div class="card span3"><h3>CHUNKS</h3><div class="big">876 / 46</div><small>train / val · 257-token windows</small></div>

    <div class="card span8">
      <h3>LOSS TRACE // val + train</h3>
      <canvas id="chart"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:var(--cyan);box-shadow:0 0 8px var(--cyan)"></i>VAL LOSS</span>
        <span><i class="dot" style="background:var(--magenta);box-shadow:0 0 8px var(--magenta)"></i>TRAIN LOSS</span>
        <span class="tiny">glitch-copy offsets are aesthetic, the cyan/magenta dots are real logged values</span>
      </div>
    </div>

    <div class="card span4">
      <h3>MILESTONES</h3>
      <div class="milestones">
        <span class="ms done">✓ PDF EXTRACT</span>
        <span class="ms done">✓ CLEAN</span>
        <span class="ms done">✓ BPE 8K</span>
        <span class="ms done">✓ DATA SHARDS</span>
        <span class="ms done">✓ MODEL 29.5M</span>
        <span class="ms __TRAIN_CLASS__">__TRAIN_MARK__ TRAIN 30M</span>
        <span class="ms __EXPORT_CLASS__">__EXPORT_MARK__ EXPORT</span>
        <span class="ms done">✓ BLOOD ENGINE</span>
        <span class="ms done">✓ PARITY 8.6e-6</span>
        <span class="ms done">✓ PYTEST 15/15</span>
        <span class="ms done">✓ BLOOD TEST 5/5</span>
      </div>
      <p class="tiny" style="margin-top:14px">Blood parity = max abs diff between PyTorch and pure-Blood logits on the same 30M checkpoint.</p>
    </div>

    <div class="card span12">
      <h3>MODEL OUTPUT SNIPPET // step __SAMPLE_STEP__</h3>
      <div class="sample" id="sample">__SAMPLE__</div>
    </div>
  </div>
</div>

<div class="ticker"><span>__TICKER__</span></div>

<script>
const DATA = __DATA__;
const cv = document.getElementById('chart');
const ctx = cv.getContext('2d');
function resize() {
  const r = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * r; cv.height = cv.clientHeight * r;
  ctx.setTransform(r, 0, 0, r, 0, 0);
  draw();
}
function draw() {
  const W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const rows = DATA.log;
  const pad = {l: 46, r: 12, t: 14, b: 26};
  const xs = rows.map(r => r.step);
  const ys = rows.flatMap(r => [r.train_loss, r.val_loss]).filter(v => v != null && isFinite(v));
  if (xs.length < 2) return;
  const minX = Math.min(...xs, DATA.step), maxX = Math.max(...xs, DATA.step, DATA.total);
  let minY = Math.min(...ys) - .25, maxY = Math.max(...ys) + .25;
  const X = x => pad.l + (x - minX) / Math.max(1, maxX - minX) * (W - pad.l - pad.r);
  const Y = y => pad.t + (1 - (y - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  // grid
  ctx.strokeStyle = 'rgba(0,255,249,.12)'; ctx.lineWidth = 1; ctx.font = '10px monospace'; ctx.fillStyle = 'rgba(111,217,211,.75)';
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + i / 4 * (H - pad.t - pad.b);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText((maxY - i / 4 * (maxY - minY)).toFixed(2), 4, y + 3);
  }
  ctx.fillText('step ' + Math.round(minX), pad.l, H - 8);
  ctx.fillText('step ' + Math.round(maxX), W - pad.r - 56, H - 8);

  function line(key, color, dx, dy, blur) {
    const pts = rows.filter(r => r[key] != null && isFinite(r[key])).map(r => [X(r.step) + dx, Y(r[key]) + dy]);
    if (pts.length < 1) return;
    ctx.save(); ctx.shadowColor = color; ctx.shadowBlur = blur; ctx.strokeStyle = color; ctx.lineWidth = 2;
    ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
    ctx.fillStyle = color;
    pts.forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, 7); ctx.fill(); });
    ctx.restore();
  }
  // glitch ghost copies
  line('val_loss', 'rgba(255,43,214,.35)', 4, 1, 10);
  line('train_loss', 'rgba(0,255,249,.28)', -4, -1, 10);
  // real lines
  line('val_loss', '#00fff9', 0, 0, 14);
  line('train_loss', '#ff2bd6', 0, 0, 14);
}
window.addEventListener('resize', resize);

// occasional text glitch on the title
const title = document.querySelector('.glitch');
const original = title.dataset.text;
setInterval(() => {
  if (Math.random() > .35) return;
  const glyphs = '█▓▒░#@%&$?!<>/\\';
  let s = original.split('');
  for (let i = 0; i < 4; i++) s[Math.floor(Math.random() * s.length)] = glyphs[Math.floor(Math.random() * glyphs.length)];
  title.textContent = s.join('');
  setTimeout(() => { title.textContent = original; }, 90 + Math.random() * 120);
}, 380);

// scramble numeric cards briefly
document.querySelectorAll('.big').forEach(el => {
  const real = el.textContent; const glyphs = '0123456789., ';
  setInterval(() => {
    if (Math.random() > .3) return;
    el.textContent = real.split('').map(c => Math.random() < .28 ? glyphs[Math.floor(Math.random() * glyphs.length)] : c).join('');
    setTimeout(() => { el.textContent = real; }, 110);
  }, 1400 + Math.random() * 900);
});
resize();
</script>
</body>
</html>
"""


def read_log(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "step": int(r["step"]),
                "lr": float(r["lr"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
                "val_ppl": float(r["val_ppl"]),
                "elapsed_s": float(r["elapsed_s"]),
            })
    return rows


def last_sample(path: Path) -> tuple[int, str]:
    if not path.exists():
        return 0, "(no samples yet)"
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"=== step (\d+) ===", text)
    if len(parts) < 3:
        return 0, text.strip()[-600:]
    step = int(parts[-2])
    block = parts[-1].strip()
    # drop the prompt line to show generation
    lines = block.splitlines()
    if lines and lines[0].startswith("[prompt]"):
        lines = lines[1:]
    return step, "\n".join(lines)[:700]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-steps", type=int, default=550)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "progress.html")
    args = ap.parse_args()

    rows = read_log(ART / "train_log.csv")
    sample_step, sample = last_sample(ART / "samples.txt")
    logged_step = rows[-1]["step"] if rows else 0
    step = max(logged_step, sample_step)
    total = args.total_steps
    pct = max(0.0, min(100.0, step / total * 100.0))
    best = min(rows, key=lambda r: r["val_loss"]) if rows else None
    last = rows[-1] if rows else None
    train_done = step >= total

    if train_done:
        status = "● TRAINING COMPLETE"
        train_class, train_mark = "done", "✓"
        export_class, export_mark = "done", "✓"
        eta = "finished"
    else:
        remaining = total - step
        sec_per_step = 1.9
        mins = remaining * sec_per_step / 60.0
        status = "◉ TRAINING LIVE"
        train_class, train_mark = "wip", "◐"
        export_dir = ART / "export" / "manifest.json"
        export_class, export_mark = ("todo", "·") if not export_dir.exists() else ("wip", "◐")
        eta = f"~{mins:.1f} min remaining"

    data = {
        "log": rows,
        "step": step,
        "total": total,
    }

    ticker_words = [
        "TINYLM-30M :: 29,545,472 PARAMS",
        "PURE BLOOD INFERENCE · NO RUST · NO FFI",
        "BLOOD PARITY 8.6e-6",
        "TOKENS 237,184 · CHARS/TOKEN 3.895",
        "AIA ENGINEERING ANNUAL REPORT FY2024-25",
        "SYSTEM ONLINE",
    ]
    ticker = "  ░▒▓  ".join(ticker_words + ticker_words)

    html = TEMPLATE
    repl = {
        "__STATUS__": status,
        "__PAGES__": "321",
        "__CHARS__": "923,722",
        "__TOKENS__": "237,184",
        "__PCT__": f"{pct:.0f}",
        "__STEP__": f"{step}",
        "__TOTAL__": f"{total}",
        "__ETA__": eta,
        "__PARAMS__": "29,545,472",
        "__VAL_LOSS__": f"{best['val_loss']:.4f}" if best else "—",
        "__VAL_PPL__": f"{best['val_ppl']:.2f}" if best else "—",
        "__VOCAB__": "8,192",
        "__TRAIN_CLASS__": train_class,
        "__TRAIN_MARK__": train_mark,
        "__EXPORT_CLASS__": export_class,
        "__EXPORT_MARK__": export_mark,
        "__SAMPLE_STEP__": str(sample_step),
        "__SAMPLE__": sample.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"),
        "__TICKER__": ticker + "  ░▒▓  " + ticker,
        "__DATA__": json.dumps(data),
    }
    for k, v in repl.items():
        html = html.replace(k, v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} (step {step}/{total}, {pct:.0f}%)")


if __name__ == "__main__":
    main()
