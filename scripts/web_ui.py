#!/usr/bin/env python3
"""Local web UI + HTTP server for MiniGLM-7M (the loop transformer trained on the clean PDF corpus).

Run:  PYTHONPATH=python .venv/bin/python scripts/web_ui.py --port 8791
Open: http://127.0.0.1:8791/
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "python"))

from tinylm.config import load_config
from tinylm.tokenizer.io import load_tokenizer
from tinylm.train.checkpoint import load_checkpoint

WEB = ROOT / "web" / "mini_glm.html"
CKPT = ROOT / "models" / "mini-glm-7m" / "final.pt"
CONFIG = ROOT / "configs" / "mini-glm-7m.toml"
TOKENIZER = ROOT / "models" / "mini-glm-7m" / "tokenizer.json"

device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = load_config(CONFIG)
model, ckpt = load_checkpoint(CKPT, device=device)
model.eval()
tokenizer = load_tokenizer(TOKENIZER)
gen_lock = threading.Lock()
PARAMS = sum(p.numel() for p in model.parameters())


@torch.no_grad()
def generate(prompt: str, max_new_tokens: int, temperature: float, top_k: int, loop_iters: int) -> dict:
    with gen_lock:
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = tokenizer.encode(" ")
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.time()
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0.01 else 1.0,
            top_k=(top_k if top_k > 0 else None),
            greedy=(temperature <= 0.01),
            loop_iters=loop_iters,
        )
        if device == "mps":
            torch.mps.synchronize()
        elapsed = time.time() - t0
        all_ids = out[0].cpu().tolist()
        new_ids = all_ids[len(ids) :]
        full_text = tokenizer.decode(all_ids)
        prompt_text = tokenizer.decode(ids)
        return {
            "text": full_text,
            "prompt": prompt_text,
            "generated_text": tokenizer.decode(new_ids),
            "prompt_tokens": len(ids),
            "generated_tokens": len(new_ids),
            "loop_iters": loop_iters,
            "temperature": temperature,
            "top_k": top_k,
            "elapsed_ms": round(elapsed * 1000),
            "tokens_per_s": round(len(new_ids) / max(elapsed, 1e-9), 1),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "MiniGLMWebUI/1.0"

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            if not WEB.exists():
                return self._send(500, b"web/mini_glm.html missing", "text/plain; charset=utf-8")
            return self._send(200, WEB.read_bytes(), "text/html; charset=utf-8")
        if path == "/health":
            return self._json(200, {
                "status": "ok",
                "model": cfg.model.name,
                "device": device,
                "params": PARAMS,
                "params_expected": cfg.model.expected_params,
                "context": cfg.model.context_length,
                "step": int(ckpt.get("step", 0)),
                "loop_iters": cfg.model.loop_iters,
            })
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/generate":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                return self._json(400, {"error": "bad body size"})
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(body.get("prompt", ""))
            if not prompt.strip():
                return self._json(400, {"error": "prompt must not be empty"})
            max_new = int(body.get("max_new_tokens", 128))
            temperature = float(body.get("temperature", 0.7))
            top_k = int(body.get("top_k", 50))
            loop_iters = int(body.get("loop_iters", 3))
            if not (1 <= max_new <= 512):
                return self._json(400, {"error": "max_new_tokens must be 1..512"})
            if not (0.0 <= temperature <= 2.0):
                return self._json(400, {"error": "temperature must be 0..2"})
            if not (0 <= top_k <= 4096):
                return self._json(400, {"error": "top_k must be 0..4096 (0 = off)"})
            if not (1 <= loop_iters <= 6):
                return self._json(400, {"error": "loop_iters must be 1..6"})
            return self._json(200, generate(prompt, max_new, temperature, top_k, loop_iters))
        except json.JSONDecodeError:
            return self._json(400, {"error": "body is not valid JSON"})
        except Exception as e:
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    print(f"loaded {cfg.model.name} from {CKPT.name} on {device} ({PARAMS:,} params, step {ckpt.get('step')})", flush=True)
    print(f"MiniGLM-7M UI: http://127.0.0.1:{args.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
