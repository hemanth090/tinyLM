"""TinyLM command-line entry points.

Examples:
  python -m tinylm.cli extract --pdf report.pdf
  python -m tinylm.cli clean
  python -m tinylm.cli tokenize --config configs/tinylm-30m.toml
  python -m tinylm.cli prepare  --config configs/tinylm-30m.toml
  python -m tinylm.cli train    --config configs/tinylm-30m.toml
  python -m tinylm.cli export   --config configs/tinylm-30m.toml
  python -m tinylm.cli sample   --config configs/tinylm-30m.toml --prompt "AIA Engineering"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config

ROOT = Path(__file__).resolve().parents[2]


def _dirs(name: str):
    artifacts = ROOT / "models" / name
    data = ROOT / "data" / "processed" / name
    return artifacts, data


def cmd_extract(args) -> int:
    from .data.extract import extract

    extract(args.pdf, args.out_dir)
    return 0


def cmd_clean(args) -> int:
    from .data.clean import clean_corpus

    clean_corpus(args.raw, args.out)
    return 0


def cmd_tokenize(args) -> int:
    from .tokenizer import ByteLevelBPE, save_tokenizer

    cfg = load_config(args.config)
    artifacts, _ = _dirs(cfg.model.name)
    artifacts.mkdir(parents=True, exist_ok=True)
    text = Path(args.corpus).read_text(encoding="utf-8")
    tok = ByteLevelBPE.train(text, vocab_size=cfg.tokenizer.vocab_size)
    out = artifacts / "tokenizer.json"
    save_tokenizer(tok, out)
    print(f"saved {out} (vocab {tok.vocab_size})")
    return 0


def cmd_prepare(args) -> int:
    from .data.prepare import prepare

    cfg = load_config(args.config)
    artifacts, data = _dirs(cfg.model.name)
    prepare(
        Path(args.corpus),
        artifacts / "tokenizer.json",
        data,
        context_length=cfg.model.context_length,
        val_fraction=cfg.train.val_fraction,
        seed=cfg.train.seed,
    )
    return 0


def cmd_train(args) -> int:
    from .train.loop import train_model

    cfg = load_config(args.config)
    artifacts, data = _dirs(cfg.model.name)
    train_model(cfg, data, artifacts, resume=args.resume, max_steps=args.max_steps)
    return 0


def cmd_sample(args) -> int:
    from .eval.sample import generate_text
    from .train.checkpoint import load_checkpoint
    from .tokenizer.io import load_tokenizer

    cfg = load_config(args.config)
    artifacts, _ = _dirs(cfg.model.name)
    ckpt = artifacts / args.checkpoint
    model, _ = load_checkpoint(ckpt, device=args.device)
    tok = load_tokenizer(artifacts / "tokenizer.json")
    text = generate_text(
        model,
        tok,
        args.prompt,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        greedy=args.greedy,
    )
    print(text)
    return 0


def cmd_export(args) -> int:
    from .export.to_binary import export_checkpoint

    cfg = load_config(args.config)
    artifacts, _ = _dirs(cfg.model.name)
    out_dir = Path(args.out_dir) if args.out_dir else artifacts / "export"
    export_checkpoint(
        artifacts / args.checkpoint,
        out_dir,
        tokenizer_src=artifacts / "tokenizer.json",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tinylm", description="TinyLM training pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="PDF -> per-page Markdown (pymupdf4llm)")
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("clean", help="raw pages -> corpus.md")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "processed" / "raw_pages.json")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "corpus.md")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("clean-lm", help="raw pages -> plain clean text (no markdown/table noise)")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "processed" / "raw_pages.json")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "corpus_clean.txt")
    p.set_defaults(func=lambda a: (__import__("tinylm.data.clean_text", fromlist=["clean_corpus_plain"]).clean_corpus_plain(a.raw, a.out), 0)[1])

    p = sub.add_parser("tokenize", help="train byte-level BPE tokenizer from corpus")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=ROOT / "data" / "processed" / "corpus.md")
    p.set_defaults(func=cmd_tokenize)

    p = sub.add_parser("prepare", help="encode corpus into tokens.bin + split.json")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=ROOT / "data" / "processed" / "corpus.md")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="train the model")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("sample", help="generate text from a checkpoint")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=str, default="AIA Engineering Limited")
    p.add_argument("--checkpoint", type=str, default="best.pt")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--device", type=str, default="cpu")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("export", help="checkpoint -> manifest.json + model.bin + tokenizer.json")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=str, default="best.pt")
    p.add_argument("--out-dir", type=Path, default=None)
    p.set_defaults(func=cmd_export)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
