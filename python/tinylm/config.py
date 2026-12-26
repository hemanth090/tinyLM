"""Single source of truth for model + training settings.

Everything reads the same TOML recipe book. The parameter count is computed
from the architecture and checked against `expected_params`, so a typo or a
stale README can never silently change the model size.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int
    context_length: int
    n_layers: int
    d_model: int
    n_heads: int
    ffn_hidden: int
    dropout: float
    layernorm_eps: float
    tie_embeddings: bool
    expected_params: int
    # Architecture switches (defaults keep the original GPT-2-style TinyLM configs working)
    arch: str = "tinylm"          # "tinylm" | "mini_glm"
    position: str = "learned"     # "learned" | "rope"
    mlp: str = "gelu"             # "gelu" | "swiglu"
    norm: str = "layernorm"       # "layernorm" | "rmsnorm"
    prelude_layers: int = 0
    loop_layers: int = 0
    coda_layers: int = 0
    loop_iters: int = 0
    gate_init_bias: float = -2.0

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} not divisible by n_heads={self.n_heads}"
            )
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int
    pretokenizer: str = "gpt2"


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float
    grad_clip: float
    max_steps: int
    eval_every: int
    eval_batches: int
    sample_every: int
    val_fraction: float
    seed: int
    device: str = "mps"


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    tokenizer: TokenizerConfig
    train: TrainConfig
    path: Path = field(default=Path("configs/tinylm-30m.toml"))


def count_parameters(mc: ModelConfig) -> int:
    """Exact parameter count for the TinyLM architecture.

    Per block:
      - QKV projection (d -> 3d, with bias): 3*(d*d + d)
      - output projection (d -> d, with bias): d*d + d
      - 2 affine LayerNorms: 2 * 2d
      - FFN (d -> f -> d, both with bias): (d*f + f) + (f*d + d)
    Global:
      - token embeddings: V*d
      - learned positional embeddings: ctx*d
      - final affine LayerNorm: 2d
      - output head: 0 if tied, else V*d (bias-free always)
    """
    d, f = mc.d_model, mc.ffn_hidden
    if mc.arch == "mini_glm":
        # MiniGLM block: bias-free QKV + out proj (4*d^2), 2 RMSNorm weights (2*d),
        # SwiGLU with hidden f (3*d*f). No positional table: RoPE.
        per_block = 4 * d * d + 2 * d + 3 * d * f
        embeddings = mc.vocab_size * d
        final_norm = d
        gates = mc.loop_iters * (d + 1)
        head = 0 if mc.tie_embeddings else mc.vocab_size * d
        return mc.n_layers * per_block + embeddings + gates + final_norm + head

    qkv = 3 * (d * d + d)
    out_proj = d * d + d
    block_norms = 2 * (2 * d)
    ffn = (d * f + f) + (f * d + d)
    per_block = qkv + out_proj + block_norms + ffn

    embeddings = mc.vocab_size * d + mc.context_length * d
    final_norm = 2 * d
    head = 0 if mc.tie_embeddings else mc.vocab_size * d
    return mc.n_layers * per_block + embeddings + final_norm + head


def validate_config(cfg: Config) -> None:
    mc = cfg.model
    if mc.vocab_size != cfg.tokenizer.vocab_size:
        raise ValueError(
            f"model vocab_size={mc.vocab_size} != tokenizer vocab_size={cfg.tokenizer.vocab_size}"
        )
    mc.head_dim  # raises if d_model % n_heads != 0
    if mc.arch == "mini_glm":
        if mc.prelude_layers + mc.loop_layers + mc.coda_layers != mc.n_layers:
            raise ValueError("prelude_layers + loop_layers + coda_layers must equal n_layers")
        if mc.loop_layers < 1 or mc.loop_iters < 1:
            raise ValueError("mini_glm needs loop_layers >= 1 and loop_iters >= 1")
        if not mc.tie_embeddings:
            raise ValueError("mini_glm only supports tied embeddings")
    actual = count_parameters(mc)
    if actual != mc.expected_params:
        raise ValueError(
            f"{mc.name}: computed {actual:,} params but expected {mc.expected_params:,}"
        )


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    m = raw["model"]
    model = ModelConfig(
        name=m["name"],
        vocab_size=m["vocab_size"],
        context_length=m["context_length"],
        n_layers=m["n_layers"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        ffn_hidden=m["ffn_hidden"],
        dropout=m["dropout"],
        layernorm_eps=m["layernorm_eps"],
        tie_embeddings=m["tie_embeddings"],
        expected_params=m["expected_params"],
        arch=m.get("arch", "tinylm"),
        position=m.get("position", "learned" if m.get("arch", "tinylm") == "tinylm" else "rope"),
        mlp=m.get("mlp", "gelu" if m.get("arch", "tinylm") == "tinylm" else "swiglu"),
        norm=m.get("norm", "layernorm" if m.get("arch", "tinylm") == "tinylm" else "rmsnorm"),
        prelude_layers=m.get("prelude_layers", 0),
        loop_layers=m.get("loop_layers", 0),
        coda_layers=m.get("coda_layers", 0),
        loop_iters=m.get("loop_iters", 0),
        gate_init_bias=m.get("gate_init_bias", -2.0),
    )
    t = raw.get("tokenizer", {})
    tokenizer = TokenizerConfig(
        vocab_size=t.get("vocab_size", model.vocab_size),
        pretokenizer=t.get("pretokenizer", "gpt2"),
    )
    tr = raw["train"]
    train = TrainConfig(
        batch_size=tr["batch_size"],
        lr=tr["lr"],
        min_lr=tr["min_lr"],
        warmup_steps=tr["warmup_steps"],
        weight_decay=tr["weight_decay"],
        grad_clip=tr["grad_clip"],
        max_steps=tr["max_steps"],
        eval_every=tr["eval_every"],
        eval_batches=tr["eval_batches"],
        sample_every=tr["sample_every"],
        val_fraction=tr["val_fraction"],
        seed=tr["seed"],
        device=tr.get("device", "mps"),
    )
    cfg = Config(model=model, tokenizer=tokenizer, train=train, path=path)
    validate_config(cfg)
    return cfg
