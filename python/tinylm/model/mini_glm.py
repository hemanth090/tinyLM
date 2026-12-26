"""MiniGLM: a tiny GLM-5.4-style Loop Transformer.

Layout (prelude -> gated loop -> coda):

    x = tok_emb[idx]
    for layer in prelude:   x = block(x)
    for i in range(loop_iters):
        h = x
        for layer in loop_block: h = block(h)       # same weights reused
        gate = sigmoid(W_g[i] @ x + b_g[i])         # per-token, per-iteration gate
        x = x + gate * (h - x)                      # progressive update
    for layer in coda:      x = block(x)
    logits = head(rmsnorm(x))                       # head tied to tok_emb

Modern parts: RMSNorm, RoPE, SwiGLU FFN, bias-free linears, tied embeddings.
No positional embedding table (RoPE is computed, not learned).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


def precompute_rope(context_length: int, head_dim: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(context_length, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (ctx, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (ctx, hd)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, hd); cos/sin: (T, hd)
    return x * cos + rotate_half(x) * sin


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class MiniGLMAttention(nn.Module):
    def __init__(self, n_heads: int, d_model: int, context_length: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        cos, sin = precompute_rope(context_length, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.scale = self.head_dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)
        cos = self.rope_cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[:T].unsqueeze(0).unsqueeze(0)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class MiniGLMBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.layernorm_eps)
        self.attn = MiniGLMAttention(cfg.n_heads, cfg.d_model, cfg.context_length, cfg.dropout)
        self.ln2 = RMSNorm(cfg.d_model, cfg.layernorm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if not cfg.tie_embeddings:
            raise NotImplementedError("MiniGLM uses tied embeddings")
        if cfg.prelude_layers + cfg.loop_layers + cfg.coda_layers != cfg.n_layers:
            raise ValueError("prelude_layers + loop_layers + coda_layers must equal n_layers")
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.prelude = nn.ModuleList([MiniGLMBlock(cfg) for _ in range(cfg.prelude_layers)])
        self.loop_block = nn.ModuleList([MiniGLMBlock(cfg) for _ in range(cfg.loop_layers)])
        self.coda = nn.ModuleList([MiniGLMBlock(cfg) for _ in range(cfg.coda_layers)])
        self.ln_f = RMSNorm(cfg.d_model, cfg.layernorm_eps)

        self.loop_iters = cfg.loop_iters
        # per-iteration, per-token gates over the residual stream
        self.gate_weight = nn.Parameter(torch.empty(cfg.loop_iters, cfg.d_model))
        self.gate_bias = nn.Parameter(torch.full((cfg.loop_iters,), cfg.gate_init_bias))
        self.apply(self._init_weights)
        # gate weights are not covered by _init_weights (not nn.Linear): init explicitly
        nn.init.normal_(self.gate_weight, mean=0.0, std=0.02)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, loop_iters: int | None = None):
        B, T = idx.shape
        if T > self.cfg.context_length:
            raise ValueError(f"sequence length {T} > context {self.cfg.context_length}")
        n_loops = self.cfg.loop_iters if loop_iters is None else loop_iters
        x = self.drop(self.tok_emb(idx))

        for layer in self.prelude:
            x = layer(x)

        for i in range(n_loops):
            h = x
            for layer in self.loop_block:
                h = layer(h)
            g_idx = min(i, self.cfg.loop_iters - 1)
            gate = torch.sigmoid(
                F.linear(
                    x,
                    self.gate_weight[g_idx : g_idx + 1],
                    self.gate_bias[g_idx : g_idx + 1],
                )
            )  # (B, T, 1)
            x = x + gate * (h - x)

        for layer in self.coda:
            x = layer(x)

        x = self.ln_f(x)
        logits = F.linear(x, self.tok_emb.weight)  # tied, bias-free head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        greedy: bool = False,
        loop_iters: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_length :]
            logits, _ = self(idx_cond, loop_iters=loop_iters)
            logits = logits[:, -1, :]
            if greedy:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    vals, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < vals[:, -1:], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
