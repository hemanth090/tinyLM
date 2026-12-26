"""Pre-norm transformer block with explicit tanh-approximation GELU.

The GELU formula is written out (not F.gelu) so the Blood forward pass can
implement the exact same math and pass the logit parity test.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .attention import CausalSelfAttention

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    return 0.5 * x * (1.0 + torch.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x.pow(3))))


class MLP(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_hidden, bias=True)
        self.fc2 = nn.Linear(ffn_hidden, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(gelu_tanh(self.fc1(x))))


class Block(nn.Module):
    def __init__(
        self,
        n_heads: int,
        d_model: int,
        ffn_hidden: int,
        context_length: int,
        dropout: float,
        layernorm_eps: float,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=layernorm_eps)
        self.attn = CausalSelfAttention(n_heads, d_model, context_length, dropout)
        self.ln2 = nn.LayerNorm(d_model, eps=layernorm_eps)
        self.mlp = MLP(d_model, ffn_hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
