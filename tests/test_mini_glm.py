import math

import torch

from tinylm.config import count_parameters, load_config
from tinylm.model import MiniGLM, build_model
from tinylm.model.mini_glm import RMSNorm, apply_rope, precompute_rope, rotate_half


def test_mini_glm_param_count():
    cfg = load_config("configs/mini-glm-7m.toml")
    assert cfg.model.arch == "mini_glm"
    assert count_parameters(cfg.model) == 7_016_963
    model = build_model(cfg.model)
    assert sum(p.numel() for p in model.parameters()) == 7_016_963


def test_mini_glm_forward_and_loss():
    cfg = load_config("configs/mini-glm-7m.toml")
    model = MiniGLM(cfg.model).eval()
    x = torch.randint(0, cfg.model.vocab_size, (2, 32))
    y = torch.randint(0, cfg.model.vocab_size, (2, 32))
    with torch.no_grad():
        logits, loss = model(x, y)
    assert logits.shape == (2, 32, cfg.model.vocab_size)
    assert torch.isfinite(loss)


def test_mini_glm_causal_mask():
    cfg = load_config("configs/mini-glm-7m.toml")
    torch.manual_seed(0)
    model = MiniGLM(cfg.model).eval()
    x = torch.randint(0, cfg.model.vocab_size, (2, 24))
    x2 = x.clone()
    x2[:, 12:] = torch.randint(0, cfg.model.vocab_size, (2, 12))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5)
    assert not torch.allclose(a[:, 12:], b[:, 12:])


def test_mini_glm_loop_count_changes_output():
    cfg = load_config("configs/mini-glm-7m.toml")
    torch.manual_seed(0)
    model = MiniGLM(cfg.model).eval()
    x = torch.randint(0, cfg.model.vocab_size, (1, 16))
    with torch.no_grad():
        a, _ = model(x, loop_iters=1)
        b, _ = model(x, loop_iters=3)
    assert a.shape == b.shape
    assert not torch.allclose(a, b)


def test_rmsnorm():
    norm = RMSNorm(4, 1e-5).eval()
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with torch.no_grad():
        y = norm(x)
    expected = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
    assert torch.allclose(y, expected, atol=1e-6)


def test_rope_preserves_norm_and_position_zero_identity():
    cos, sin = precompute_rope(16, 8)
    x = torch.randn(2, 2, 16, 8)
    with torch.no_grad():
        y = apply_rope(x, cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0))
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.allclose(y[..., 0, :], x[..., 0, :], atol=1e-6)  # pos 0 has angle 0
    # rotate_half is an orthogonal transform
    r = rotate_half(x)
    assert torch.allclose(r.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_mini_glm_overfits_one_batch():
    cfg = load_config("configs/mini-glm-7m.toml")
    torch.manual_seed(0)
    model = MiniGLM(cfg.model)
    x = torch.randint(0, cfg.model.vocab_size, (2, 64))
    y = torch.randint(0, cfg.model.vocab_size, (2, 64))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    losses = []
    for _ in range(40):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0], f"loss did not drop enough: {losses[0]:.2f} -> {losses[-1]:.2f}"
