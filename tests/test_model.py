import torch

from tinylm.config import load_config
from tinylm.model import build_model


def test_model_param_counts():
    for name, expected in [("configs/tinylm-30m.toml", 29_545_472), ("configs/tinylm-1m.toml", 957_184)]:
        cfg = load_config(name)
        model = build_model(cfg.model)
        assert sum(p.numel() for p in model.parameters()) == expected


def test_forward_shapes():
    cfg = load_config("configs/tinylm-1m.toml")
    model = build_model(cfg.model).eval()
    x = torch.randint(0, cfg.model.vocab_size, (2, 16))
    y = torch.randint(0, cfg.model.vocab_size, (2, 16))
    with torch.no_grad():
        logits, loss = model(x, y)
    assert logits.shape == (2, 16, cfg.model.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_causal_mask_blocks_future_tokens():
    cfg = load_config("configs/tinylm-1m.toml")
    torch.manual_seed(0)
    model = build_model(cfg.model).eval()
    x = torch.randint(0, cfg.model.vocab_size, (2, 24))
    x2 = x.clone()
    x2[:, 12:] = torch.randint(0, cfg.model.vocab_size, (2, 12))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)
    assert not torch.allclose(a[:, 12:], b[:, 12:])


def test_tied_embeddings():
    cfg = load_config("configs/tinylm-1m.toml")
    model = build_model(cfg.model)
    assert model.cfg.tie_embeddings
    # head has no separate parameters: wte is the only vocab-sized weight
    big = [p for p in model.parameters() if p.numel() == cfg.model.vocab_size * cfg.model.d_model]
    assert len(big) == 1
