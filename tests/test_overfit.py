import torch

from tinylm.config import load_config
from tinylm.model import build_model


def test_overfit_one_batch():
    """A working model+optimizer must be able to memorize one tiny batch."""
    cfg = load_config("configs/tinylm-1m.toml")
    torch.manual_seed(0)
    model = build_model(cfg.model)
    x = torch.randint(0, cfg.model.vocab_size, (2, 32))
    y = torch.randint(0, cfg.model.vocab_size, (2, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(60):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], f"loss did not drop enough: {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert losses[-1] < 1.0, f"final loss too high: {losses[-1]:.3f}"
