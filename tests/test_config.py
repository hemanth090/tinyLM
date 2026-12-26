import pytest

from tinylm.config import Config, count_parameters, load_config


def test_30m_param_count():
    cfg = load_config("configs/tinylm-30m.toml")
    assert count_parameters(cfg.model) == 29_545_472


def test_1m_param_count():
    cfg = load_config("configs/tinylm-1m.toml")
    assert count_parameters(cfg.model) == 957_184


def test_mismatched_expected_params_rejected(tmp_path):
    text = open("configs/tinylm-1m.toml").read().replace("expected_params = 957184", "expected_params = 1234")
    bad = tmp_path / "bad.toml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="computed"):
        load_config(bad)


def test_head_dim():
    cfg = load_config("configs/tinylm-30m.toml")
    assert cfg.model.head_dim == 64
    assert cfg.model.n_heads * cfg.model.head_dim == cfg.model.d_model
