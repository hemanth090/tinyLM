from ..config import ModelConfig, count_parameters
from .mini_glm import MiniGLM
from .model import TinyLM


def build_model(cfg: ModelConfig):
    if cfg.arch == "mini_glm":
        model = MiniGLM(cfg)
    else:
        model = TinyLM(cfg)
    expected = count_parameters(cfg)
    actual = sum(p.numel() for p in model.parameters())
    if actual != expected or actual != cfg.expected_params:
        raise ValueError(
            f"parameter count mismatch: model={actual:,}, formula={expected:,}, "
            f"expected={cfg.expected_params:,}"
        )
    return model


__all__ = ["TinyLM", "MiniGLM", "build_model", "count_parameters"]
