"""MC dropout for the U-Net (experiment 02): placement, inference mode and the shared model builder."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .unet import build_unet


def add_mc_dropout(model: nn.Module, p: float) -> nn.Module:
    """Add element-wise `nn.Dropout(p)` on the bottleneck (encoder output) and after each
    of the 5 decoder blocks. The dropout modules have no weights, so a state dict is the
    same with or without them. Return the same model."""
    if not 0.0 <= p < 1.0:
        raise ValueError("dropout p must be in [0, 1)")
    if hasattr(model, "mc_dropouts"):
        raise ValueError("the model already has MC dropout")
    mods = nn.ModuleList([nn.Dropout(p) for _ in range(1 + len(model.decoder.blocks))])
    model.mc_dropouts = mods  # registered so that model.train()/eval() and .to() reach them

    def on_encoder(_m, _inp, out):
        return [*out[:-1], mods[0](out[-1])]

    model.encoder.register_forward_hook(on_encoder)
    for i, block in enumerate(model.decoder.blocks):
        block.register_forward_hook(lambda _m, _inp, out, d=mods[i + 1]: d(out))
    return model


def dropout_modules(model: nn.Module) -> list[nn.Dropout]:
    return [m for m in model.modules() if isinstance(m, nn.Dropout)]


def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """`model.eval()`, then only the dropout modules back to train mode.
    Batch norm keeps its running statistics."""
    model.eval()
    for m in dropout_modules(model):
        m.train()
    return model


def build_model(cfg: dict[str, Any], encoder_weights: str | None = "config",
                dropout_p: float | None = None) -> nn.Module:
    """The one builder for training and for loading checkpoints. `dropout_p` overrides
    `cfg["model"]["dropout_p"]`. Absent or None means no dropout."""
    p = dropout_p if dropout_p is not None else cfg["model"].get("dropout_p")
    model = build_unet(cfg, encoder_weights)
    return add_mc_dropout(model, float(p)) if p is not None else model


def load_model(ckpt: str | Any, cfg: dict[str, Any], device: torch.device | str = "cpu") -> nn.Module:
    """Build with `build_model(cfg)` (no download) and load the `state_dict` of a checkpoint."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    p = state.get("dropout_p") if cfg["model"].get("dropout_p") is None else None
    model = build_model(cfg, encoder_weights=None, dropout_p=p)
    model.load_state_dict(state["state_dict"])
    return model.to(device)
