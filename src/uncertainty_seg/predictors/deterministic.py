"""Deterministic predictor: one forward pass, logits = model output (stream A)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .base import Prediction


class DeterministicPredictor:
    def __init__(self, ckpt: Any = None, cfg: Any = None, model: Any = None):
        """Use `model` when given, else load `ckpt` with `build_model(cfg)`."""
        if model is None:
            if ckpt is None or cfg is None:
                raise ValueError("give `model`, or both `ckpt` and `cfg`")
            from ..models.unet import build_unet
            model = build_unet(cfg, encoder_weights=None)  # weights come from the checkpoint
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state["state_dict"])
        self.model = model

    @torch.no_grad()
    def predict(self, loader: Any, device: Any) -> Prediction:
        """One eval-mode pass. The loader yields (image, mask, ids); the order is kept."""
        device = torch.device(device)
        self.model.to(device).eval()
        ids: list[str] = []
        out: list[np.ndarray] = []
        for x, _, batch_ids in loader:
            logits = self.model(x.to(device))
            out.append(logits[:, 0].float().cpu().numpy())
            ids.extend(batch_ids)
        if not out:
            raise ValueError("the loader is empty")
        return Prediction(ids=ids, logits=np.concatenate(out).astype(np.float32))
