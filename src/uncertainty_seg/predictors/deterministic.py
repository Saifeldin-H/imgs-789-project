"""Deterministic predictor: one forward pass, logits = model output (stream A)."""
from __future__ import annotations

from typing import Any

from .base import Prediction


class DeterministicPredictor:
    def __init__(self, ckpt: Any = None, cfg: Any = None, model: Any = None):
        """Use `model` when given, else load `ckpt` with `build_model(cfg)`."""
        raise NotImplementedError("stream A")

    def predict(self, loader: Any, device: Any) -> Prediction:
        raise NotImplementedError("stream A")
