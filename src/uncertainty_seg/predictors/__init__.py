"""Predictor registry with lazy import. Only stream A edits this file."""
from __future__ import annotations

import importlib
from typing import Any

from .base import Prediction, Predictor, load_prediction, save_prediction

REGISTRY: dict[str, str] = {
    "deterministic": "uncertainty_seg.predictors.deterministic:DeterministicPredictor",
    "mc_dropout": "uncertainty_seg.predictors.mc_dropout:MCDropoutPredictor",
    "ensemble": "uncertainty_seg.predictors.ensemble:EnsemblePredictor",
}


def get_predictor(name: str, **kw: Any) -> Predictor:
    """Import the module of `name` only now, and build the predictor with `kw`."""
    if name not in REGISTRY:
        raise KeyError(f"unknown predictor {name!r}; known: {sorted(REGISTRY)}")
    module, _, cls = REGISTRY[name].partition(":")
    return getattr(importlib.import_module(module), cls)(**kw)


__all__ = ["REGISTRY", "Prediction", "Predictor", "get_predictor", "load_prediction", "save_prediction"]
