"""Deep ensemble predictor (experiment 03, stream C).

Mean of the member sigmoid probabilities, variance across members. The result holds
logit(p-bar) as the contract in `predictors/base.py` says. Members are plain
deterministic models, built through the registry.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.special import expit

from .base import Prediction, logit_of_mean


def combine(preds: Sequence[Prediction]) -> Prediction:
    """Ensemble of member predictions: p-bar = mean of sigmoid(logits), variance with ddof 0."""
    if not preds:
        raise ValueError("an ensemble needs at least one member")
    ids = preds[0].ids
    shape = preds[0].logits.shape
    s = np.zeros(shape, dtype=np.float64)
    s2 = np.zeros(shape, dtype=np.float64)
    for p in preds:
        if p.ids != ids or p.logits.shape != shape:
            raise ValueError("members must share image IDs and shape")
        pk = expit(p.logits.astype(np.float64))
        s += pk
        s2 += pk * pk
    m = len(preds)
    mean = s / m
    var = np.maximum(s2 / m - mean * mean, 0.0)
    return Prediction(ids=list(ids), logits=logit_of_mean(mean), variance=var.astype(np.float32),
                      extra={"n_members": m})


class EnsemblePredictor:
    """`ckpts`: one checkpoint per member. Each member is a deterministic predictor from the registry."""

    def __init__(self, ckpts: Sequence[Any], cfg: Any):
        from . import get_predictor  # lazy: avoids a cycle with the registry module

        if not ckpts:
            raise ValueError("an ensemble needs at least one member")
        self.members = [get_predictor("deterministic", ckpt=c, cfg=cfg) for c in ckpts]

    def predict(self, loader: Any, device: Any) -> Prediction:
        return combine([m.predict(loader, device) for m in self.members])
