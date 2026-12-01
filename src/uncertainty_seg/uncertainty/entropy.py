"""Pixel entropy in nats from logits (plan part 4.1)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def pixel_entropy(logits) -> np.ndarray:
    """H = p * softplus(-z) + (1 - p) * softplus(z). Stable, no clipping. Range [0, ln 2]."""
    z = np.asarray(logits, dtype=np.float64)
    return expit(z) * np.logaddexp(0.0, -z) + expit(-z) * np.logaddexp(0.0, z)
