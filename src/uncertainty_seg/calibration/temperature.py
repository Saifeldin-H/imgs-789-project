"""Temperature scaling (design S3): one tau per model, fit on clean val by pixel NLL with L-BFGS."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

CHUNK = 1 << 22  # pixels per chunk; keeps float64 temporaries small


def _nll_and_grad(log_tau: float, logits: np.ndarray, refs: np.ndarray) -> tuple[float, float]:
    """Mean pixel NLL of sigmoid(z / tau) and its derivative with respect to log tau."""
    z = logits.reshape(-1)
    y = refs.reshape(-1)
    inv = float(np.exp(-log_tau))
    total, grad = 0.0, 0.0
    for a in range(0, z.size, CHUNK):
        s = z[a:a + CHUNK].astype(np.float64) * inv
        t = y[a:a + CHUNK].astype(np.float64)
        total += float(np.sum(np.logaddexp(0.0, s) - t * s))
        grad += float(np.sum((expit(s) - t) * (-s)))
    return total / z.size, grad / z.size


def fit_temperature(logits: np.ndarray, refs: np.ndarray) -> float:
    """Return tau > 0 that minimises the pixel NLL of sigmoid(logits / tau). L-BFGS on log tau.

    `logits` and `refs` have the same shape; `refs` holds 0 and 1.
    """
    logits = np.asarray(logits)
    refs = np.asarray(refs)
    if logits.shape != refs.shape:
        raise ValueError("logits and refs must have the same shape")
    res = minimize(lambda v: _nll_and_grad(float(v[0]), logits, refs), x0=np.zeros(1), jac=True,
                   method="L-BFGS-B", bounds=[(-4.0, 4.0)])
    return float(np.exp(res.x[0]))


def apply_temperature(logits: np.ndarray, tau: float) -> np.ndarray:
    """Return logits / tau as float32. tau > 0, so the sign of every logit (the mask) stays."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    return (np.asarray(logits, dtype=np.float64) / tau).astype(np.float32)


def nll_at(logits: np.ndarray, refs: np.ndarray, tau: float) -> float:
    """Mean pixel NLL of sigmoid(logits / tau)."""
    return _nll_and_grad(float(np.log(tau)), np.asarray(logits), np.asarray(refs))[0]
