"""Pixel calibration metrics (D5 option A, Guo 2017 convention, M = 15)."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def pixel_nll(probs, labels) -> float:
    p = np.clip(np.asarray(probs, np.float64), EPS, 1 - EPS)
    y = np.asarray(labels).astype(bool)
    return float(-np.mean(np.where(y, np.log(p), np.log1p(-p))))


def brier(probs, labels) -> float:
    p = np.asarray(probs, np.float64)
    return float(np.mean((p - np.asarray(labels, np.float64)) ** 2))


def reliability_bins(probs, labels, n_bins: int = 15) -> dict:
    """Bins of confidence max(p, 1-p) on [0, 1]; bin m holds ((m-1)/M, m/M]."""
    p = np.asarray(probs, np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    conf = np.maximum(p, 1 - p)
    correct = (p > 0.5) == y
    idx = np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"count": count, "acc": acc_sum / count, "conf": conf_sum / count}


def ece(probs, labels, n_bins: int = 15) -> float:
    b = reliability_bins(probs, labels, n_bins)
    n = b["count"].sum()
    nz = b["count"] > 0
    return float(np.sum(b["count"][nz] / n * np.abs(b["acc"][nz] - b["conf"][nz])))
