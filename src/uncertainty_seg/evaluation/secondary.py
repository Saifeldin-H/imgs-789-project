"""Secondary metrics (owner decision 2026-12-02). They change no hypothesis or decision rule.

(a) image-level Spearman rho between the image score and the loss 1 - Dice (Kutlu 2026 p.14 Table 8);
(b) pixel-level error-detection AUROC: pixel entropy as the score, label = the predicted pixel
    differs from the reference (Czolbe 2021 pp.7-8);
(c) accepted bad masks at a coverage: count and fraction of accepted images with IoU < 0.65
    (ISIC 2018 failure rule, Codella 2019 p.3 Section 2.1; IoU = 0.65 is not bad).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .overlap import FAILURE_IOU
from .selective import accept_order, coverage_index


def spearman_score_loss(scores, losses) -> float:
    return float(spearmanr(np.asarray(scores, float), np.asarray(losses, float)).statistic)


def auroc(scores, labels) -> float:
    """Mann-Whitney AUROC; ties count 0.5. NaN if one class is absent."""
    s = np.asarray(scores, np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pixel_error_auroc(entropy, pred, ref) -> float:
    """AUROC of pixel entropy for the pixels where pred != ref (pool pixels before the call
    to get a dataset value)."""
    err = np.asarray(pred).astype(bool) != np.asarray(ref).astype(bool)
    return auroc(entropy, err)


def accepted_bad_masks(scores, ious, ids, c_percent: int) -> dict:
    """Among the k = ceil(c N / 100) accepted images, the count and fraction with IoU < 0.65."""
    ious = np.asarray(ious, np.float64)
    k = coverage_index(c_percent, len(ious))
    accepted = accept_order(scores, ids)[:k]
    count = int((ious[accepted] < FAILURE_IOU).sum())
    return {"k": k, "count": count, "fraction": count / k}
