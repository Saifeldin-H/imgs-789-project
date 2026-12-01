"""Per-image mask metrics (design S6, plan part 4.3 and 4.6, D2 option A)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

ONE_EMPTY_HD95_PX = 362.0   # 256 * sqrt(2), rounded (S6)
BOTH_EMPTY_HD95_PX = 0.0    # D2 option A
FAILURE_IOU = 0.65          # Codella 2019 p.3


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = pred.astype(bool), ref.astype(bool)
    s = p.sum() + r.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(p, r).sum() / s)


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = pred.astype(bool), ref.astype(bool)
    u = np.logical_or(p, r).sum()
    return 1.0 if u == 0 else float(np.logical_and(p, r).sum() / u)


def _boundary(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def hd95(pred: np.ndarray, ref: np.ndarray) -> float:
    """95th percentile of the pooled boundary distances in both directions (MedPy style), px."""
    p, r = pred.astype(bool), ref.astype(bool)
    if not p.any() and not r.any():
        return BOTH_EMPTY_HD95_PX
    if not p.any() or not r.any():
        return ONE_EMPTY_HD95_PX
    bp, br = _boundary(p), _boundary(r)
    d_to_r = ndimage.distance_transform_edt(~br)
    d_to_p = ndimage.distance_transform_edt(~bp)
    pooled = np.concatenate([d_to_r[bp], d_to_p[br]])
    return float(np.percentile(pooled, 95))


def is_failure(iou_value: float) -> bool:
    return iou_value < FAILURE_IOU
