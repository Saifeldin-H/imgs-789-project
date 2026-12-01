"""Image scores from pixel entropy (plan part 4.2). No function takes a reference mask."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .entropy import pixel_entropy


def disk(radius: int) -> np.ndarray:
    r = np.arange(-radius, radius + 1)
    return (r[:, None] ** 2 + r[None, :] ** 2) <= radius * radius


def band_mask(pred: np.ndarray, radius: int = 5) -> np.ndarray:
    """Pixels within `radius` px of the boundary of the predicted mask.

    Only the real lesion border counts: the image edge is not a boundary (owner decision
    2026-12-02), so the erosion treats pixels outside the image as foreground (border_value=1).
    """
    p = pred.astype(bool)
    d = disk(radius)
    return ndimage.binary_dilation(p, d) & ~ndimage.binary_erosion(p, d, border_value=1)


def image_scores(logits: np.ndarray, band_px: int = 5) -> dict[str, float]:
    """Scores (a)-(d) for one image. Higher score = less confidence."""
    h = pixel_entropy(logits)
    pred = np.asarray(logits) > 0.0  # p > 0.5
    mean_all = float(h.mean())
    fg = float(h[pred].mean()) if pred.any() else mean_all
    band = band_mask(pred, band_px) if pred.any() else np.zeros_like(pred)
    band_score = float(h[band].mean()) if band.any() else mean_all
    return {"score_mean": mean_all, "score_fg": fg, "score_band": band_score,
            "score_p95": float(np.percentile(h, 95))}


def map_scores(pixel_map: np.ndarray, pred: np.ndarray, band_px: int = 5, prefix: str = "var") -> dict[str, float]:
    """Scores (a)-(d) of a pixel map (for example variance), with the rules of `image_scores`.
    `pred` is the predicted mask. Keys: <prefix>_mean, <prefix>_fg, <prefix>_band, <prefix>_p95."""
    m = np.asarray(pixel_map, dtype=np.float64)
    p = np.asarray(pred).astype(bool)
    mean_all = float(m.mean())
    fg = float(m[p].mean()) if p.any() else mean_all
    band = band_mask(p, band_px) if p.any() else np.zeros_like(p)
    band_score = float(m[band].mean()) if band.any() else mean_all
    return {f"{prefix}_mean": mean_all, f"{prefix}_fg": fg, f"{prefix}_band": band_score,
            f"{prefix}_p95": float(np.percentile(m, 95))}
