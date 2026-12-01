"""Test-time image corruptions for experiment 06 (design S5).

All formulas work on a float image in [0, 1] with shape (H, W, 3) and clip the result
to [0, 1]. The random numbers depend only on (image ID, type, severity), so every
machine makes identical pixels. Python `hash` is never used.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from .dataset import IMAGENET_MEAN, IMAGENET_STD, IsicDataset

# Values of configs/_base.yaml `corruptions.types` (a test compares them with the file).
PARAMS: dict[str, tuple[str, tuple[float, ...]]] = {
    "gaussian_noise": ("sigma", (0.08, 0.12, 0.18, 0.26, 0.38)),
    "gaussian_blur": ("sigma_px", (1, 2, 3, 4, 6)),
    "contrast": ("c", (0.4, 0.3, 0.2, 0.1, 0.05)),
    "illumination_gradient": ("a", (0.1, 0.2, 0.3, 0.4, 0.5)),
}
CORRUPTION_TYPES = tuple(PARAMS)


def corruption_seed(image_id: str, ctype: str, severity: int) -> int:
    """First 8 bytes of sha256("<image_id>|<ctype>|<severity>") as a big-endian integer."""
    digest = hashlib.sha256(f"{image_id}|{ctype}|{severity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _level(ctype: str, severity: int) -> float:
    if ctype not in PARAMS:
        raise ValueError(f"unknown corruption type {ctype!r}; known: {list(PARAMS)}")
    values = PARAMS[ctype][1]
    if not 1 <= severity <= len(values):
        raise ValueError(f"severity must be 1..{len(values)}, got {severity}")
    return float(values[severity - 1])


def corrupt(img01: np.ndarray, image_id: str, ctype: str, severity: int) -> np.ndarray:
    """Return a corrupted copy of `img01` (float, [0, 1], shape (H, W, 3)), clipped to [0, 1]."""
    level = _level(ctype, severity)
    x = np.asarray(img01, dtype=np.float32)
    rng = np.random.default_rng(corruption_seed(image_id, ctype, severity))
    if ctype == "gaussian_noise":
        out = x + rng.normal(0.0, level, x.shape).astype(np.float32)
    elif ctype == "gaussian_blur":
        out = ndimage.gaussian_filter(x, sigma=(level, level, 0.0), mode="reflect")
    elif ctype == "contrast":
        mean = x.mean(axis=(0, 1), keepdims=True)
        out = (x - mean) * np.float32(level) + mean
    else:  # illumination_gradient: x * (1 - a * g), g a linear ramp 0..1 in a seeded direction
        theta = rng.uniform(0.0, 2.0 * np.pi)
        h, w = x.shape[:2]
        yy, xx = np.mgrid[:h, :w].astype(np.float64)
        u = xx * np.cos(theta) + yy * np.sin(theta)
        span = u.max() - u.min()
        g = (u - u.min()) / span if span > 0 else np.zeros_like(u)
        out = x * (1.0 - level * g[..., None]).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class CorruptedTestDataset(Dataset):
    """Corrupt the images of a guarded dataset before ImageNet normalisation. Masks stay unchanged.

    Build the inner dataset with `guard.open_split`, which is the only path to test images.
    Return (image float32 [3,H,W], mask float32 [1,H,W], image_id) like `IsicDataset`.
    """

    def __init__(self, guarded_dataset: IsicDataset, ctype: str, severity: int):
        if not isinstance(guarded_dataset, IsicDataset):
            raise TypeError("pass the IsicDataset returned by guard.open_split")
        if guarded_dataset.transform is not None:
            raise ValueError("the inner dataset must have no transform")
        _level(ctype, severity)  # validate now
        self.ds = guarded_dataset
        self.ctype = ctype
        self.severity = severity
        self.ids = guarded_dataset.ids

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        img, mask = self.ds.load(i)
        x = corrupt(img.astype(np.float32) / 255.0, self.ids[i], self.ctype, self.severity)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        m = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), m, self.ids[i]
