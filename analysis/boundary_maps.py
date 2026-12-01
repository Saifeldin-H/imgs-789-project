"""Boundary maps for val images (contract A0). Stream A fills the body."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_boundary_maps(logits: np.ndarray, variance: np.ndarray | None, refs: np.ndarray,
                       ids: list[str], dice: np.ndarray, out_stem: str | Path,
                       picks: tuple[str, ...] = ("best", "median", "worst")) -> None:
    """Entropy (and variance) maps with predicted and reference contours. Val images only."""
    raise NotImplementedError("stream A")
