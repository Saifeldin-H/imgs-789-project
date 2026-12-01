"""Boundary maps for val images (contract A0). Val images only: the caller passes val data."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402

from uncertainty_seg.uncertainty.entropy import pixel_entropy  # noqa: E402


def pick_indices(dice: np.ndarray, picks: tuple[str, ...]) -> list[int]:
    """Index of the best, median and worst image by Dice (ties: lowest index)."""
    order = np.argsort(np.asarray(dice, dtype=float), kind="stable")
    where = {"worst": order[0], "median": order[(len(order) - 1) // 2], "best": order[-1]}
    return [int(where[p]) for p in picks]


def plot_boundary_maps(logits: np.ndarray, variance: np.ndarray | None, refs: np.ndarray,
                       ids: list[str], dice: np.ndarray, out_stem: str | Path,
                       picks: tuple[str, ...] = ("best", "median", "worst")) -> None:
    """Entropy (and variance) maps with predicted and reference contours. Val images only."""
    idx = pick_indices(dice, picks)
    ncol = 2 if variance is not None else 1
    fig, axes = plt.subplots(len(idx), ncol, figsize=(3.2 * ncol, 3.2 * len(idx)), squeeze=False)
    for r, (name, i) in enumerate(zip(picks, idx)):
        pred = logits[i] > 0
        maps = [("entropy (nats)", pixel_entropy(logits[i]), np.log(2.0))]
        if variance is not None:
            v = variance[i].astype(np.float64)
            maps.append(("variance", v, max(float(v.max()), 1e-12)))
        for c, (title, m, vmax) in enumerate(maps):
            ax = axes[r, c]
            ax.imshow(m, cmap="magma", vmin=0, vmax=vmax)
            if pred.any():
                ax.contour(pred.astype(float), levels=[0.5], colors="cyan", linewidths=1.0)
            if np.asarray(refs[i]).any():
                ax.contour((np.asarray(refs[i]) > 0).astype(float), levels=[0.5], colors="lime",
                           linewidths=1.0, linestyles="dashed")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name}: {ids[i]}\nDice {float(dice[i]):.3f}, {title}", fontsize=7)
    fig.text(0.5, 0.005, "cyan = predicted contour, green dashed = reference contour", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_name(stem.name + ".pdf"), metadata={"CreationDate": None, "Creator": None})
    fig.savefig(stem.with_name(stem.name + ".png"), dpi=200)
    plt.close(fig)
