"""Prediction record, Predictor protocol and file format (contract A0)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

P_CLIP = 1e-7


@dataclass
class Prediction:
    """Predictions of one method on one split.

    `logits` is logit(p-bar) with shape (N, 256, 256), float32. For a stochastic method,
    p-bar is the mean probability. `variance` is the variance of the probability or None.
    """

    ids: list[str]
    logits: np.ndarray
    variance: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.logits.ndim != 3 or len(self.ids) != self.logits.shape[0]:
            raise ValueError("logits must have shape (N, H, W) with N = len(ids)")
        if self.variance is not None and self.variance.shape != self.logits.shape:
            raise ValueError("variance must have the shape of logits")


class Predictor(Protocol):
    def predict(self, loader: Any, device: Any) -> Prediction: ...


def logit_of_mean(p_bar: np.ndarray) -> np.ndarray:
    """logit(p-bar) in float64 with p-bar clipped to [1e-7, 1 - 1e-7]; return float32."""
    p = np.clip(np.asarray(p_bar, dtype=np.float64), P_CLIP, 1.0 - P_CLIP)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _paths(out_dir: str | Path, split: str) -> tuple[Path, Path, Path]:
    d = Path(out_dir)
    return d / f"logits_{split}.npy", d / f"var_{split}.npy", d / f"ids_{split}.txt"


def save_prediction(pred: Prediction, out_dir: str | Path, split: str) -> None:
    """Write logits_<split>.npy (float32), var_<split>.npy (float16, if any), ids_<split>.txt."""
    lp, vp, ip = _paths(out_dir, split)
    lp.parent.mkdir(parents=True, exist_ok=True)
    np.save(lp, np.asarray(pred.logits, dtype=np.float32))
    if pred.variance is not None:
        np.save(vp, np.asarray(pred.variance, dtype=np.float16))
    elif vp.exists():
        vp.unlink()  # no stale variance from an earlier run
    ip.write_text("".join(f"{i}\n" for i in pred.ids), encoding="utf-8")


def load_prediction(out_dir: str | Path, split: str) -> Prediction:
    lp, vp, ip = _paths(out_dir, split)
    ids = ip.read_text(encoding="utf-8").split()
    variance = np.load(vp) if vp.exists() else None
    return Prediction(ids=ids, logits=np.load(lp), variance=variance)
