"""MC dropout predictor: T stochastic passes, streamed mean and variance of probabilities."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from ..models.mc_dropout import dropout_modules, enable_mc_dropout, load_model
from .base import P_CLIP, Prediction, logit_of_mean


class MCDropoutPredictor:
    def __init__(self, ckpt: Any = None, cfg: Any = None, T: int = 20, model: Any = None, seed: int = 0):
        """Use `model` when given, else load `ckpt` with `build_model(cfg)`.
        `seed` makes the dropout masks of one `predict` call repeatable."""
        if model is None and (ckpt is None or cfg is None):
            raise ValueError("give a model, or a ckpt and a cfg")
        if T < 1:
            raise ValueError("T must be at least 1")
        self.ckpt, self.cfg, self.T, self.model, self.seed = ckpt, cfg, int(T), model, seed

    def _model(self, device: Any) -> torch.nn.Module:
        if self.model is None:
            self.model = load_model(self.ckpt, self.cfg, "cpu")
        if not dropout_modules(self.model):
            raise ValueError("the model has no dropout modules; MC dropout needs dropout_p in the config or checkpoint")
        return enable_mc_dropout(self.model.to(device))

    def _passes(self, model: torch.nn.Module, x: torch.Tensor, T: int):
        """Yield the probability map of each of T passes, shape (B, H, W)."""
        for _ in range(T):
            yield torch.sigmoid(model(x))[:, 0]

    @torch.no_grad()
    def predict(self, loader: Any, device: Any) -> Prediction:
        device = torch.device(device)
        model = self._model(device)
        torch.manual_seed(self.seed)
        ids: list[str] = []
        means, variances = [], []
        for x, _y, batch_ids in loader:
            x = x.to(device)
            mean = torch.zeros(x.shape[0], *x.shape[2:], device=device, dtype=torch.float32)
            m2 = torch.zeros_like(mean)
            for t, p in enumerate(self._passes(model, x, self.T), start=1):  # Welford: no store of passes
                delta = p - mean
                mean += delta / t
                m2 += delta * (p - mean)
            means.append(mean.cpu().numpy())
            variances.append((m2 / self.T).clamp(min=0).cpu().numpy())  # population variance
            ids.extend(batch_ids)
        return Prediction(ids=ids, logits=logit_of_mean(np.concatenate(means)),
                          variance=np.concatenate(variances).astype(np.float32),
                          extra={"T": self.T, "seed": self.seed})

    @torch.no_grad()
    def prefix_nll(self, loader: Any, refs: np.ndarray, T_grid: Sequence[int], device: Any) -> dict[int, float]:
        """Pixel NLL of the mean of the first T passes, for each T in `T_grid` (val only).
        `refs` is (N, H, W) in {0, 1}, in loader order. Passes are not stored."""
        device = torch.device(device)
        model = self._model(device)
        torch.manual_seed(self.seed)
        grid = sorted(set(int(t) for t in T_grid))
        total = {t: 0.0 for t in grid}
        n_pix, start = 0, 0
        for x, _y, batch_ids in loader:
            x = x.to(device)
            b = x.shape[0]
            y = torch.from_numpy(np.asarray(refs[start:start + b])).to(device).bool()
            start += b
            s = torch.zeros(y.shape, device=device, dtype=torch.float32)  # MPS has no float64
            for t, p in enumerate(self._passes(model, x, grid[-1]), start=1):
                s += p
                if t in total:
                    pm = (s / t).clamp(P_CLIP, 1 - P_CLIP)
                    nll = -torch.where(y, pm.log(), torch.log1p(-pm))
                    total[t] += float(nll.sum(dim=(1, 2)).cpu().double().sum())
            n_pix += y.numel()
        if start != len(refs):
            raise ValueError("refs and loader have different lengths")
        return {t: total[t] / n_pix for t in grid}
