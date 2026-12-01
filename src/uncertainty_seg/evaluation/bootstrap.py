"""Paired percentile bootstrap over images (design S7, plan part 4.5)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def paired_bootstrap(stat_fn: Callable[[np.ndarray], float], n_items: int,
                     n_resamples: int = 10000, seed: int = 42,
                     groups: Sequence | None = None) -> dict:
    """Resample item indices with replacement and apply `stat_fn(indices)`.

    If `groups` is given (one label per item), resample whole groups and use all
    items of each drawn group. Return the point value (all items), the resampled
    values and the 2.5 % and 97.5 % percentiles.
    """
    rng = np.random.default_rng(seed)
    point = float(stat_fn(np.arange(n_items)))
    values = np.empty(n_resamples, dtype=np.float64)
    if groups is None:
        for b in range(n_resamples):
            values[b] = stat_fn(rng.integers(0, n_items, n_items))
    else:
        labels = np.asarray(groups)
        uniq, inv = np.unique(labels, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        for b in range(n_resamples):
            drawn = rng.integers(0, len(uniq), len(uniq))
            values[b] = stat_fn(np.concatenate([members[g] for g in drawn]))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"point": point, "samples": values, "lo": float(lo), "hi": float(hi)}
