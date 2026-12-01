"""Risk-coverage, AURC and references (plan part 4.4 and 4.5)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def accept_order(scores: Sequence[float], ids: Sequence[str]) -> np.ndarray:
    """Indices in acceptance order: increasing score, ties by image ID (string order)."""
    ids_arr = np.asarray(ids, dtype=str)
    id_rank = np.empty(len(ids_arr), dtype=np.int64)
    id_rank[np.argsort(ids_arr, kind="stable")] = np.arange(len(ids_arr))
    return np.lexsort((id_rank, np.asarray(scores, dtype=np.float64)))


def risk_coverage(scores, losses, ids) -> tuple[np.ndarray, np.ndarray]:
    """Return (coverage c_k = k/N, retained risk R_k) for k = 1..N."""
    losses = np.asarray(losses, dtype=np.float64)
    order = accept_order(scores, ids)
    n = len(losses)
    k = np.arange(1, n + 1)
    risk = np.cumsum(losses[order]) / k
    return k / n, risk


def aurc(scores, losses, ids) -> float:
    return float(risk_coverage(scores, losses, ids)[1].mean())


def coverage_index(c_percent: int, n: int) -> int:
    """k = ceil(c * n / 100) with integers only (D3)."""
    if not isinstance(c_percent, (int, np.integer)):
        raise TypeError("c_percent must be an integer percentage")
    return (c_percent * n + 99) // 100


def risk_at_coverage(scores, losses, ids, c_percent: int) -> float:
    _, risk = risk_coverage(scores, losses, ids)
    return float(risk[coverage_index(c_percent, len(risk)) - 1])


def random_expected(losses) -> float:
    """Expected AURC (and risk at every coverage) of a uniformly random order = mean loss."""
    return float(np.mean(losses))


def oracle_curve(losses, ids) -> tuple[np.ndarray, np.ndarray]:
    """Risk-coverage with the true loss as the score (evaluation only)."""
    return risk_coverage(losses, losses, ids)
