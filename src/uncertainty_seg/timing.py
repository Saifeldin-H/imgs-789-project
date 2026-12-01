"""Inference timing (experiment 05): median ms per image and peak accelerator memory."""
from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import torch


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _mem_mb(device: torch.device) -> float | None:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


def time_inference(fn: Callable[[torch.Tensor], Any], batch_size: int, warmup: int = 10,
                   n_batches: int = 20, device: str | torch.device = "cpu",
                   batch: torch.Tensor | None = None, image_size: int = 256) -> dict[str, Any]:
    """Call `fn(batch)` `warmup` times, then `n_batches` times; time each call between syncs.

    `batch` is a (batch_size, 3, H, W) tensor of val images; random data if None.
    Return median ms per image, the number of timed batches and the peak memory in MB
    (MPS driver memory; None on CPU).
    """
    dev = torch.device(device)
    if batch is None:
        batch = torch.randn(batch_size, 3, image_size, image_size)
    batch = batch.to(dev)
    if batch.shape[0] != batch_size:
        raise ValueError("batch size does not match the batch tensor")
    for _ in range(warmup):
        fn(batch)
    _sync(dev)
    times, peak = [], 0.0
    for _ in range(n_batches):
        _sync(dev)
        t0 = time.perf_counter()
        fn(batch)
        _sync(dev)
        times.append((time.perf_counter() - t0) * 1000.0 / batch_size)
        m = _mem_mb(dev)
        peak = max(peak, m or 0.0)
    return {"median_ms_per_image": statistics.median(times), "n_batches": n_batches,
            "batch_size": batch_size, "peak_mem_mb": peak if dev.type == "mps" else None}
