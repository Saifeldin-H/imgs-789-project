import torch

from uncertainty_seg.timing import time_inference


def test_positive_median_on_cpu():
    net = torch.nn.Conv2d(3, 1, 3, padding=1)

    def fn(x):
        with torch.no_grad():
            return net(x)

    r = time_inference(fn, batch_size=2, warmup=1, n_batches=3, device="cpu", image_size=16)
    assert r["median_ms_per_image"] > 0 and r["n_batches"] == 3 and r["peak_mem_mb"] is None


def test_warmup_calls_are_not_timed():
    calls = []
    time_inference(lambda x: calls.append(1), batch_size=1, warmup=4, n_batches=2, device="cpu", image_size=8)
    assert len(calls) == 6
