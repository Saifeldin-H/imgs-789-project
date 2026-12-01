import numpy as np
import pytest

from uncertainty_seg.evaluation.bootstrap import paired_bootstrap


def test_zero_and_constant_shift_and_repeat():
    zero = np.zeros(30)
    r = paired_bootstrap(lambda idx: zero[idx].mean(), 30, n_resamples=500, seed=42)
    assert (r["lo"], r["hi"]) == (0.0, 0.0)
    shift = np.full(30, 0.1)
    r = paired_bootstrap(lambda idx: shift[idx].mean(), 30, n_resamples=500, seed=42)
    assert r["lo"] == pytest.approx(0.1) and r["hi"] == pytest.approx(0.1)
    x = np.random.default_rng(1).random(30)
    a = paired_bootstrap(lambda idx: x[idx].mean(), 30, n_resamples=500, seed=42)
    b = paired_bootstrap(lambda idx: x[idx].mean(), 30, n_resamples=500, seed=42)
    assert np.array_equal(a["samples"], b["samples"]) and a["point"] == pytest.approx(x.mean())


def test_groups_resample_whole_groups():
    x = np.array([1.0, 1.0, 5.0, 5.0])
    seen = set()
    def stat(idx):
        seen.add(len(idx))
        return x[idx].mean()
    paired_bootstrap(stat, 4, n_resamples=200, seed=0, groups=["g1", "g1", "g2", "g2"])
    assert seen == {4}   # two groups of two images: always 4 items
