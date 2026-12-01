import numpy as np

from uncertainty_seg.calibration.temperature import apply_temperature, fit_temperature, nll_at


def _data(tau, n=4, size=64, seed=0):
    rng = np.random.default_rng(seed)
    z_true = rng.normal(0, 2.0, (n, size, size))
    p = 1 / (1 + np.exp(-z_true))
    refs = (rng.random(p.shape) < p).astype(np.uint8)  # labels are calibrated at tau = 1 for z_true
    return (z_true * tau).astype(np.float32), refs      # logits too sharp by the factor tau


def test_fit_recovers_known_tau():
    logits, refs = _data(2.0)
    assert abs(fit_temperature(logits, refs) - 2.0) < 0.05


def test_fit_lowers_nll_and_tau_below_one_for_underconfident():
    logits, refs = _data(0.5)
    tau = fit_temperature(logits, refs)
    assert abs(tau - 0.5) < 0.05
    assert nll_at(logits, refs, tau) < nll_at(logits, refs, 1.0)


def test_apply_temperature_keeps_masks():
    logits, _ = _data(3.0)
    for tau in (0.3, 1.0, 2.7):
        assert np.array_equal(apply_temperature(logits, tau) > 0, logits > 0)
    assert apply_temperature(logits, 2.0).dtype == np.float32
