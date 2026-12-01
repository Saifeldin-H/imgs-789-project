import numpy as np
import pytest

from uncertainty_seg.evaluation.calibration import brier, ece, pixel_nll, reliability_bins


def test_perfect_and_hand_values():
    y = np.array([1, 0, 1, 0])
    assert ece(y.astype(float), y) == pytest.approx(0.0)
    assert brier(y.astype(float), y) == pytest.approx(0.0)
    p = np.array([0.8, 0.8, 0.8, 0.8])
    y = np.array([1, 1, 1, 0])          # conf 0.8, acc 0.75
    assert ece(p, y) == pytest.approx(0.05)
    assert brier(p, y) == pytest.approx((3 * 0.04 + 0.64) / 4)
    assert pixel_nll(p, y) == pytest.approx(-(3 * np.log(0.8) + np.log(0.2)) / 4)
    assert reliability_bins(p, y)["count"].sum() == 4
