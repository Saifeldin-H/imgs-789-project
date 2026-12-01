import inspect
import math

import numpy as np
import pytest
from scipy import ndimage

from uncertainty_seg.uncertainty.entropy import pixel_entropy
from uncertainty_seg.uncertainty.image_scores import band_mask, image_scores


def test_entropy_values():
    assert pixel_entropy(0.0) == pytest.approx(math.log(2), abs=1e-6)
    for z in (40.0, -40.0):
        h = pixel_entropy(z)
        assert np.isfinite(h) and h < 1e-15
    z = np.linspace(-10, 10, 101)
    assert np.allclose(pixel_entropy(z), pixel_entropy(-z))
    p = 1 / (1 + np.exp(-z))
    assert np.allclose(pixel_entropy(z), -p * np.log(p) - (1 - p) * np.log(1 - p))


def test_fallbacks_and_p95():
    z = np.random.default_rng(0).normal(-5, 1, (64, 64))
    z = np.minimum(z, -0.1)   # all negative: empty prediction
    s = image_scores(z)
    assert s["score_fg"] == s["score_mean"] == s["score_band"]
    assert s["score_p95"] == pytest.approx(np.percentile(pixel_entropy(z), 95))


def test_band_is_within_5px_of_boundary():
    yy, xx = np.mgrid[:256, :256]
    pred = (yy - 128) ** 2 + (xx - 128) ** 2 <= 40 ** 2
    band = band_mask(pred, 5)
    edge = pred & ~ndimage.binary_erosion(pred)
    dist = ndimage.distance_transform_edt(~edge)
    assert band.any()
    assert dist[band].max() <= 5.0 + 1.0  # boundary pixels lie on the mask edge; allow the 1 px edge width
    assert not band[128, 128] and not band[0, 0]


def test_no_reference_mask_argument():
    for fn in (image_scores, band_mask, pixel_entropy):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"ref", "reference", "gt", "target", "label", "labels", "mask"}
