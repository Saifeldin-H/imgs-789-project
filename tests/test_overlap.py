import itertools

import numpy as np
import pytest

from uncertainty_seg.evaluation.overlap import dice, hd95, iou, is_failure


def test_dice_iou_hand_values():
    a = np.zeros((4, 4), bool); a[:2, :2] = True          # 4 px
    b = np.zeros((4, 4), bool); b[:2, :3] = True          # 6 px, overlap 4
    assert dice(a, b) == pytest.approx(8 / 10)
    assert iou(a, b) == pytest.approx(4 / 6)
    e = np.zeros((4, 4), bool)
    assert dice(e, e) == 1.0 and iou(e, e) == 1.0
    assert dice(e, b) == 0.0 and iou(e, b) == 0.0
    assert is_failure(0.64) and not is_failure(0.65)


def _brute_hd95(p, r):
    from scipy import ndimage
    def bnd(m):
        return np.argwhere(m & ~ndimage.binary_erosion(m, np.ones((3, 3), bool)))
    bp, br = bnd(p), bnd(r)
    d = np.sqrt(((bp[:, None, :] - br[None, :, :]) ** 2).sum(-1))
    return np.percentile(np.concatenate([d.min(1), d.min(0)]), 95)


def test_hd95_cases():
    a = np.zeros((32, 32), bool); a[8:20, 8:20] = True
    assert hd95(a, a) == 0.0
    b = np.zeros((32, 32), bool); b[8:20, 11:23] = True   # 3 px shift
    assert hd95(a, b) == pytest.approx(_brute_hd95(a, b))
    assert hd95(a, b) == pytest.approx(3.0)               # every far edge pixel is 3 px away
    p1 = np.zeros((16, 16), bool); p1[5, 5] = True
    p2 = np.zeros((16, 16), bool); p2[5, 8] = True
    assert hd95(p1, p2) == 3.0
    e = np.zeros((32, 32), bool)
    assert hd95(a, e) == 362.0 and hd95(e, a) == 362.0
    assert hd95(e, e) == 0.0                               # D2 option A
