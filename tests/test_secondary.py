import numpy as np
import pytest

from uncertainty_seg.evaluation.secondary import (accepted_bad_masks, auroc, pixel_error_auroc,
                                                  spearman_score_loss)


def test_spearman():
    assert spearman_score_loss([1, 2, 3, 4], [0.1, 0.2, 0.5, 0.9]) == pytest.approx(1.0)
    assert spearman_score_loss([4, 3, 2, 1], [0.1, 0.2, 0.5, 0.9]) == pytest.approx(-1.0)


def test_auroc_hand_case_with_ties():
    assert auroc([0.1, 0.2, 0.2, 0.4], [0, 0, 1, 1]) == pytest.approx(3.5 / 4)
    assert np.isnan(auroc([0.1, 0.2], [0, 0]))


def test_pixel_error_auroc_perfect():
    pred = np.array([[1, 1], [0, 0]]); ref = np.array([[1, 0], [0, 1]])
    ent = np.array([[0.1, 0.6], [0.2, 0.5]])   # errors at (0,1) and (1,1) have the highest entropy
    assert pixel_error_auroc(ent, pred, ref) == pytest.approx(1.0)


def test_accepted_bad_masks_threshold_and_order():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    ious = [0.9, 0.65, 0.64, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1]
    ids = [f"i{k}" for k in range(10)]
    r = accepted_bad_masks(scores, ious, ids, 80)
    assert r == {"k": 8, "count": 1, "fraction": 1 / 8}   # 0.65 is not bad; 0.64 is bad
    assert accepted_bad_masks(scores, ious, ids, 100)["count"] == 2
