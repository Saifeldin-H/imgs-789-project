import numpy as np
import pytest

from uncertainty_seg.evaluation.selective import (aurc, coverage_index, oracle_curve, random_expected,
                                                  risk_at_coverage, risk_coverage)

IDS = ["a", "b", "c", "d"]
S = [0.1, 0.4, 0.2, 0.3]
L = [0.0, 1.0, 0.2, 0.5]


def test_risk_coverage_hand_case():
    cov, risk = risk_coverage(S, L, IDS)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk == pytest.approx([0.0, 0.1, 0.7 / 3, 0.425])
    assert aurc(S, L, IDS) == pytest.approx((0.0 + 0.1 + 0.7 / 3 + 0.425) / 4)
    assert aurc(S, L, IDS) == pytest.approx(0.189583333)
    assert risk_at_coverage(S, L, IDS, 50) == pytest.approx(0.1)


def test_ties_by_image_id():
    _, r1 = risk_coverage([0.5, 0.5], [1.0, 0.0], ["b", "a"])
    assert r1.tolist() == [0.0, 0.5]   # "a" (loss 0) first


def test_random_expected_equals_mean_and_monte_carlo():
    rng = np.random.default_rng(0)
    losses = rng.random(50)
    ids = [f"i{k:02d}" for k in range(50)]
    mc = np.mean([aurc(rng.permutation(50), losses, ids) for _ in range(20000)])
    assert random_expected(losses) == pytest.approx(losses.mean())
    assert abs(mc - losses.mean()) < 0.002
    assert aurc(losses, losses, ids) == pytest.approx(oracle_curve(losses, ids)[1].mean())


def test_coverage_index_integer_form():
    assert coverage_index(80, 547) == 438
    assert coverage_index(90, 547) == 493
    assert coverage_index(90, 10) == 9
    assert coverage_index(70, 10) == 7
    assert coverage_index(100, 547) == 547
    import math
    # The float form can be wrong: 0.07 * 100 == 7.000000000000001, so ceil gives 8.
    # (The plan's example 0.7 * 10 is exactly 7.0 in IEEE 754 doubles.)
    assert math.ceil(0.07 * 100) == 8
    assert coverage_index(7, 100) == 7
    with pytest.raises(TypeError):
        coverage_index(0.8, 547)
