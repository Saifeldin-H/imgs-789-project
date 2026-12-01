import numpy as np
import pytest

from uncertainty_seg.predictors import REGISTRY, get_predictor, ensemble as ens
from uncertainty_seg.predictors.base import Prediction, logit_of_mean


class _Stub:
    def __init__(self, ckpt, cfg=None):
        self.logits = np.load(ckpt)

    def predict(self, loader, device):
        return Prediction(["a", "b"], self.logits.copy())


def _patch(monkeypatch):
    import uncertainty_seg.predictors as pkg

    real = pkg.get_predictor
    monkeypatch.setattr(pkg, "get_predictor", lambda name, **kw: _Stub(**kw) if name == "deterministic"
                        else real(name, **kw))


def test_two_equal_members_variance_zero_and_member_mean(tmp_path, monkeypatch):
    _patch(monkeypatch)
    z = np.random.default_rng(0).normal(0, 3, (2, 16, 16)).astype(np.float32)
    np.save(tmp_path / "m.npy", z)
    pred = get_predictor("ensemble", ckpts=[tmp_path / "m.npy"] * 2, cfg={}).predict(None, None)
    assert REGISTRY["ensemble"].endswith("EnsemblePredictor")
    assert np.all(pred.variance == 0)
    p = 1 / (1 + np.exp(-z.astype(np.float64)))
    assert np.allclose(pred.logits, logit_of_mean(p), atol=1e-5)
    assert pred.logits.dtype == np.float32 and pred.variance.dtype == np.float32


def test_mean_probability_and_variance_of_unequal_members():
    a = Prediction(["a"], np.full((1, 4, 4), 0.0, np.float32))     # p = 0.5
    b = Prediction(["a"], np.full((1, 4, 4), np.log(3), np.float32))  # p = 0.75
    out = ens.combine([a, b])
    assert np.allclose(1 / (1 + np.exp(-out.logits.astype(np.float64))), 0.625, atol=1e-6)
    assert np.allclose(out.variance, 0.125 ** 2, atol=1e-7)  # population variance of {0.5, 0.75}
    assert out.extra["n_members"] == 2


def test_mismatched_members_raise():
    a = Prediction(["a"], np.zeros((1, 4, 4), np.float32))
    b = Prediction(["b"], np.zeros((1, 4, 4), np.float32))
    with pytest.raises(ValueError):
        ens.combine([a, b])
    with pytest.raises(ValueError):
        ens.EnsemblePredictor([], {})
