import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from uncertainty_seg.config import load_config
from uncertainty_seg.evaluation.calibration import pixel_nll
from uncertainty_seg.models.mc_dropout import (add_mc_dropout, build_model, dropout_modules, enable_mc_dropout,
                                               load_model)
from uncertainty_seg.predictors import get_predictor
from uncertainty_seg.predictors.base import P_CLIP
from uncertainty_seg.predictors.mc_dropout import MCDropoutPredictor

CFG = load_config("configs/02-mc-dropout-vs-baseline.yaml")


def _model(p):
    torch.manual_seed(0)
    return build_model(CFG, encoder_weights=None, dropout_p=p)


def _bn_means(m):
    return [b.running_mean.clone() for b in m.modules() if isinstance(b, nn.BatchNorm2d)]


def test_six_dropout_modules_and_same_state_dict_keys():
    m = _model(0.3)
    assert len(dropout_modules(m)) == 6  # bottleneck + 5 decoder blocks
    plain = build_model(CFG, encoder_weights=None)
    assert list(m.state_dict()) == list(plain.state_dict())
    with pytest.raises(ValueError):
        add_mc_dropout(m, 0.3)


def test_two_passes_differ_and_bn_running_mean_unchanged():
    m = enable_mc_dropout(_model(0.5))
    before = _bn_means(m)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        a, b = m(x), m(x)
    assert not torch.allclose(a, b)
    assert all(torch.equal(u, v) for u, v in zip(before, _bn_means(m)))
    assert not m.encoder.training and all(d.training for d in dropout_modules(m))


def test_p_zero_gives_equal_passes():
    m = enable_mc_dropout(_model(0.0))
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_eval_mode_is_deterministic():
    m = _model(0.5).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_load_model_uses_dropout_p_of_checkpoint(tmp_path):
    m = _model(0.4)
    torch.save({"state_dict": m.state_dict(), "dropout_p": 0.4}, tmp_path / "c.pt")
    cfg = {**CFG, "model": {k: v for k, v in CFG["model"].items() if k != "dropout_p"}}
    loaded = load_model(tmp_path / "c.pt", cfg)
    assert len(dropout_modules(loaded)) == 6 and dropout_modules(loaded)[0].p == 0.4


def _loader(n=5, bs=2):
    g = torch.Generator().manual_seed(1)
    xs = torch.randn(n, 3, 64, 64, generator=g)
    ys = (torch.rand(n, 1, 64, 64, generator=g) > 0.5).float()
    data = [(xs[i], ys[i], f"i{i}") for i in range(n)]
    return DataLoader(data, batch_size=bs, shuffle=False)


def test_predictor_streamed_mean_and_variance_match_stored_passes():
    T = 6
    pr = MCDropoutPredictor(cfg=CFG, T=T, model=_model(0.5), seed=3)
    pred = pr.predict(_loader(), "cpu")
    assert pred.ids == [f"i{i}" for i in range(5)] and pred.logits.shape == (5, 64, 64)
    assert pred.logits.dtype == np.float32 and pred.variance.shape == (5, 64, 64)
    # manual: same seed, same call order, all passes stored
    m = enable_mc_dropout(_model(0.5))
    torch.manual_seed(3)
    means, vars_ = [], []
    with torch.no_grad():
        for x, _, _ in _loader():
            ps = torch.stack([torch.sigmoid(m(x))[:, 0] for _ in range(T)]).double()
            means.append(ps.mean(0).numpy()); vars_.append(ps.var(0, unbiased=False).numpy())
    p_hat = 1 / (1 + np.exp(-pred.logits.astype(np.float64)))  # compare in probability space (logit blows up near 0 and 1)
    assert np.allclose(p_hat, np.clip(np.concatenate(means), P_CLIP, 1 - P_CLIP), atol=2e-6)
    assert np.allclose(pred.variance, np.concatenate(vars_), atol=1e-5)
    assert pred.variance.min() >= 0 and pred.variance.max() > 0


def test_predictor_is_repeatable_and_registry_builds_it():
    a = get_predictor("mc_dropout", cfg=CFG, T=3, model=_model(0.5), seed=1).predict(_loader(), "cpu")
    b = MCDropoutPredictor(cfg=CFG, T=3, model=_model(0.5), seed=1).predict(_loader(), "cpu")
    assert np.array_equal(a.logits, b.logits)


def test_predictor_refuses_a_model_without_dropout():
    with pytest.raises(ValueError):
        MCDropoutPredictor(cfg=CFG, T=2, model=build_model(CFG, encoder_weights=None)).predict(_loader(), "cpu")


class _Stub(nn.Module):
    """Pass t of every batch returns a fixed random logit map; a Dropout child makes it a valid MC model."""

    def __init__(self, tmax, hw=8):
        super().__init__()
        self.drop = nn.Dropout(0.5)
        self.table = torch.randn(tmax, 6, 1, hw, hw, generator=torch.Generator().manual_seed(7)) * 2
        self.t = 0
        self.start = 0

    def forward(self, x):
        out = self.table[self.t % len(self.table), self.start:self.start + x.shape[0]]
        self.t += 1
        return out


def test_prefix_nll_equals_nll_of_each_prefix_mean():
    tmax, n = 20, 6
    stub = _Stub(tmax)
    refs = (np.random.default_rng(0).random((n, 8, 8)) > 0.5).astype(np.uint8)
    data = [(torch.zeros(3, 8, 8), torch.zeros(1, 8, 8), f"i{i}") for i in range(n)]
    pr = MCDropoutPredictor(cfg=CFG, T=tmax, model=stub)
    got = pr.prefix_nll(DataLoader(data, batch_size=n), refs, [1, 2, 5, 10, 20], "cpu")  # one batch
    probs = torch.sigmoid(stub.table[:, :, 0]).numpy().astype(np.float64)
    for T, v in got.items():
        mean = np.clip(probs[:T].mean(0), P_CLIP, 1 - P_CLIP)
        assert v == pytest.approx(pixel_nll(mean, refs), rel=1e-4)
