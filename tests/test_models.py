import os

import pytest
import torch

from uncertainty_seg.config import load_config
from uncertainty_seg.models.losses import DiceBCELoss, build_optimizer
from uncertainty_seg.models.unet import build_unet, encoder_weights_file

CFG = load_config("configs/01-baseline-confidence.yaml")


def test_unet_shape_no_dropout_param_count():
    m = build_unet(CFG, encoder_weights=None).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 256, 256)).shape == (2, 1, 256, 256)
    assert not any(isinstance(x, torch.nn.Dropout) for x in m.modules())
    n = sum(p.numel() for p in m.parameters())
    print(f"parameters: {n}")
    assert 24.0e6 <= n <= 25.0e6
    opt = build_optimizer(m.parameters(), CFG)
    assert isinstance(opt, torch.optim.Adam)
    assert opt.defaults["lr"] == 1e-4 and opt.defaults["weight_decay"] == 1e-4


def test_loss_perfect_and_inverted():
    y = torch.zeros(2, 1, 32, 32); y[:, :, 8:24, 8:24] = 1
    loss = DiceBCELoss()
    assert loss(torch.where(y > 0, 20.0, -20.0), y) < 0.01
    assert loss(torch.where(y > 0, -20.0, 20.0), y) > 0.9


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="network")
def test_imagenet_weights_file():
    build_unet(CFG)
    p = encoder_weights_file()
    assert p is not None and p.exists() and p.stat().st_size > 80e6
