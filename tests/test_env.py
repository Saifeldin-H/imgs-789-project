"""Environment smoke test (plan step 1): imports, MPS forward pass, locked interpreter."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_imports():
    import albumentations
    import huggingface_hub  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import PIL  # noqa: F401
    import scipy  # noqa: F401
    import segmentation_models_pytorch  # noqa: F401
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    import yaml  # noqa: F401

    assert albumentations.__version__.startswith("2.")


def test_interpreter_is_repo_venv_python_312():
    assert Path(sys.prefix).resolve() == (REPO / ".venv").resolve()
    assert sys.version_info[:2] == (3, 12)


def test_unet_forward_on_mps():
    import segmentation_models_pytorch as smp
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    model = smp.Unet("resnet34", encoder_weights=None, classes=1).to("mps").eval()
    x = torch.zeros(2, 3, 256, 256, dtype=torch.float32, device="mps")
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (2, 1, 256, 256)
    assert y.dtype == torch.float32
