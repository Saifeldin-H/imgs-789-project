import hashlib

import numpy as np
import pytest
import torch
from PIL import Image

from uncertainty_seg.config import load_config
from uncertainty_seg.data import corruptions as C
from uncertainty_seg.data.corruptions import CORRUPTION_TYPES, CorruptedTestDataset, corrupt, corruption_seed
from uncertainty_seg.data.dataset import IMAGENET_MEAN, IMAGENET_STD, IsicDataset
from uncertainty_seg.guard import TestGuard, open_split


def _img(seed=0, size=32):
    return np.random.default_rng(seed).uniform(0.2, 0.8, (size, size, 3)).astype(np.float32)


def test_params_match_base_config():
    cfg = load_config("configs/_base.yaml")["corruptions"]["types"]
    assert list(cfg["gaussian_noise"]["sigma"]) == list(C.PARAMS["gaussian_noise"][1])
    assert list(cfg["gaussian_blur"]["sigma_px"]) == list(C.PARAMS["gaussian_blur"][1])
    assert list(cfg["contrast"]["c"]) == list(C.PARAMS["contrast"][1])
    assert list(cfg["illumination_gradient"]["a"]) == list(C.PARAMS["illumination_gradient"][1])


def test_seed_is_first_8_bytes_of_sha256():
    d = hashlib.sha256(b"ISIC_1|contrast|3").digest()
    assert corruption_seed("ISIC_1", "contrast", 3) == int.from_bytes(d[:8], "big")


@pytest.mark.parametrize("ctype", CORRUPTION_TYPES)
def test_same_call_twice_is_identical(ctype):
    x = _img()
    assert np.array_equal(corrupt(x, "a", ctype, 3), corrupt(x, "a", ctype, 3))


@pytest.mark.parametrize("ctype", ["gaussian_noise", "illumination_gradient"])
def test_two_images_get_different_random_parts(ctype):
    x = _img()
    assert not np.array_equal(corrupt(x, "a", ctype, 3), corrupt(x, "b", ctype, 3))


def test_two_images_get_different_noise():
    x = np.full((32, 32, 3), 0.5, np.float32)
    na = corrupt(x, "a", "gaussian_noise", 2) - 0.5
    nb = corrupt(x, "b", "gaussian_noise", 2) - 0.5
    assert abs(np.corrcoef(na.ravel(), nb.ravel())[0, 1]) < 0.1


def test_noise_std_rises_with_severity():
    x = np.full((64, 64, 3), 0.5, np.float32)
    stds = [(corrupt(x, "a", "gaussian_noise", s) - 0.5).std() for s in range(1, 6)]
    assert all(a < b for a, b in zip(stds, stds[1:]))
    assert stds[0] == pytest.approx(0.08, rel=0.1)


def test_blur_removes_detail_monotonically():
    x = np.random.default_rng(1).uniform(0, 1, (64, 64, 3)).astype(np.float32)
    v = [corrupt(x, "a", "gaussian_blur", s).std() for s in range(1, 6)]
    assert all(a > b for a, b in zip(v, v[1:]))


def test_contrast_shrinks_spread_monotonically_and_keeps_mean():
    x = _img()
    out = [corrupt(x, "a", "contrast", s) for s in range(1, 6)]
    stds = [o.std() for o in out]
    assert all(a > b for a, b in zip(stds, stds[1:]))
    assert out[2].mean(axis=(0, 1)) == pytest.approx(x.mean(axis=(0, 1)), abs=1e-5)


def test_illumination_darkens_more_with_severity():
    x = np.full((32, 32, 3), 0.8, np.float32)
    means = [corrupt(x, "a", "illumination_gradient", s).mean() for s in range(1, 6)]
    assert all(a > b for a, b in zip(means, means[1:]))
    assert all(corrupt(x, "a", "illumination_gradient", s).max() <= 0.8 + 1e-6 for s in range(1, 6))


@pytest.mark.parametrize("ctype", CORRUPTION_TYPES)
@pytest.mark.parametrize("severity", [1, 5])
def test_output_in_unit_range_and_dtype(ctype, severity):
    x = np.random.default_rng(2).uniform(0, 1, (32, 32, 3)).astype(np.float32)
    out = corrupt(x, "a", ctype, severity)
    assert out.min() >= 0.0 and out.max() <= 1.0 and out.dtype == np.float32 and out.shape == x.shape


def test_input_is_not_changed_and_bad_args_raise():
    x = _img()
    y = x.copy()
    corrupt(x, "a", "gaussian_noise", 5)
    assert np.array_equal(x, y)
    with pytest.raises(ValueError):
        corrupt(x, "a", "fog", 1)
    with pytest.raises(ValueError):
        corrupt(x, "a", "contrast", 6)


def _split(tmp_path, n=3, size=16):
    root = tmp_path / "proc"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for k in range(n):
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(root / "images" / f"i{k}.png")
        m = np.zeros((size, size), np.uint8)
        m[4:10, 4:10] = 255
        Image.fromarray(m).save(root / "masks" / f"i{k}.png")
        rows.append(f"i{k},test\n")
    csv = tmp_path / "split.csv"
    csv.write_text("image_id,partition\n" + "".join(rows))
    frozen = tmp_path / "f.json"
    frozen.write_text("{}")
    g = TestGuard([frozen], tmp_path / "lock.json")
    g.acquire(None, {})
    return csv, root, g


def test_dataset_corrupts_before_normalisation_and_keeps_mask(tmp_path):
    csv, root, g = _split(tmp_path)
    inner = open_split(csv, "test", root, g)
    ds = CorruptedTestDataset(inner, "contrast", 5)
    img, mask, iid = ds[1]
    ref_img, ref_mask, _ = inner[1]
    assert iid == "i1" and len(ds) == 3
    assert torch.equal(mask, ref_mask)
    raw = inner.load(1)[0].astype(np.float32) / 255.0
    expect = (corrupt(raw, "i1", "contrast", 5) - IMAGENET_MEAN) / IMAGENET_STD
    assert np.allclose(img.numpy(), expect.transpose(2, 0, 1), atol=1e-5)
    assert not torch.equal(img, ref_img)


def test_dataset_takes_only_an_isic_dataset(tmp_path):
    with pytest.raises(TypeError):
        CorruptedTestDataset([1, 2, 3], "contrast", 1)
