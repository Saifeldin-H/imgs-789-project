import copy

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from uncertainty_seg.config import load_config
from uncertainty_seg.data.dataset import IMAGENET_MEAN, IMAGENET_STD, IsicDataset, worker_init_fn
from uncertainty_seg.data.transforms import GEOMETRIC_ALLOW_LIST, build_train_transform

AUG = load_config("configs/01-baseline-confidence.yaml")["data"]["augment"]


def _square():
    img = np.zeros((256, 256, 3), np.uint8); img[64:192, 64:192] = 255
    mask = np.zeros((256, 256), np.uint8); mask[64:192, 64:192] = 1
    return img, mask


def _write(tmp_path, n=4, textured=False):
    (tmp_path / "images").mkdir(); (tmp_path / "masks").mkdir()
    rng = np.random.default_rng(0)
    ids = [f"ISIC_{i:07d}" for i in range(n)]
    img, mask = _square()
    for i in ids:
        im = rng.integers(0, 256, img.shape, dtype=np.uint8) if textured else img
        Image.fromarray(im).save(tmp_path / "images" / f"{i}.png")
        Image.fromarray(mask * 255).save(tmp_path / "masks" / f"{i}.png")
    csv = tmp_path / "split.csv"
    csv.write_text("image_id,partition\n" + "".join(f"{i},train\n" for i in ids))
    return csv, ids


def test_shapes_and_dtypes(tmp_path):
    csv, _ = _write(tmp_path)
    x, y, iid = IsicDataset(csv, "train", tmp_path, build_train_transform(AUG, 0))[0]
    assert x.shape == (3, 256, 256) and x.dtype == torch.float32
    assert y.shape == (1, 256, 256) and y.dtype == torch.float32
    assert iid == "ISIC_0000000"
    x0, _, _ = IsicDataset(csv, "train", tmp_path)[0]
    white = (1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert float(x0[0, 128, 128]) == pytest.approx(white, rel=1e-5)


def test_mask_binary_and_alignment():
    t = build_train_transform(AUG, 1)
    img, mask = _square()
    for k in range(200):
        out = t(image=img, mask=mask)
        assert set(np.unique(out["mask"])) <= {0, 1}
        if k < 50:
            a, b = out["image"][..., 0] > 127, out["mask"] > 0
            u = (a | b).sum()
            assert u == 0 or (a & b).sum() / u >= 0.95


def test_exact_alignment_flips_only():
    aug = copy.deepcopy(AUG)
    aug.update(rotate90_p=0.0, affine_p=0.0, elastic_p=1.0)
    aug["elastic_params"] = dict(aug["elastic_params"], sigma_px=0.0)
    t = build_train_transform(aug, 2)
    img, mask = _square()
    for _ in range(20):
        out = t(image=img, mask=mask)
        assert np.array_equal(out["image"][..., 0] > 0, out["mask"] > 0)


def test_geometric_only_and_same_seed():
    t = build_train_transform(AUG, 3)
    names = {type(x).__name__ for x in t.transforms}
    assert names <= GEOMETRIC_ALLOW_LIST
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mask = (rng.random((256, 256)) > 0.5).astype(np.uint8)
    a = [build_train_transform(AUG, 7)(image=img, mask=mask)["image"] for _ in range(1)]
    b = [build_train_transform(AUG, 7)(image=img, mask=mask)["image"] for _ in range(1)]
    assert np.array_equal(a[0], b[0])


def _loader(ds, seed):
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn,
                      generator=torch.Generator().manual_seed(seed))


def test_workers_differ_and_repeat(tmp_path):
    csv, ids = _write(tmp_path, textured=True)
    ids4 = [ids[0]] * 4
    ds = IsicDataset(csv, "train", tmp_path, build_train_transform(AUG, 0), ids=ids4)
    b1 = [x for x, _, _ in _loader(ds, 5)]
    assert any(not torch.equal(b1[i], b1[j]) for i in (0, 2) for j in (1, 3))  # worker 0 vs worker 1
    ds2 = IsicDataset(csv, "train", tmp_path, build_train_transform(AUG, 0), ids=ids4)
    b2 = [x for x, _, _ in _loader(ds2, 5)]
    assert all(torch.equal(p, q) for p, q in zip(b1, b2))
