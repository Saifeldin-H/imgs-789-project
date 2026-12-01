"""ISIC 2018 dataset on the 256 px cache (plan step 5)."""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
PROCESSED_SUBDIR = Path("processed") / "isic2018_256"


def processed_dir(data_root: str | Path) -> Path:
    """The 256 px cache: `<data root>/processed/isic2018_256` (D10)."""
    return Path(data_root) / PROCESSED_SUBDIR


def read_split(split_csv: str | Path, partition: str | None = None) -> list[str]:
    with Path(split_csv).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return sorted(r["image_id"] for r in rows if partition is None or r["partition"] == partition)


def normalize(image_u8: np.ndarray) -> torch.Tensor:
    x = (image_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TestAccessDenied(RuntimeError):
    """A test image was requested without a token from an acquired TestGuard."""

    __test__ = False


_TEST_TOKEN = object()  # only `guard.open_split` passes this, after `TestGuard.acquire`


class IsicDataset(Dataset):
    """Return (image float32 [3,H,W] ImageNet-normalised, mask float32 [1,H,W] in {0,1}, image_id)."""

    def __init__(self, split_csv: str | Path, partition: str, root: str | Path,
                 transform: Any = None, ids: list[str] | None = None, _test_token: object = None):
        if _test_token is not _TEST_TOKEN:
            test_ids = set(read_split(split_csv, "test"))
            if partition == "test" or (ids is not None and test_ids.intersection(ids)):
                raise TestAccessDenied("test images need an acquired TestGuard; use guard.open_split")
        self.dir = Path(root)
        self.ids = ids if ids is not None else read_split(split_csv, partition)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def load(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        iid = self.ids[i]
        img = np.asarray(Image.open(self.dir / "images" / f"{iid}.png").convert("RGB"))
        mask = (np.asarray(Image.open(self.dir / "masks" / f"{iid}.png")) > 0).astype(np.uint8)
        return img, mask

    def __getitem__(self, i: int):
        img, mask = self.load(i)
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        m = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None]
        return normalize(img), m, self.ids[i]


def worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker from the loader seed + worker ID (set by PyTorch)."""
    s = torch.initial_seed() % 2**32
    info = torch.utils.data.get_worker_info()
    t = getattr(info.dataset, "transform", None) if info is not None else None
    if t is not None and hasattr(t, "set_random_seed"):
        t.set_random_seed(s)
    np.random.seed(s)
    random.seed(s)
