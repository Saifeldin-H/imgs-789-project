"""Resize ISIC 2018 Task 1 to the 256 px cache (plan step 5, D10).

Image: bilinear. Mask: nearest, then mask >= 128 -> 255 (S1 "Resolution" row).
Output: <data root>/processed/isic2018_256/{images,masks}/<image_id>.png. Idempotent.

Usage: uv run --frozen python scripts/preprocess_isic2018.py [--config CFG] [--workers N]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from uncertainty_seg.config import load_config
from uncertainty_seg.data.dataset import processed_dir
from uncertainty_seg.data.isic import GROUND_TRUTH, INPUT, scan_ids

REPO = Path(__file__).resolve().parents[1]


def _one(args: tuple[str, str, str, int]) -> str:
    iid, root, out, size = args
    root_p, out_p = Path(root), Path(out)
    img_o, mask_o = out_p / "images" / f"{iid}.png", out_p / "masks" / f"{iid}.png"
    if img_o.exists() and mask_o.exists():
        return "skip"
    img = Image.open(root_p / INPUT.folder / f"{iid}.jpg").convert("RGB")
    img.resize((size, size), Image.BILINEAR).save(img_o.with_suffix(".tmp.png"))
    m = Image.open(root_p / GROUND_TRUTH.folder / f"{iid}_segmentation.png").convert("L")
    m = np.asarray(m.resize((size, size), Image.NEAREST)) >= 128
    Image.fromarray((m * 255).astype(np.uint8)).save(mask_o.with_suffix(".tmp.png"))
    img_o.with_suffix(".tmp.png").rename(img_o)
    mask_o.with_suffix(".tmp.png").rename(mask_o)
    return "done"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO / "configs" / "01-baseline-confidence.yaml"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    root, size = Path(cfg["data"]["root"]), int(cfg["data"]["image_size"])
    out = processed_dir(root)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    images, masks = scan_ids(root)
    ids = sorted(images & masks)
    jobs = [(i, str(root), str(out), size) for i in ids]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=16))
    n_img = len(list((out / "images").glob("ISIC_*.png")))
    n_mask = len(list((out / "masks").glob("ISIC_*.png")))
    print(f"processed={res.count('done')} skipped={res.count('skip')} "
          f"images={n_img} masks={n_mask} out={out}")
    return 0 if n_img == n_mask == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
