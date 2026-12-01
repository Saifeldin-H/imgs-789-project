"""Geometric train augmentation (design S1, plan step 5, D1 option A).

No appearance transform is used (S1 "Appearance augmentation" row).
"""
from __future__ import annotations

from typing import Any

import albumentations as A
import cv2
import numpy as np

# Transforms that change only geometry. A test fails if any other class is in the train pipeline.
GEOMETRIC_ALLOW_LIST = {"HorizontalFlip", "VerticalFlip", "RandomRotate90", "Affine", "GridElastic"}


class GridElastic(A.DualTransform):
    """Elastic deformation on a coarse grid (Ronneberger 2015 p.6).

    Draw a random displacement (dx, dy) per grid node from N(0, sigma_px^2). Expand
    the grid to every pixel with bicubic interpolation. Resample the image with
    bilinear and the mask with nearest interpolation. Fill the border with 0.
    Random numbers come only from the transform's own generator.
    """

    def __init__(self, grid: int = 3, sigma_px: float = 5.0, p: float = 0.5):
        super().__init__(p=p)
        self.grid = grid
        self.sigma_px = sigma_px

    def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
        h, w = params["shape"][:2]
        g = self.grid
        dx = self.random_generator.normal(0.0, self.sigma_px, (g, g)).astype(np.float32)
        dy = self.random_generator.normal(0.0, self.sigma_px, (g, g)).astype(np.float32)
        dx = cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return {"map_x": xs + dx, "map_y": ys + dy}

    @staticmethod
    def _remap(a: np.ndarray, map_x, map_y, interp: int) -> np.ndarray:
        return cv2.remap(a, map_x, map_y, interpolation=interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def apply(self, img, map_x=None, map_y=None, **params):
        return self._remap(img, map_x, map_y, cv2.INTER_LINEAR)

    def apply_to_mask(self, mask, map_x=None, map_y=None, **params):
        return self._remap(mask, map_x, map_y, cv2.INTER_NEAREST)

    def get_transform_init_args_names(self):
        return ("grid", "sigma_px")


def build_train_transform(aug: dict[str, Any], seed: int | None = None) -> A.Compose:
    """Train pipeline in the S1 order: hflip, vflip, rot90, affine, elastic."""
    aff = aug["affine"]
    el = aug["elastic_params"]
    fill = aug.get("border_fill", 0)
    steps = [
        A.HorizontalFlip(p=aug["hflip_p"]),
        A.VerticalFlip(p=aug["vflip_p"]),
        A.RandomRotate90(p=aug["rotate90_p"] if aug.get("rotate90", True) else 0.0),
        A.Affine(scale=tuple(aff["scale"]), rotate=(-aff["rotate_deg"], aff["rotate_deg"]),
                 shear=(-aff["shear_deg"], aff["shear_deg"]),
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=fill, fill_mask=0, p=aug["affine_p"]),
        GridElastic(grid=el["grid"], sigma_px=el["sigma_px"],
                    p=aug["elastic_p"] if aug.get("elastic", True) else 0.0),
    ]
    return A.Compose(steps, seed=seed)
