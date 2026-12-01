"""Shared train/val/test split (plan step 4, D9 option B).

Option A (no groups): sort the IDs as strings; perm = default_rng(seed).permutation(n);
sorted_ids[perm[j]] goes to train for j < n_train, then val, then test.

Option B (lesion groups): an image with no lesion ID is its own group; the group key
is its smallest image ID; sort groups by key; perm = default_rng(seed).permutation(G);
visit groups in perm order and put each into the first partition in the order
(train, val, test) whose remaining capacity is >= the group size. No size deviation.
If every group has one image, option B gives the same split as option A.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

PARTITIONS = ("train", "val", "test")


class SplitError(RuntimeError):
    """A group fits in no partition (the script exits 3)."""


def _check_sizes(n: int, sizes: Sequence[int]) -> None:
    if len(sizes) != 3 or sum(sizes) != n:
        raise ValueError(f"sizes {tuple(sizes)} must be three numbers that sum to {n}")


def make_split(ids: Sequence[str], seed: int = 42,
               sizes: Sequence[int] = (1500, 547, 547)) -> dict[str, str]:
    ids = sorted(set(ids))
    _check_sizes(len(ids), sizes)
    perm = np.random.default_rng(seed).permutation(len(ids))
    bounds = np.cumsum(sizes)
    out = {}
    for j, idx in enumerate(perm):
        out[ids[idx]] = PARTITIONS[int(np.searchsorted(bounds, j, side="right"))]
    return out


def make_grouped_split(ids: Sequence[str], lesion_of: Mapping[str, str | None], seed: int = 42,
                       sizes: Sequence[int] = (1500, 547, 547)) -> dict[str, str]:
    ids = sorted(set(ids))
    _check_sizes(len(ids), sizes)
    by_lesion: dict[str, list[str]] = {}
    groups: list[list[str]] = []
    for i in ids:
        lesion = lesion_of.get(i)
        if lesion:
            by_lesion.setdefault(lesion, []).append(i)
        else:
            groups.append([i])
    groups += list(by_lesion.values())
    groups.sort(key=lambda g: min(g))
    perm = np.random.default_rng(seed).permutation(len(groups))
    remaining = list(sizes)
    out = {}
    for gi in perm:
        g = groups[gi]
        for p, cap in enumerate(remaining):
            if cap >= len(g):
                remaining[p] -= len(g)
                out.update({i: PARTITIONS[p] for i in g})
                break
        else:
            raise SplitError(f"group of {len(g)} images (key {min(g)}) fits in no partition; "
                             f"remaining capacity {dict(zip(PARTITIONS, remaining))}")
    return out


def split_csv_text(assign: Mapping[str, str]) -> str:
    rows = "".join(f"{i},{assign[i]}\n" for i in sorted(assign))
    return "image_id,partition\n" + rows
