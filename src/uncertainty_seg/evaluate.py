"""Evaluation core (contract A0). Stream A fills the NotImplementedError bodies."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .predictors.base import Prediction


def per_image_rows(pred: Prediction, refs: np.ndarray, band_px: int = 5) -> list[dict]:
    """One row per image: columns of 01 plan step 12 item 2, plus nll, brier, plus
    var_mean, var_fg, var_band, var_p95 if `pred.variance` exists. `refs` is (N,H,W) in {0,1}."""
    raise NotImplementedError("stream A")


def pixel_stats(pred: Prediction, refs: np.ndarray) -> dict:
    """NLL, Brier, ECE (15 bins) for the whole image and for the box of (ref U pred)
    dilated by 10 px, plus pixel error AUROC."""
    raise NotImplementedError("stream A")


def select_score(rows: list[dict], candidates: list[str]) -> dict:
    """Pick the candidate with the lowest val AURC. Tie order: a, b, d, c."""
    raise NotImplementedError("stream A")


def selective_report(rows: list[dict], score_col: str, seed: int = 42, B: int = 10000) -> dict:
    """01 plan step 13 item 3, plus Spearman vs 1 - Dice and accepted bad masks
    (IoU < 0.65) at 80 % and 90 % coverage."""
    raise NotImplementedError("stream A")


def summary(rows: list[dict], seed: int, B: int) -> dict:
    raise NotImplementedError("stream A")


def paired_delta(rows_a: list[dict], col_a: str, rows_b: list[dict], col_b: str,
                 stat: Callable | str, seed: int, B: int, groups: list | None = None) -> dict:
    """Paired bootstrap of stat(a) - stat(b). Rows match on `image_id`."""
    raise NotImplementedError("stream A")


def write_rows(rows: list[dict], path: str | Path) -> None:
    """Write rows to CSV. The header is the keys of the first row; floats use repr (lossless)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v)
                        for k, v in r.items()})


def _parse(v: str) -> Any:
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def read_rows(path: str | Path) -> list[dict]:
    """Read rows written by write_rows; numbers return as int or float, other cells as str."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [{k: _parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_done_marker(out_dir: str | Path, stage: str, info: dict[str, Any]) -> Path:
    """Write <out_dir>/<stage>.done.json by atomic rename. Call it as the last action of a stage."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    final = d / f"{stage}.done.json"
    tmp = d / f".{stage}.done.json.tmp"
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, final)
    return final
