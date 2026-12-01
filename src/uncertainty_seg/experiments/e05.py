"""Experiment 05: inference cost (stream C). Nothing is trained; val images only.

Stages: time (writes cost.json and test/headline.json), figures.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch

from ..config import load_config
from .. import predictors
from ..timing import time_inference
from ..train import REPO, resolve
from .e03 import (DIR01, DIR02, DIR03, DIR05, Ctx, Data, done_marker, ensemble_size, load_analysis, mc_headline_dir, mc_info,
                  member_dir, metric, read_json, run_cli, val_data, write_headline, write_json)

BATCHES = (1, 16)


def _train_hours(dirs: list[Path]) -> float:
    return sum(read_json(d / "run.json")["total_wall_seconds"] for d in dirs) / 3600.0


def _size_mb(dirs: list[Path]) -> float:
    return sum((d / "best.pt").stat().st_size for d in dirs) / 2**20


def timed_methods(root: Path, cfg: dict, M: int) -> dict[str, dict[str, Any]]:
    """Per method: predictor, the dirs of its members, passes (1 for a single pass)."""
    p, T, _ = mc_info(root)
    mc_head = mc_headline_dir(root)
    mc_cfg = copy.deepcopy(load_config(REPO / "configs" / "02-mc-dropout-vs-baseline.yaml"))
    mc_cfg.setdefault("model", {})["dropout_p"] = p
    b = member_dir(root, 1)
    out: dict[str, dict[str, Any]] = {
        "baseline": {"dirs": [b], "passes": 1,
                     "predictor": lambda: predictors.get_predictor("deterministic", ckpt=b / "best.pt", cfg=cfg)},
        "mc_dropout": {"dirs": [mc_head], "passes": T,
                       "predictor": lambda: predictors.get_predictor("mc_dropout", ckpt=mc_head / "best.pt",
                                                          cfg=mc_cfg, T=T)},
    }
    for m in sorted({3, M}):
        dirs = [member_dir(root, k) for k in range(1, m + 1)]
        if all((d / "best.pt").exists() for d in dirs):
            out[f"ensemble_m{m}"] = {"dirs": dirs, "passes": m,
                                     "predictor": (lambda ds=dirs: predictors.get_predictor(
                                         "ensemble", ckpts=[d / "best.pt" for d in ds], cfg=cfg))}
    return out


def verdict(cost: dict) -> tuple[str, dict]:
    """H05: refuted if a measured ratio to the baseline differs from T or M by more than a factor of 2."""
    ratios: dict[str, dict] = {}
    bad = []
    base = cost["methods"]["baseline"]
    for name, m in cost["methods"].items():
        if name == "baseline":
            continue
        n = m["passes"]
        for b in BATCHES:
            r = m[f"batch{b}"]["median_ms_per_image"] / base[f"batch{b}"]["median_ms_per_image"]
            ratios[f"{name}_infer_b{b}_ratio"] = metric(r)
            if not (n / 2 <= r <= n * 2):
                bad.append(f"{name} inference at batch {b}: ratio {r:.2f}, expected about {n}")
        r = m["train_hours"] / base["train_hours"]
        ratios[f"{name}_train_ratio"] = metric(r)
        if name.startswith("ensemble") and not (n / 2 <= r <= n * 2):
            bad.append(f"{name} training: ratio {r:.2f}, expected about {n}")
    return ("supported" if not bad else "refuted: " + "; ".join(bad)), ratios


def stage_time(ctx: Ctx) -> None:
    root, cfg = ctx.root, ctx.cfg
    out = root / DIR05
    M = ensemble_size(root)
    cc = cfg.get("cost", {})
    warmup = int(cc.get("warmup_batches", cfg["metrics"]["cost"]["warmup_batches"]))
    n_batches = int(ctx.args.timing_batches or 30)
    data: Data = val_data(cfg)
    methods: dict[str, Any] = {}
    for name, spec in timed_methods(root, cfg, M).items():
        ctx.step(f"time {name}")
        pred = spec["predictor"]()
        entry: dict[str, Any] = {"passes": spec["passes"], "train_hours": _train_hours(spec["dirs"]),
                                 "ckpt_mb": _size_mb(spec["dirs"])}
        for b in BATCHES:
            x = torch.stack([data.ds[i][0] for i in range(b)])
            y = torch.zeros(b, 1, *x.shape[2:])

            def fn(xb: torch.Tensor, pred=pred, y=y, b=b):
                return pred.predict([(xb, y, [f"i{j}" for j in range(b)])], ctx.device)

            entry[f"batch{b}"] = time_inference(fn, b, warmup=warmup, n_batches=n_batches,
                                                device=ctx.device, batch=x)
        methods[name] = entry
        del pred
    cost = {"device": ctx.device.type, "torch": torch.__version__, "warmup_batches": warmup,
            "n_batches": n_batches, "methods": methods}
    decision, ratios = verdict(cost)
    write_json(out / "cost.json", cost)
    write_headline(out, "H05", decision, ratios, [] if "ensemble_m3" in methods or M == 3 else ["no ensemble timing"])
    done_marker(out, "time", [root / DIR03 / "ensemble_size.json", root / DIR02 / "selection.json"])


def stage_figures(ctx: Ctx) -> None:
    load_analysis("05_cost").main(["--results-root", str(ctx.root), "--fig-dir", str(ctx.fig_dir)])
    done_marker(ctx.root / DIR05, "figures", [])


def main(argv: list[str] | None = None) -> int:
    return run_cli("exp05", "configs/05-inference-cost.yaml", DIR05, {"time": stage_time, "figures": stage_figures}, argv,
                   extra=lambda p: p.add_argument("--timing-batches", type=int, default=None,
                                                  help="timed batches per setting (default 30)"))
