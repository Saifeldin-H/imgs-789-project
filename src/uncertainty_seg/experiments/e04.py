"""Experiment 04: temperature scaling (stream C). Nothing is trained.

Stages: fit (val only), test (guarded, saved test logits only), figures.
One tau per model: baseline seeds 1..M, MC dropout seeds 1..3 at the chosen p, the ensemble.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit

from .. import evaluate as ev
from ..calibration.temperature import apply_temperature, fit_temperature, nll_at
from ..evaluation.calibration import brier, ece, pixel_nll, reliability_bins
from ..guard import TestGuard
from ..predictors import load_prediction
from ..predictors.base import Prediction
from ..train import git_sha
from .e03 import (DIR01, DIR02, DIR03, DIR04, Ctx, done_marker, precheck, ensemble_size, mc_headline_dir, mc_info, member_dir, metric,
                  paired_diff, read_json, run_cli, select_families, test_data, val_data, write_headline,
                  write_json, load_analysis, aurc_rows)

MC_SEEDS = (1, 2, 3)
HEADLINE_MODELS = ("baseline_seed1", "mc_dropout_seed1", "ensemble")  # decide H04; other seeds are context


def model_dirs(root: Path, M: int, split: str) -> dict[str, Path]:
    """Model key -> dir that holds `<split>/logits_<split>.npy`. A seed without that file is skipped."""
    _, _, mc_dir = mc_info(root)
    cand = {f"baseline_seed{k}": member_dir(root, k) for k in range(1, M + 1)}
    cand.update({f"mc_dropout_seed{k}": mc_dir / f"seed{k}" for k in MC_SEEDS})
    cand["mc_dropout_seed1"] = mc_headline_dir(root)  # the chosen seed-1 run (may be the lr fallback run)
    cand["ensemble"] = root / DIR03 / f"ensemble_m{M}"
    return {k: d for k, d in cand.items() if (d / split / f"logits_{split}.npy").exists()}


def stage_fit(ctx: Ctx) -> None:
    root = ctx.root
    out = root / DIR04
    M = ensemble_size(root)
    data = val_data(ctx.cfg)
    refs = data.refs
    taus: dict[str, float] = {}
    before: dict[str, float] = {}
    after: dict[str, float] = {}
    selections: dict[str, dict] = {}
    dirs = model_dirs(root, M, "val")
    for key, d in dirs.items():
        ctx.step(f"fit {key}")
        pred = load_prediction(d / "val", "val")
        tau = fit_temperature(pred.logits, refs)
        taus[key] = tau
        before[key] = nll_at(pred.logits, refs, 1.0)
        after[key] = nll_at(pred.logits, refs, tau)
        cal = Prediction(ids=pred.ids, logits=apply_temperature(pred.logits, tau), variance=pred.variance)
        selections[key] = {"before": select_families(ev.read_rows(d / "val" / "per_image_val.csv")),
                           "after": select_families(ev.per_image_rows(cal, refs))}  # calibrated val scores
    write_json(out / "val" / "score_selection_models.json", selections)
    write_json(out / "tau_models.json", {"M": M, "tau": taus, "val_nll_before": before, "val_nll_after": after,
                                         "dirs": {k: str(v) for k, v in dirs.items()}})
    # Files that stream D reads: one tau and one re-chosen score per method.
    names = {"deterministic": "baseline_seed1", "mc_dropout": "mc_dropout_seed1", "ensemble": "ensemble"}
    write_json(out / "val" / "score_selection.json",
               {m: selections[k]["after"]["overall"]["chosen"] for m, k in names.items() if k in selections})
    write_json(out / "tau.json", {m: taus[k] for m, k in names.items() if k in taus})
    done_marker(out, "fit", [root / DIR03 / "ensemble_size.json"])


def _reliability(logits: np.ndarray, refs: np.ndarray, tau: float, n_bins: int = 15) -> dict:
    count = np.zeros(n_bins)
    acc = np.zeros(n_bins)
    conf = np.zeros(n_bins)
    for a in range(0, len(logits), 32):
        p = expit(logits[a:a + 32].astype(np.float64) / tau)
        b = reliability_bins(p, refs[a:a + 32], n_bins)
        count += b["count"]
        acc += np.nan_to_num(b["acc"]) * b["count"]
        conf += np.nan_to_num(b["conf"]) * b["count"]
    nz = count > 0
    return {"count": count.tolist(), "acc": [float(x / c) if c else None for x, c in zip(acc, count)],
            "conf": [float(x / c) if c else None for x, c in zip(conf, count)], "n": int(nz.sum())}


def _box(ref: np.ndarray, pred: np.ndarray, dilate: int = 10) -> tuple[slice, slice] | None:
    """Bounding box of (ref U pred) grown by `dilate` px; None if both masks are empty."""
    u = ref.astype(bool) | pred.astype(bool)
    ys, xs = np.where(u.any(axis=1))[0], np.where(u.any(axis=0))[0]
    if len(ys) == 0:
        return None
    h, w = u.shape
    return (slice(max(ys[0] - dilate, 0), min(ys[-1] + dilate + 1, h)),
            slice(max(xs[0] - dilate, 0), min(xs[-1] + dilate + 1, w)))


def calib_stats(logits: np.ndarray, refs: np.ndarray, tau: float = 1.0) -> dict[str, float]:
    """Pooled pixel NLL, Brier and ECE (15 bins) for the whole image and for the dilated box
    of (ref U pred), of sigmoid(logits / tau). Own code: the keys of `evaluate.pixel_stats`
    are not in the A0 contract."""
    p_img, y_img, p_box, y_box = [], [], [], []
    for z, y in zip(logits, refs):
        p = expit(z.astype(np.float64) / tau)
        p_img.append(p.astype(np.float32).ravel())  # float32 keeps the pooled array small
        y_img.append(y.ravel())
        box = _box(y, z > 0)
        if box is not None:
            p_box.append(p[box].astype(np.float32).ravel())
            y_box.append(y[box].ravel())
    out: dict[str, float] = {}
    for region, ps, ys in (("image", p_img, y_img), ("box", p_box, y_box)):
        p, y = np.concatenate(ps), np.concatenate(ys)
        out[f"nll_{region}"] = pixel_nll(p, y)
        out[f"brier_{region}"] = brier(p, y)
        out[f"ece_{region}"] = ece(p, y, 15)
    return out


def stage_test(ctx: Ctx) -> None:
    root = ctx.root
    out = root / DIR04
    frozen = [out / "tau.json", out / "val" / "score_selection.json", out / "tau_models.json",
              out / "val" / "score_selection_models.json"]
    precheck(frozen)
    tau_file = read_json(out / "tau_models.json")
    M = int(tau_file["M"])
    sel = read_json(out / "val" / "score_selection_models.json")
    dirs = model_dirs(root, M, "test")
    missing = [k for k in tau_file["tau"] if k not in dirs]
    if missing:
        raise FileNotFoundError(f"no saved test logits for: {missing}")
    guard = TestGuard(frozen, out / "test" / "test_lock.json")
    guard.acquire(ctx.args.rerun_reason, {"stage": "04-test", "git_sha": git_sha()})
    data = test_data(ctx.cfg, guard)  # test masks only; the logits come from saved files
    refs = data.refs
    results: dict[str, dict] = {}
    reliability: dict[str, dict] = {}
    for key, tau in tau_file["tau"].items():
        ctx.step(f"test {key}")
        pred = load_prediction(dirs[key] / "test", "test")
        if pred.ids != data.ids:
            raise ValueError(f"saved test ids of {key} differ from the test split")
        cal = Prediction(ids=pred.ids, logits=apply_temperature(pred.logits, tau), variance=pred.variance)
        masks_equal = bool(np.array_equal(pred.logits > 0, cal.logits > 0))
        st_b, st_a = calib_stats(pred.logits, refs), calib_stats(pred.logits, refs, tau)
        rows_b, rows_a = ev.per_image_rows(pred, refs), ev.per_image_rows(cal, refs)
        col_b = sel[key]["before"]["overall"]["chosen"]  # best score of the model on uncalibrated val
        col_a = sel[key]["after"]["overall"]["chosen"]   # best score on calibrated val (frozen)
        d_aurc = paired_diff(rows_a, rows_b, "aurc", col_a, col_b, seed=ctx.seed, B=ctx.B)
        r = {"tau": tau, "masks_equal": masks_equal, "aurc_before": aurc_rows(rows_b, col_b), "aurc_after": aurc_rows(rows_a, col_a),
             "aurc_delta": d_aurc, "score_before": col_b, "score_after": col_a}
        for k in st_b:
            r[f"{k}_before"], r[f"{k}_after"] = st_b[k], st_a[k]
        results[key] = r
        reliability[key] = {"before": _reliability(pred.logits, refs, 1.0),
                            "after": _reliability(pred.logits, refs, tau)}
    refuted = []
    metrics: dict[str, dict] = {}
    for key, r in results.items():
        decisive = key in HEADLINE_MODELS  # other seeds are context only
        if not decisive:
            metrics[f"{key}_aurc_delta"] = r["aurc_delta"]
            metrics[f"{key}_nll_change"] = metric(r["nll_image_after"] - r["nll_image_before"])
            metrics[f"{key}_ece_change"] = metric(r["ece_image_after"] - r["ece_image_before"])
            continue
        if r["nll_image_after"] > r["nll_image_before"]:
            refuted.append(f"{key}: NLL worse")
        if r["ece_image_after"] > r["ece_image_before"]:
            refuted.append(f"{key}: ECE worse")
        if not (r["aurc_delta"]["ci_low"] <= 0 <= r["aurc_delta"]["ci_high"]):
            refuted.append(f"{key}: AURC interval excludes 0")
        if not r["masks_equal"]:
            refuted.append(f"{key}: masks changed")
        metrics[f"{key}_aurc_delta"] = r["aurc_delta"]
        metrics[f"{key}_nll_change"] = metric(r["nll_image_after"] - r["nll_image_before"])
        metrics[f"{key}_ece_change"] = metric(r["ece_image_after"] - r["ece_image_before"])
    decision = "supported" if not refuted else "refuted: " + "; ".join(refuted)
    write_json(out / "test" / "summary_test.json", {"M": M, "results": results, "decision": decision})
    write_json(out / "test" / "reliability_test.json", reliability)
    write_headline(out, "H04", decision, metrics, [])
    done_marker(out, "test", frozen)


def stage_figures(ctx: Ctx) -> None:
    load_analysis("04_temperature").main(["--results-root", str(ctx.root), "--fig-dir", str(ctx.fig_dir)])
    done_marker(ctx.root / DIR04, "figures", [])


def main(argv: list[str] | None = None) -> int:
    return run_cli("exp04", "configs/04-temperature-scaling.yaml", DIR04,
                   {"fit": stage_fit, "test": stage_test, "figures": stage_figures}, argv)
