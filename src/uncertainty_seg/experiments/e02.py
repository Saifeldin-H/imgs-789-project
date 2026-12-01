"""Experiment 02: MC dropout vs the baseline, full design (owner decision 2026-12-02, plan part 5.1).

Order: train p in {0.1, 0.3, 0.5} seed 1 -> select-rate -> select-passes -> fallback -> (train-fallback
if needed) -> train-seeds -> val -> test -> figures. Layout under results/02-mc-dropout-vs-baseline/:

    selection.json (dropout_p, T, rate_nll, prefix_nll), fallback.json, val/score_selection.json,
    test/{headline.json, selective_test.json, rc_curve_test.csv, test_lock.json},
    p<p>/seed<N>/{best.pt, run.json, val/, test/}, p<p>/seed1_lr1e-5/ (fallback run),
    <stage>.done.json for every stage.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import DataLoader

from ..data.dataset import processed_dir
from ..evaluate import per_image_rows, read_rows, select_score, write_done_marker, write_rows
from ..evaluation.selective import aurc, oracle_curve, random_expected, risk_at_coverage, risk_coverage
from ..guard import TestGuard, TestSetLocked, open_split
from ..predictors import get_predictor
from ..predictors.base import Prediction, load_prediction, save_prediction

REPO = Path(__file__).resolve().parents[3]
ENTROPY_COLS = ["score_mean", "score_fg", "score_band", "score_p95"]
VARIANCE_COLS = ["var_mean", "var_fg", "var_band", "var_p95"]
PREFIX_GRID = (1, 2, 5, 10, 20)
FALLBACK_GAP = 0.01
BATCH_SIZE = 16


# ---------------------------------------------------------------- small helpers

def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _done(run: Path, stage: str, inputs: list[Path]) -> None:
    info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": _git_sha(),
            "inputs_sha256": {str(p): _sha256(p) for p in inputs if p.is_file()}}
    write_done_marker(run, stage, info)


def chosen_score(selection: dict) -> str:
    """The chosen column of a `select_score` result or of a `score_selection.json`."""
    for key in ("chosen", "score", "selected"):
        if isinstance(selection.get(key), str):
            return selection[key]
    raise KeyError(f"no chosen score in {sorted(selection)}")


def make_predictor(run: Path, cfg: dict, T: int):
    return get_predictor("mc_dropout", ckpt=run / "best.pt", cfg=cfg, T=T)


def make_loader(ds, batch_size: int = BATCH_SIZE) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def reference_masks(ds) -> np.ndarray:
    return np.stack([ds.load(i)[1] for i in range(len(ds))]).astype(np.uint8)


def _mc_cfg(cfg: dict) -> dict:
    return cfg["methods"]["mc_dropout"]


def rate_dir(root: Path, p: float, seed: int = 1) -> Path:
    return Path(root) / f"p{p:g}" / f"seed{seed}"


def _split_paths(cfg: dict) -> tuple[Path, Path]:
    return _resolve(cfg["data"]["split_file"]), processed_dir(_resolve(cfg["data"]["root"]))


def read_selection(root: Path, need: tuple[str, ...] = ("dropout_p", "T")) -> dict:
    """Read `selection.json`. Raise TestSetLocked (exit 2) if it or a needed key is missing."""
    path = Path(root) / "selection.json"
    sel = _read_json(path) if path.is_file() else {}
    missing = [k for k in need if k not in sel]
    if missing:
        raise TestSetLocked(f"{path} lacks {missing}; run the select stages first")
    return sel


def _update_selection(root: Path, **kw: Any) -> dict:
    path = Path(root) / "selection.json"
    sel = _read_json(path) if path.is_file() else {}
    sel.update(kw)
    if "dropout_p" in sel:
        sel["p"] = sel["dropout_p"]  # alias read by streams C and D
    sel.update({"git_sha": _git_sha(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _write_json(path, sel)
    return sel


def _infer(run: Path, cfg: dict, ds, T: int, device: str) -> tuple[Prediction, np.ndarray, Any]:
    predictor = make_predictor(run, cfg, T)
    pred = predictor.predict(make_loader(ds), device)
    return pred, reference_masks(ds), predictor


# ---------------------------------------------------------------- selection rules (validation only)

def select_rate(nll_by_p: dict[float, float]) -> float:
    """The rate with the lowest val NLL of the T = 20 mean. A tie goes to the smaller rate."""
    return min(sorted(nll_by_p), key=lambda p: nll_by_p[p])


def select_passes(nll_by_T: dict[int, float], rel_tol: float = 0.01, ref_T: int = 50) -> int:
    """The smallest T whose val NLL is within `rel_tol` (relative) of the NLL at `ref_T` passes (S3)."""
    ref = nll_by_T[ref_T]
    return min(t for t in sorted(nll_by_T) if abs(nll_by_T[t] - ref) <= rel_tol * abs(ref))


def fallback_needed(mc_val_dice: float, baseline_val_dice: float, gap: float = FALLBACK_GAP) -> bool:
    """True if the MC dropout val Dice trails the baseline by more than `gap` (design S2)."""
    return (baseline_val_dice - mc_val_dice) > gap + 1e-12


def run_select_rate(cfg: dict, root: Path, device: str = "mps") -> dict:
    """Val NLL of the T = 20 mean for each rate (seed 1). Writes p to `selection.json`."""
    root = Path(root)
    mc = _mc_cfg(cfg)
    T = int(mc["rate_select"]["passes"])
    split, pdir = _split_paths(cfg)
    ds = open_split(split, "val", pdir)
    refs = reference_masks(ds)
    nll, dice = {}, {}
    for p in mc["rate_grid"]:
        run = rate_dir(root, p)
        nll[float(p)] = make_predictor(run, cfg, T).prefix_nll(make_loader(ds), refs, [T], device)[T]
        dice[float(p)] = float(_read_json(run / "run.json")["best_val_dice"])
    best = select_rate(nll)
    sel = _update_selection(root, dropout_p=best, rate_nll={f"{k:g}": v for k, v in nll.items()},
                            rate_val_dice={f"{k:g}": v for k, v in dice.items()}, rate_passes=T)
    _done(root, "select-rate", [rate_dir(root, p) / "best.pt" for p in mc["rate_grid"]])
    return sel


def run_select_passes(cfg: dict, root: Path, device: str = "mps") -> dict:
    """Val NLL of the first T passes at the chosen rate (seed 1). Writes T to `selection.json`."""
    root = Path(root)
    mc = _mc_cfg(cfg)
    p = read_selection(root, ("dropout_p",))["dropout_p"]
    grid = [int(t) for t in mc["passes_grid"]]
    split, pdir = _split_paths(cfg)
    ds = open_split(split, "val", pdir)
    run = rate_dir(root, p)
    prefix = make_predictor(run, cfg, max(grid)).prefix_nll(make_loader(ds), reference_masks(ds), grid, device)
    T = select_passes(prefix, float(mc.get("passes_rel_tol", 0.01)), max(grid))
    sel = _update_selection(root, T=T, prefix_nll={str(t): v for t, v in prefix.items()})
    _done(root, "select-passes", [run / "best.pt", root / "selection.json"])
    return sel


# ---------------------------------------------------------------- training stages (call train.py)

def _train_args(cfg_path: str, seed: int, out: Path, p: float, lr: float | None, extra: list[str]) -> list[str]:
    a = ["--config", str(cfg_path), "--seed", str(seed), "--out", str(out), "--dropout-p", str(p)]
    if lr is not None:
        a += ["--lr", str(lr)]
    return a + extra


def run_train_seeds(cfg: dict, cfg_path: str, root: Path, train_extra: list[str] | None = None) -> list[Path]:
    """Train the extra seeds at the chosen rate. A finished run (run.json) is skipped."""
    from .. import train as train_mod
    root = Path(root)
    sel = read_selection(root, ("dropout_p", "lr"))  # lr: written by the train-fallback stage
    p, lr = sel["dropout_p"], float(sel["lr"]["lr"])
    runs = []
    for seed in _mc_cfg(cfg)["extra_seeds"]:
        out = rate_dir(root, p, int(seed))
        runs.append(out)
        if (out / "run.json").exists():
            continue
        rc = train_mod.main(_train_args(cfg_path, int(seed), out, p, lr, train_extra or []))
        if rc != 0:
            raise RuntimeError(f"training seed {seed} failed with exit {rc}")
    _done(root, "train-seeds", [r / "run.json" for r in runs])
    return runs


def fallback_dir(root: Path, p: float) -> Path:
    return Path(root) / f"p{p:g}" / "seed1_lr1e-5"


def headline_dir(root: Path, p: float) -> Path:
    """Seed 1 at the chosen rate: the lr 1e-5 run if `selection.json` chose it (higher val Dice)."""
    fb = Path(root) / "fallback.json"
    if not fb.is_file():
        raise TestSetLocked(f"{fb} is missing; run the fallback stage first")
    if not _read_json(fb)["needed"]:
        return rate_dir(root, p)
    choice = read_selection(root, ("lr",))["lr"]
    return fallback_dir(root, p) if choice["chosen"] == "fallback" else rate_dir(root, p)


def run_fallback(cfg: dict, root: Path, baseline: Path) -> dict:
    """Write `fallback.json`: needed if MC val Dice (chosen rate, seed 1) trails the baseline by > 0.01.
    Reads `run.json` files only."""
    root, baseline = Path(root), Path(baseline)
    p = read_selection(root, ("dropout_p",))["dropout_p"]
    base = float(_read_json(baseline / "run.json")["best_val_dice"])
    mc = float(_read_json(rate_dir(root, p) / "run.json")["best_val_dice"])
    out = {"needed": bool(fallback_needed(mc, base)), "mc_val_dice": mc, "baseline_val_dice": base,
           "gap": base - mc, "threshold": FALLBACK_GAP, "lr": float(_mc_cfg(cfg)["lr_fallback"]),
           "dropout_p": p, "fallback_run": str(fallback_dir(root, p))}
    _write_json(root / "fallback.json", out)
    _done(root, "fallback", [rate_dir(root, p) / "run.json", baseline / "run.json"])
    return out


def run_train_fallback(cfg: dict, cfg_path: str, root: Path, train_extra: list[str] | None = None) -> Path | None:
    """If `fallback.json` says needed, train seed 1 at the chosen rate with lr 1e-5, then keep the seed-1
    run (default lr or lr 1e-5) with the higher val Dice. The choice and both val Dice values go to
    `selection.json` (key `lr`). Always writes `lr`, also when no fallback is needed."""
    from .. import train as train_mod
    root = Path(root)
    fb = root / "fallback.json"
    if not fb.is_file():
        raise TestSetLocked(f"{fb} is missing; run the fallback stage first")
    p = read_selection(root, ("dropout_p",))["dropout_p"]
    default_lr = float(cfg["train"]["lr"])
    out = None
    lr = {"chosen": "default", "lr": default_lr}
    if _read_json(fb)["needed"]:
        out = fallback_dir(root, p)
        if not (out / "run.json").exists():
            rc = train_mod.main(_train_args(cfg_path, 1, out, p, float(_mc_cfg(cfg)["lr_fallback"]),
                                            train_extra or []))
            if rc != 0:
                raise RuntimeError(f"fallback training failed with exit {rc}")
        d_default = float(_read_json(rate_dir(root, p) / "run.json")["best_val_dice"])
        d_fallback = float(_read_json(out / "run.json")["best_val_dice"])
        use_fb = d_fallback > d_default  # val only; a tie keeps the default lr
        lr = {"chosen": "fallback" if use_fb else "default",
              "lr": float(_mc_cfg(cfg)["lr_fallback"]) if use_fb else default_lr,
              "val_dice_default": d_default, "val_dice_fallback": d_fallback}
    head = fallback_dir(root, p) if lr["chosen"] == "fallback" else rate_dir(root, p)
    # run dir of the chosen seed-1 model, relative to the 02 root (read by streams C and D)
    _update_selection(root, lr=lr, lr_value=float(lr["lr"]), headline_dir=head.relative_to(root).as_posix())
    _done(root, "train-fallback", [fb])
    return out


# ---------------------------------------------------------------- stage: val

def run_val(cfg: dict, root: Path, baseline: Path | None = None, device: str = "mps") -> dict:
    """Val inference of the headline run (chosen p, seed 1, T passes; the lr 1e-5 run if the fallback
    ran): per-image rows and the image-score choice (entropy and variance)."""
    root = Path(root)
    sel = read_selection(root)
    p, T = float(sel["dropout_p"]), int(sel["T"])
    run = headline_dir(root, p)
    run_json = _read_json(run / "run.json")
    if run_json.get("dropout_p") != p:
        raise ValueError(f"run.json dropout_p {run_json.get('dropout_p')} differs from selection.json {p}")
    split, pdir = _split_paths(cfg)
    ds = open_split(split, "val", pdir)
    pred, refs, _ = _infer(run, cfg, ds, T, device)
    out = run / "val"
    save_prediction(pred, out, "val")
    rows = per_image_rows(pred, refs)
    write_rows(rows, out / "per_image_val.csv")
    sel_e = select_score(rows, ENTROPY_COLS)
    sel_v = select_score(rows, VARIANCE_COLS)
    ids = [r["image_id"] for r in rows]
    loss = [r["loss"] for r in rows]
    aurcs = {c: aurc([r[c] for r in rows], loss, ids) for c in ENTROPY_COLS + VARIANCE_COLS}
    ckpt_sha = _sha256(run / "best.pt")
    payload = {
        "entropy": {"chosen": chosen_score(sel_e), "aurc": {c: aurcs[c] for c in ENTROPY_COLS}},
        "variance": {"chosen": chosen_score(sel_v), "aurc": {c: aurcs[c] for c in VARIANCE_COLS}},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": _git_sha(), "checkpoint_sha256": ckpt_sha}
    _write_json(out / "score_selection.json", payload)
    _write_json(root / "val" / "score_selection.json", payload)
    for seed in _mc_cfg(cfg)["extra_seeds"]:  # val outputs of the other seeds (no score choice)
        other = rate_dir(root, p, int(seed))
        if (other / "best.pt").is_file():
            o_pred, o_refs, _ = _infer(other, cfg, ds, T, device)
            save_prediction(o_pred, other / "val", "val")
            write_rows(per_image_rows(o_pred, o_refs), other / "val" / "per_image_val.csv")
    _done(root, "val", [run / "best.pt", run / "run.json", root / "selection.json"])
    return {"rows": rows}


# ---------------------------------------------------------------- stage: test

class _Table:
    """Arrays of one method's rows (sorted by image_id) for fast resampling."""

    def __init__(self, rows: list[dict], col: str):
        self.score = np.array([r[col] for r in rows], dtype=np.float64)
        self.loss = np.array([r["loss"] for r in rows], dtype=np.float64)
        self.dice = np.array([r["dice"] for r in rows], dtype=np.float64)
        self.nll = (np.array([r["nll"] for r in rows], dtype=np.float64) if "nll" in rows[0]
                    else np.full(len(rows), np.nan))
        self.rank = np.argsort(np.argsort(np.array([str(r["image_id"]) for r in rows], dtype=str),
                                          kind="stable"), kind="stable")

    def stats(self, idx: np.ndarray) -> dict[str, float]:
        order = np.lexsort((self.rank[idx], self.score[idx]))  # score, ties by image id (as selective.py)
        risk = np.cumsum(self.loss[idx][order]) / np.arange(1, len(idx) + 1)
        n = len(idx)
        k80, k90 = (80 * n + 99) // 100, (90 * n + 99) // 100
        return {"aurc": float(risk.mean()), "risk80": float(risk[k80 - 1]), "risk90": float(risk[k90 - 1]),
                "dice": float(self.dice[idx].mean()), "nll": float(self.nll[idx].mean())}


def _stats(rows: list[dict], col: str, idx: np.ndarray) -> dict[str, float]:
    return _Table(rows, col).stats(np.asarray(idx))


def _match(rows_a: list[dict], rows_b: list[dict]) -> tuple[list[dict], list[dict]]:
    a = {r["image_id"]: r for r in rows_a}
    b = {r["image_id"]: r for r in rows_b}
    if set(a) != set(b):
        raise ValueError("the MC dropout and baseline tables have different images")
    ids = sorted(a)
    return [a[i] for i in ids], [b[i] for i in ids]


def compare(rows_mc: list[dict], mc_col: str, rows_base: list[dict], base_col: str,
            seed: int = 42, B: int = 10000) -> dict:
    """Paired percentile bootstrap over images of MC minus baseline (AURC, risk at 80 % and
    90 %, Dice, NLL), with point values and intervals for each side. Same resamples for all."""
    mc, base = _match(rows_mc, rows_base)
    n = len(mc)
    rng = np.random.default_rng(seed)
    keys = ["aurc", "risk80", "risk90", "dice", "nll"]
    tm, tb = _Table(mc, mc_col), _Table(base, base_col)
    point_m, point_b = tm.stats(np.arange(n)), tb.stats(np.arange(n))
    draws = {k: np.empty((3, B)) for k in keys}  # mc, base, delta
    for b in range(B):
        idx = rng.integers(0, n, n)
        sm, sb = tm.stats(idx), tb.stats(idx)
        for k in keys:
            draws[k][:, b] = (sm[k], sb[k], sm[k] - sb[k])

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return float(lo), float(hi)

    out: dict[str, Any] = {"n": n, "seed": seed, "B": B, "mc_score": mc_col, "baseline_score": base_col}
    for k in keys:
        out[k] = {"mc": point_m[k], "mc_ci": ci(draws[k][0]), "baseline": point_b[k],
                  "baseline_ci": ci(draws[k][1]), "delta": point_m[k] - point_b[k], "delta_ci": ci(draws[k][2])}
    loss_mc = [r["loss"] for r in mc]
    out["random_aurc"] = random_expected(loss_mc)
    out["oracle_aurc"] = float(aurc([r["loss"] for r in mc], loss_mc, [r["image_id"] for r in mc]))
    return out


def decide(cmp: dict) -> str:
    """H02 is refuted if the AURC delta is below 0 with its 95 % interval excluding 0, and the risk
    at both 80 % and 90 % coverage is lower (README 'Refuted if')."""
    ok = (cmp["aurc"]["delta_ci"][1] < 0 and cmp["risk80"]["delta"] < 0 and cmp["risk90"]["delta"] < 0)
    return "refuted" if ok else "not refuted"


def _write_curve(path: Path, curve: dict[str, np.ndarray]) -> None:
    keys = list(curve)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("k," + ",".join(keys) + "\n")
        for i in range(len(curve[keys[0]])):
            f.write(f"{i + 1}," + ",".join(repr(float(curve[c][i])) for c in keys) + "\n")


def seed_runs(root: Path, p: float, headline: Path, seeds: list[int]) -> dict[int, Path]:
    return {int(s): (headline if int(s) == 1 else rate_dir(root, p, int(s))) for s in seeds}


def cuts_list(p: float, T: int, sel: dict, not_run: list[int]) -> list[str]:
    fallback = sel.get("lr", {}).get("chosen") == "fallback"
    return ([f"p = {p:g}, T = {T} chosen on val",
             "lr 1e-5 fallback run used" if fallback else "no lr fallback run used (default lr)"]
            + [f"seed {s_} not run" for s_ in not_run])


def run_test(cfg: dict, root: Path, baseline: Path, device: str = "mps",
             rerun_reason: str | None = None) -> dict:
    """Test inference with the frozen p, T and scores: headline = seed 1 (paired bootstrap against the
    baseline), seed spread = seeds 1-3 (point values). `TestSetLocked` is raised before any test image
    is read."""
    root, baseline = Path(root), Path(baseline)
    frozen = [root / "selection.json", root / "fallback.json", root / "val" / "score_selection.json",
              baseline / "test" / "per_image_test.csv", baseline / "val" / "score_selection.json"]
    missing = [str(f) for f in frozen if not f.is_file()]
    if missing:
        raise TestSetLocked(f"frozen file missing: {', '.join(missing)}")
    sel = read_selection(root)
    p, T = float(sel["dropout_p"]), int(sel["T"])
    headline = headline_dir(root, p)
    seeds = [1] + [int(s) for s in _mc_cfg(cfg)["extra_seeds"]]
    runs = seed_runs(root, p, headline, seeds)
    not_run = [s_ for s_, r in runs.items() if s_ != 1 and not (r / "best.pt").is_file()]
    runs = {s_: r for s_, r in runs.items() if s_ not in not_run}  # seeds 2 and 3 may be missing
    for s_, r in runs.items():
        if not (r / "best.pt").is_file() or _read_json(r / "run.json").get("dropout_p") != p:
            raise ValueError(f"seed {s_}: no checkpoint with dropout_p {p} in {r}")
    score_sel = _read_json(root / "val" / "score_selection.json")
    base_col = chosen_score(_read_json(baseline / "val" / "score_selection.json"))
    cols = {"entropy": chosen_score(score_sel["entropy"]), "variance": chosen_score(score_sel["variance"])}
    guard = TestGuard(frozen, root / "test" / "test_lock.json")
    guard.acquire(rerun_reason, {"stage": "02-test", "p": p, "T": T, "git_sha": _git_sha(),
                                 "runs": {str(k): str(v) for k, v in runs.items()}})
    split, pdir = _split_paths(cfg)
    ds = open_split(split, "test", pdir, guard=guard)
    rows_base = read_rows(baseline / "test" / "per_image_test.csv")
    seed = int(cfg["statistics"]["bootstrap_seed"])
    B = int(cfg["statistics"]["bootstrap_resamples"])
    spread: dict[str, dict] = {}
    result: dict[str, dict] = {}
    rows_head: list[dict] = []
    for s_, r in runs.items():
        pred, refs, _ = _infer(r, cfg, ds, T, device)
        save_prediction(pred, r / "test", "test")
        rows = per_image_rows(pred, refs)
        write_rows(rows, r / "test" / "per_image_test.csv")
        mc, base = _match(rows, rows_base)
        spread[str(s_)] = {k: {q: v for q, v in _stats(mc, c, np.arange(len(mc))).items()}
                           for k, c in cols.items()}
        if s_ == 1:
            rows_head = rows
            result = {k: compare(rows, c, rows_base, base_col, seed, B) for k, c in cols.items()}
        del pred, refs
    ids = [r["image_id"] for r in rows_head]
    losses = [r["loss"] for r in rows_head]
    curve = {"coverage": risk_coverage(losses, losses, ids)[0]}
    for k, c in cols.items():
        curve[f"risk_mc_{k}"] = risk_coverage([r[c] for r in rows_head], losses, ids)[1]
    _, base_m = _match(rows_head, rows_base)
    curve["risk_baseline"] = risk_coverage([r[base_col] for r in base_m], [r["loss"] for r in base_m],
                                           [r["image_id"] for r in base_m])[1]
    curve["risk_random_expected"] = np.full(len(rows_head), random_expected(losses))
    curve["risk_oracle_mc"] = oracle_curve(losses, ids)[1]
    out = root / "test"
    _write_curve(out / "rc_curve_test.csv", curve)
    decisions = {k: decide(v) for k, v in result.items()}
    summary_seeds = {}
    for k in cols:
        for q in ("aurc", "risk80", "risk90", "dice", "nll"):
            v = np.array([spread[s][k][q] for s in spread])
            summary_seeds[f"{q}_{k}"] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                                         "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    _write_json(out / "selective_test.json", {
        "comparison": result, "decisions": decisions, "p": p, "T": T, "scores": cols,
        "baseline_score": base_col, "headline_run": str(headline), "seed_spread": spread,
        "seeds_not_run": not_run, "seed_spread_summary": summary_seeds})
    metrics = {}
    for k, v in result.items():
        for q in ("aurc", "risk80", "risk90", "dice", "nll"):
            metrics[f"delta_{q}_{k}"] = {"value": v[q]["delta"], "ci_low": v[q]["delta_ci"][0],
                                         "ci_high": v[q]["delta_ci"][1]}
        metrics[f"aurc_mc_{k}"] = {"value": v["aurc"]["mc"], "ci_low": v["aurc"]["mc_ci"][0],
                                   "ci_high": v["aurc"]["mc_ci"][1]}
    e = result["entropy"]["aurc"]
    metrics["aurc_baseline"] = {"value": e["baseline"], "ci_low": e["baseline_ci"][0], "ci_high": e["baseline_ci"][1]}
    for s_ in not_run:
        metrics[f"seed_{s_}"] = {"value": None, "ci_low": None, "ci_high": None, "status": "not run"}
    refuted = [k for k, d in decisions.items() if d == "refuted"]
    decision = (f"H02 refuted ({', '.join(refuted)} score)" if refuted
                else "H02 not refuted: MC dropout did not beat the baseline on AURC and risk at 80 % and 90 %")
    head = {"hypothesis": "H02", "decision": decision, "metrics": metrics,
            "cuts": cuts_list(p, T, sel, not_run)}
    _write_json(out / "headline.json", head)
    _write_json(headline / "test" / "headline.json", head)
    _done(root, "test", [root / "selection.json", root / "fallback.json", root / "val" / "score_selection.json"])
    return result


# ---------------------------------------------------------------- stage: figures

def run_figures(root: Path, baseline: Path, out_dir: str | Path | None = None) -> None:
    if str(REPO) not in sys.path:  # the `analysis` package lives in the repo root
        sys.path.insert(0, str(REPO))
    mod = importlib.import_module("analysis.02_mc_dropout")
    out = _resolve(out_dir) if out_dir else REPO / "analysis" / "figures"
    mod.make_figures(Path(root), Path(baseline), out)
    _done(Path(root), "figures", [Path(root) / "test" / "selective_test.json"])
