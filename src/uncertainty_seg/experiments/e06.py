"""Experiment 06: corruption robustness (stages `thresholds`, `test`, `figures`).

No training. Frozen models and temperatures of experiments 01-04 are read by file only.
Test images are opened only through `guard.open_split` after `TestGuard.acquire`.

Assumed file formats of other streams (listed in the stream D report):
  - `04-temperature-scaling/tau.json`: {"deterministic": tau, "mc_dropout": tau, "ensemble": tau}
    (a value may also be {"tau": x}).
  - `04-temperature-scaling/val/score_selection.json`: {"<method>": "<score column>"}
    (a value may also be {"chosen": "<score column>"}).
  - `02-.../selection.json`: {"p": 0.5, "T": 20}. `03-.../ensemble_size.json`: {"M": 5}.
  - Method dirs: 01 `seed1`, 02 `p<p>/seed1`, 03 `ensemble_m<M>`, with `val/` and `test/` logits files.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.corruptions import CorruptedTestDataset
from ..data.dataset import processed_dir
from ..evaluate import per_image_rows, read_rows, write_done_marker, write_rows
from ..evaluation.bootstrap import paired_bootstrap
from ..evaluation.selective import coverage_index
from ..guard import TestGuard, TestSetLocked, open_split
from ..predictors import get_predictor, load_prediction
from ..predictors.base import Prediction
from ..runstatus import write_status

METHODS = ("deterministic", "mc_dropout", "ensemble")
BASE, OTHER = "deterministic", "ensemble"  # H06 gap = AURC(baseline) - AURC(ensemble)
EXP = "06-corruption-robustness"
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve(path: str | Path) -> Path:
    """Relative paths are relative to the repository root, so the CWD does not matter."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


# ---------------------------------------------------------------- run status

@contextlib.contextmanager
def tracked(run_dir: str | Path, stage: str):
    """status.json: running at start, then done (exit 0) or failed (error text, exit code)."""
    # Fresh identity fields: one status.json is shared by the three stages of this experiment.
    write_status(run_dir, command=" ".join(sys.argv), git_sha=git_sha(), host=socket.gethostname(),
                 pid=os.getpid(), start_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), state="running",
                 exit_code=None, error=None, stage=stage)
    try:
        yield
    except BaseException as e:  # noqa: BLE001 - record every failure, then re-raise
        code = 2 if isinstance(e, TestSetLocked) else (e.code if isinstance(e, SystemExit) and isinstance(e.code, int) else 1)
        write_status(run_dir, state="failed", exit_code=code, error=f"{type(e).__name__}: {e}")
        raise
    write_status(run_dir, state="done", exit_code=0, stage=stage)


# ---------------------------------------------------------------- small helpers

def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _num(v: Any) -> float:
    return float(v["tau"] if isinstance(v, dict) else v)


def _chosen(v: Any) -> str:
    return str(v["chosen"] if isinstance(v, dict) else v)


def apply_tau(logits: np.ndarray, tau: float) -> np.ndarray:
    """Temperature scaling of logit(p-bar): z / tau (same rule as experiment 04)."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    return (np.asarray(logits, dtype=np.float32) / np.float32(tau)).astype(np.float32)


def condition_name(ctype: str | None, severity: int | None) -> str:
    return "clean" if ctype is None else f"{ctype}_s{severity}"


def conditions(cfg: dict) -> list[tuple[str, int]]:
    n1 = cfg["run"]
    return [(t, int(s)) for t in n1["types"] for s in n1["severities"]]


# ---------------------------------------------------------------- paths

class Paths:
    def __init__(self, cfg: dict, results_root: str | Path | None = None):
        # --results-root, else env RESULTS_ROOT, else results/
        self.root = resolve(results_root or os.environ.get("RESULTS_ROOT") or "results")
        self.out = self.root / EXP
        self.cfg = cfg

    def tau(self) -> Path:
        return self.root / self.cfg["inputs"]["tau"]

    def score_selection(self) -> Path:
        return self.root / self.cfg["inputs"]["score_selection"]

    def thresholds(self) -> Path:
        return self.out / "thresholds.json"

    def lock(self) -> Path:
        return self.out / "test" / "test_lock.json"

    def method_dir(self, method: str) -> Path:
        inp = self.cfg["inputs"]
        if method == "deterministic":
            return self.root / inp["deterministic"]["run"]
        if method == "mc_dropout":
            sel = _read_json(self.root / inp["mc_dropout"]["selection"])
            # headline_dir (written by stream B): chosen seed-1 run, relative to the 02 root
            rel = sel.get("headline_dir") or f"p{float(sel['p']):g}/seed1"
            return self.root / inp["mc_dropout"]["root"] / rel
        return self.root / inp["ensemble"]["root"] / f"ensemble_m{self.ensemble_size()}"

    def ensemble_size(self) -> int:
        return int(_read_json(self.root / self.cfg["inputs"]["ensemble"]["size"])["M"])

    def ensemble_members(self) -> list[Path]:
        root = self.root / self.cfg["inputs"]["ensemble"]["root"]
        return [self.method_dir("deterministic")] + [root / f"seed{k}" for k in range(2, self.ensemble_size() + 1)]


def _done_info(files: list[Path], extra: dict | None = None) -> dict:
    info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": git_sha(),
            "inputs_sha256": {str(p): sha256_file(p) for p in files if Path(p).is_file()}}
    info.update(extra or {})
    return info


# ---------------------------------------------------------------- threshold transfer

def threshold_at_coverage(scores: np.ndarray, ids: list[str], coverage_percent: int) -> float:
    """Score of the k-th accepted image, k = coverage_index(c, N); accept score <= threshold."""
    k = coverage_index(coverage_percent, len(scores))
    return float(np.sort(np.asarray(scores, dtype=np.float64))[k - 1])


def fixed_threshold_stats(scores: np.ndarray, losses: np.ndarray, threshold: float) -> dict:
    """Coverage and risk achieved when the clean-val threshold is applied unchanged."""
    acc = np.asarray(scores, dtype=np.float64) <= threshold
    n_acc = int(acc.sum())
    return {"coverage": float(acc.mean()), "n_accepted": n_acc,
            "risk": float(np.mean(np.asarray(losses)[acc])) if n_acc else float("nan")}


# ---------------------------------------------------------------- aurc and H06 bootstrap

def _aurc_idx(score: np.ndarray, loss: np.ndarray, id_rank: np.ndarray, idx: np.ndarray) -> float:
    order = np.lexsort((id_rank[idx], score[idx]))
    risk = np.cumsum(loss[idx][order]) / np.arange(1, len(idx) + 1)
    return float(risk.mean())


def aurc_of(table: dict[str, np.ndarray]) -> float:
    n = len(table["loss"])
    return _aurc_idx(table["score"], table["loss"], table["id_rank"], np.arange(n))


def gap_stat(tabs: dict[str, dict[str, np.ndarray]], base_key, other_key) -> Callable[[np.ndarray], float]:
    b, o = tabs[base_key], tabs[other_key]
    return lambda idx: (_aurc_idx(b["score"], b["loss"], b["id_rank"], idx)
                        - _aurc_idx(o["score"], o["loss"], o["id_rank"], idx))


def h06_metrics(data: dict[tuple[str, str], dict[str, np.ndarray]], cfg: dict, B: int, seed: int) -> dict:
    """Bootstrap the AURC gap (baseline - ensemble) per condition and its change from clean.

    One bootstrap draw resamples images; every condition of a drawn image enters the
    same draw, so all conditions of an image stay together (S7)."""
    metrics: dict[str, dict] = {}
    n = len(data[("clean", BASE)]["loss"])
    clean = gap_stat({"b": data[("clean", BASE)], "o": data[("clean", OTHER)]}, "b", "o")
    r = paired_bootstrap(clean, n, B, seed)
    metrics["gap_clean"] = {"value": r["point"], "ci_low": r["lo"], "ci_high": r["hi"]}
    for t, s in conditions(cfg):
        name = condition_name(t, s)
        g = gap_stat({"b": data[(name, BASE)], "o": data[(name, OTHER)]}, "b", "o")

        def diff(idx, g=g):
            return g(idx) - clean(idx)

        r = paired_bootstrap(diff, n, B, seed)
        metrics[f"gap_change_{name}"] = {"value": r["point"], "ci_low": r["lo"], "ci_high": r["hi"]}
    return metrics


def h06_decision(metrics: dict, cfg: dict) -> str:
    """README 'Refuted if': for at least 3 of 4 types the gap at the top severity is not larger
    than the clean gap (the 95 % interval of the change does not lie above 0)."""
    sev = int(cfg["run"]["h06_severity"])
    types = cfg["run"]["types"]
    larger = [t for t in types if metrics[f"gap_change_{condition_name(t, sev)}"]["ci_low"] > 0]
    not_larger = len(types) - len(larger)
    verdict = "refuted" if not_larger >= 3 else "not refuted"
    return (f"H06 {verdict}: the gap at severity {sev} is larger than the clean gap for "
            f"{len(larger)} of {len(types)} types ({', '.join(larger) or 'none'}).")


# ---------------------------------------------------------------- inference

def _table(rows: list[dict], score_col: str) -> dict[str, np.ndarray]:
    rows = sorted(rows, key=lambda r: str(r["image_id"]))
    ids = np.asarray([str(r["image_id"]) for r in rows])
    rank = np.empty(len(ids), dtype=np.int64)
    rank[np.argsort(ids, kind="stable")] = np.arange(len(ids))
    return {"ids": ids, "id_rank": rank,
            "score": np.asarray([r[score_col] for r in rows], dtype=np.float64),
            "loss": np.asarray([r["loss"] for r in rows], dtype=np.float64),
            "dice": np.asarray([r["dice"] for r in rows], dtype=np.float64)}


def refs_of(ds) -> np.ndarray:
    """Reference masks (N, H, W) of a guarded dataset, in dataset order."""
    return np.stack([ds.load(i)[1] for i in range(len(ds))]).astype(np.uint8)


def make_predictor(paths: Paths, cfg_models: dict, method: str, factory: Callable = get_predictor):
    """Build a predictor from a frozen run (checkpoints are read by file only)."""
    inp = paths.cfg["inputs"]
    if method == "deterministic":
        return factory("deterministic", ckpt=paths.method_dir(method) / "best.pt", cfg=cfg_models[method])
    if method == "mc_dropout":
        sel = _read_json(paths.root / inp["mc_dropout"]["selection"])
        return factory("mc_dropout", ckpt=paths.method_dir(method) / "best.pt", cfg=cfg_models[method],
                       T=int(sel["T"]))
    return factory("ensemble", ckpts=[d / "best.pt" for d in paths.ensemble_members()],
                   cfg=cfg_models[method])


def _model_cfgs(paths: Paths) -> dict[str, dict]:
    from ..config import load_config
    inp = paths.cfg["inputs"]
    cfgs = {m: load_config(resolve(inp[m]["config"])) for m in METHODS}
    p = _read_json(paths.root / inp["mc_dropout"]["selection"]).get("p")
    if p is not None:
        cfgs["mc_dropout"].setdefault("model", {})["dropout_p"] = float(p)
    return cfgs


def _loader(ds, cfg: dict, batch: int | None = None) -> DataLoader:
    return DataLoader(ds, batch_size=batch or int(cfg["run"]["batch_size"]), shuffle=False, num_workers=0)


def _read_scores(tau_path: Path, sel_path: Path) -> tuple[dict, dict]:
    tau, sel = _read_json(tau_path), _read_json(sel_path)
    return ({m: _num(tau[m]) for m in METHODS}, {m: _chosen(sel[m]) for m in METHODS})


# ---------------------------------------------------------------- stage: thresholds

def run_thresholds(cfg: dict, results_root: str | Path | None = None) -> dict:
    with tracked(Paths(cfg, results_root).out, "thresholds"):
        (Paths(cfg, results_root).out / "thresholds.done.json").unlink(missing_ok=True)  # stale marker
        return _thresholds(cfg, results_root)


def _thresholds(cfg: dict, results_root: str | Path | None) -> dict:
    """Val only. For each method: calibrated clean-val image scores, threshold at 80 % coverage."""
    paths = Paths(cfg, results_root)
    taus, cols = _read_scores(paths.tau(), paths.score_selection())
    dcfg = cfg["data"]
    refs = None
    cov = int(cfg["run"]["fixed_threshold_coverage_percent"])
    out: dict[str, Any] = {"coverage_percent": cov, "methods": {}}
    for m in METHODS:
        pred = load_prediction(paths.method_dir(m) / "val", "val")
        if refs is None:
            ds = open_split(resolve(dcfg["split_file"]), "val", processed_dir(resolve(dcfg["root"])))
            refs = refs_of(ds)
        if list(ds.ids) != list(pred.ids):
            raise ValueError(f"val ids of {m} differ from the split order")
        cal = Prediction(ids=pred.ids, logits=apply_tau(pred.logits, taus[m]), variance=pred.variance)
        rows = per_image_rows(cal, refs, int(cfg["scores"]["boundary_band_px"]))
        tab = _table(rows, cols[m])
        thr = threshold_at_coverage(tab["score"], list(tab["ids"]), cov)
        stats = fixed_threshold_stats(tab["score"], tab["loss"], thr)
        out["methods"][m] = {"tau": taus[m], "score": cols[m], "threshold": thr,
                             "val_coverage": stats["coverage"], "val_risk": stats["risk"], "n": len(rows)}
    out["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_json(paths.thresholds(), out)
    write_done_marker(paths.out, "thresholds",
                      _done_info([paths.tau(), paths.score_selection(), paths.thresholds()]))
    return out


# ---------------------------------------------------------------- stage: test

def _union_rows(rows: list[dict]) -> list[dict]:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    return [{k: r.get(k, float("nan")) for k in keys} for r in rows]


def run_test(cfg: dict, results_root: str | Path | None = None, rerun_reason: str | None = None,
             device: str = "cpu", B: int | None = None, predictor_factory: Callable = get_predictor) -> dict:
    with tracked(Paths(cfg, results_root).out, "test"):
        return _test(cfg, results_root, rerun_reason, device, B, predictor_factory)


def _test(cfg: dict, results_root, rerun_reason, device, B, predictor_factory) -> dict:
    """Corrupted test conditions. Raises TestSetLocked (exit 2) before any test image is read."""
    paths = Paths(cfg, results_root)
    frozen = [paths.tau(), paths.thresholds()]
    for p in frozen:
        if not p.is_file():
            raise TestSetLocked(f"frozen file missing: {p}")
    # Non-test inputs next, so a missing checkpoint does not use up the lock.
    thr = _read_json(paths.thresholds())["methods"]
    taus, _ = _read_scores(paths.tau(), paths.score_selection())
    cfgs = _model_cfgs(paths)
    for m in METHODS:
        cks = [d / "best.pt" for d in paths.ensemble_members()] if m == "ensemble" else [paths.method_dir(m) / "best.pt"]
        for c in cks:
            if not c.is_file():
                raise FileNotFoundError(c)
    # Test-side inputs next, still before the lock: saved clean logits and the threshold methods.
    missing_m = [m for m in METHODS if m not in thr]
    if missing_m:
        raise ValueError(f"thresholds.json has no entry for: {missing_m}")
    for m in METHODS:
        for name in ("logits_test.npy", "ids_test.txt"):
            if not (paths.method_dir(m) / "test" / name).is_file():
                raise FileNotFoundError(paths.method_dir(m) / "test" / name)
    preds = {m: make_predictor(paths, cfgs, m, predictor_factory) for m in METHODS}

    guard = TestGuard(frozen, paths.lock())
    guard.acquire(rerun_reason, {"stage": "06-test", "git_sha": git_sha(),
                                 "frozen_sha256": {str(p): sha256_file(p) for p in frozen}})
    (paths.out / "test.done.json").unlink(missing_ok=True)  # the guard let this run start: drop the old marker
    dcfg = cfg["data"]
    proc = processed_dir(resolve(dcfg["root"]))
    split_file = resolve(dcfg["split_file"])
    dev = torch.device(device)
    band = int(cfg["scores"]["boundary_band_px"])
    cov = int(cfg["run"]["fixed_threshold_coverage_percent"])
    test_dir = paths.out / "test"
    base_ds = open_split(split_file, "test", proc, guard)
    refs = refs_of(base_ds)

    data: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    summary: dict[str, Any] = {"coverage_percent": cov, "conditions": {}}
    plan: list[tuple[str, tuple[str, int] | None]] = [("clean", None)] + \
        [(condition_name(t, s), (t, s)) for t, s in conditions(cfg)]
    for name, cond in plan:
        cond_rows: list[dict] = []
        summary["conditions"][name] = {}
        write_status(paths.out, stage=f"test:{name}", conditions_done=len(summary["conditions"]) - 1,
                     conditions_total=len(plan))
        for m in METHODS:
            if cond is None:  # clean: saved test logits of experiments 01-03
                pred = load_prediction(paths.method_dir(m) / "test", "test")
                if list(pred.ids) != list(base_ds.ids):
                    raise ValueError(f"test ids of {m} differ from the split order")
            else:
                ds = CorruptedTestDataset(open_split(split_file, "test", proc, guard), *cond)
                pred = preds[m].predict(_loader(ds, cfg), dev)
            cal = Prediction(ids=pred.ids, logits=apply_tau(pred.logits, taus[m]), variance=pred.variance)
            rows = per_image_rows(cal, refs, band)
            col = thr[m]["score"]
            tab = _table(rows, col)
            data[(name, m)] = tab
            st = fixed_threshold_stats(tab["score"], tab["loss"], thr[m]["threshold"])
            summary["conditions"][name][m] = {"aurc": aurc_of(tab), "mean_dice": float(tab["dice"].mean()),
                                              "mean_loss": float(tab["loss"].mean()), **st}
            for r in rows:
                r.update({"method": m, "condition": name, "score_value": r[col],
                          "accepted": int(r[col] <= thr[m]["threshold"])})
            cond_rows += rows
            del pred, cal, rows  # logits of this method are dropped before the next one
        write_rows(_union_rows(cond_rows), test_dir / (f"per_image_{name}.csv"))
    metrics = h06_metrics(data, cfg, B or int(cfg["statistics"]["bootstrap_resamples"]),
                          int(cfg["statistics"]["bootstrap_seed"]))
    summary["h06"] = metrics
    summary["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_json(test_dir / "summary.json", summary)
    headline = {"hypothesis": "H06", "decision": h06_decision(metrics, cfg), "metrics": metrics,
                "cuts": [f"severities {cfg['run']['severities']}", "MC dropout seed 1 only"]}
    _write_json(test_dir / "headline.json", headline)
    write_done_marker(paths.out, "test", _done_info(frozen + [test_dir / "summary.json"]))
    return headline


# ---------------------------------------------------------------- stage: figures

def run_figures(cfg: dict, results_root: str | Path | None = None, fig_dir: str | Path = "analysis/figures") -> list[str]:
    with tracked(Paths(cfg, results_root).out, "figures"):
        (Paths(cfg, results_root).out / "figures.done.json").unlink(missing_ok=True)  # stale marker
        return _figures(cfg, results_root, fig_dir)


def _figures(cfg: dict, results_root, fig_dir) -> list[str]:
    import importlib
    paths = Paths(cfg, results_root)
    mod = importlib.import_module("analysis.06_corruption")
    made = mod.make_figures(paths.out / "test" / "summary.json", Path(fig_dir), list(cfg["run"]["types"]))
    write_done_marker(paths.out, "figures", _done_info([paths.out / "test" / "summary.json"],
                                                       {"figures": [str(p) for p in made]}))
    return [str(p) for p in made]
