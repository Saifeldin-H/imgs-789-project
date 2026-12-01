"""Evaluation core (contract A0). Stream A fills the NotImplementedError bodies."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit

from .evaluation.bootstrap import paired_bootstrap
from .evaluation.calibration import brier, pixel_nll, reliability_bins
from .evaluation.overlap import dice, hd95, iou, is_failure
from .evaluation.secondary import accepted_bad_masks, spearman_score_loss
from .evaluation.selective import aurc, oracle_curve, random_expected, risk_at_coverage, risk_coverage
from .predictors.base import Prediction, save_prediction
from .runstatus import write_status
from .uncertainty.entropy import pixel_entropy
from .uncertainty.image_scores import image_scores, map_scores


SCORE_COLS = ["score_mean", "score_fg", "score_band", "score_p95"]
TIE_ORDER = {"mean": 0, "fg": 1, "p95": 2, "band": 3}  # a, b, d, c: simplest first
VAR_COLS = ["var_mean", "var_fg", "var_band", "var_p95"]
HIST_BINS = 4096
BOX_DILATE_PX = 10


def per_image_rows(pred: Prediction, refs: np.ndarray, band_px: int = 5) -> list[dict]:
    """One row per image: columns of 01 plan step 12 item 2, plus nll, brier, plus
    var_mean, var_fg, var_band, var_p95 if `pred.variance` exists. `refs` is (N,H,W) in {0,1}."""
    if len(refs) != len(pred.ids):
        raise ValueError("refs and predictions differ in length")
    rows = []
    for i, iid in enumerate(pred.ids):
        z = pred.logits[i]
        mask = z > 0.0
        ref = np.asarray(refs[i]) > 0
        p = expit(z.astype(np.float64))
        iou_i = iou(mask, ref)
        dice_i = dice(mask, ref)
        row: dict[str, Any] = {
            "image_id": iid, "dice": dice_i, "iou": iou_i, "hd95": hd95(mask, ref),
            "loss": 1.0 - dice_i, "failure": int(is_failure(iou_i)),
            "pred_empty": int(not mask.any()), "ref_empty": int(not ref.any()),
        }
        row.update(image_scores(z, band_px))
        row["nll"] = pixel_nll(p, ref)
        row["brier"] = brier(p, ref)
        if pred.variance is not None:
            row.update(map_scores(pred.variance[i].astype(np.float64), mask, band_px, "var"))
        rows.append(row)
    return rows


def _region_boxes(mask: np.ndarray, ref: np.ndarray) -> tuple[slice, slice] | None:
    union = mask | ref
    if not union.any():
        return None
    ys, xs = np.flatnonzero(union.any(axis=1)), np.flatnonzero(union.any(axis=0))
    h, w = union.shape
    d = BOX_DILATE_PX
    return (slice(max(ys[0] - d, 0), min(ys[-1] + d + 1, h)),
            slice(max(xs[0] - d, 0), min(xs[-1] + d + 1, w)))


class _Acc:
    """Pooled sums for NLL, Brier, ECE and the error AUROC histogram."""

    def __init__(self) -> None:
        self.n = 0
        self.nll = 0.0
        self.brier = 0.0
        self.count = np.zeros(15)
        self.acc = np.zeros(15)
        self.conf = np.zeros(15)
        self.h_err = np.zeros(HIST_BINS)
        self.h_ok = np.zeros(HIST_BINS)

    def add(self, p: np.ndarray, y: np.ndarray, ent: np.ndarray) -> None:
        n = p.size
        self.n += n
        self.nll += pixel_nll(p, y) * n
        self.brier += brier(p, y) * n
        b = reliability_bins(p, y, 15)
        c = b["count"]
        nz = c > 0
        self.count += c
        self.acc[nz] += b["acc"][nz] * c[nz]
        self.conf[nz] += b["conf"][nz] * c[nz]
        err = (p > 0.5) != y
        idx = np.clip((ent / np.log(2.0) * HIST_BINS).astype(np.int64), 0, HIST_BINS - 1)
        self.h_err += np.bincount(idx[err], minlength=HIST_BINS)
        self.h_ok += np.bincount(idx[~err], minlength=HIST_BINS)

    def result(self) -> dict:
        if self.n == 0:
            return {"nll": None, "brier": None, "ece": None, "error_auroc": None, "n_pixels": 0}
        ece_v = float(np.sum(np.abs(self.acc - self.conf)) / self.n)
        pos, neg = self.h_err.sum(), self.h_ok.sum()
        if pos == 0 or neg == 0:
            auc = None
        else:
            below = np.cumsum(self.h_ok) - self.h_ok
            auc = float(np.sum(self.h_err * (below + 0.5 * self.h_ok)) / (pos * neg))
        return {"nll": self.nll / self.n, "brier": self.brier / self.n, "ece": ece_v,
                "error_auroc": auc, "n_pixels": int(self.n)}


def pixel_stats(pred: Prediction, refs: np.ndarray) -> dict:
    """NLL, Brier, ECE (15 bins) for the whole image and for the box of (ref U pred)
    dilated by 10 px, plus pixel error AUROC (pooled; entropy binned in 4096 bins, ties 0.5)."""
    whole, box = _Acc(), _Acc()
    for i in range(len(pred.ids)):
        z = pred.logits[i].astype(np.float64)
        p = expit(z)
        y = np.asarray(refs[i]) > 0
        ent = pixel_entropy(z)
        whole.add(p.ravel(), y.ravel(), ent.ravel())
        sl = _region_boxes(z > 0.0, y)
        if sl is not None:
            box.add(p[sl].ravel(), y[sl].ravel(), ent[sl].ravel())
    return {"image": whole.result(), "box": box.result(),
            "pixel_error_auroc": whole.result()["error_auroc"]}


def _col(rows: list[dict], name: str) -> np.ndarray:
    return np.array([r[name] for r in rows])


def select_score(rows: list[dict], candidates: list[str]) -> dict:
    """Pick the candidate with the lowest val AURC. Tie order: a, b, d, c."""
    losses, ids = _col(rows, "loss").astype(float), _col(rows, "image_id")
    values = {c: aurc(_col(rows, c).astype(float), losses, ids) for c in candidates}

    def key(item: tuple[int, str]) -> tuple[float, int]:
        pos, c = item
        return round(values[c], 12), TIE_ORDER.get(c.rsplit("_", 1)[-1], len(TIE_ORDER) + pos)

    chosen = min(enumerate(candidates), key=key)[1]
    return {"aurc": values, "chosen": chosen, "tie_order": ["mean", "fg", "p95", "band"]}


def _decision(lo: float, hi: float) -> str:
    if lo > 0:
        return "supported: score order beats random order (2.5th percentile of delta > 0)"
    if hi < 0:
        return "refuted: score order is worse than random order (97.5th percentile of delta < 0)"
    return "refuted: the 95% interval of delta includes 0"


def coverage_percent(c: float | int) -> int:
    """Integer percent for coverage_index: 0.8 -> 80, 80 -> 80 (the config lists fractions)."""
    return int(round(c * 100)) if isinstance(c, (float, np.floating)) and c <= 1.0 else int(c)


def selective_report(rows: list[dict], score_col: str, seed: int = 42, B: int = 10000,
                     coverage_points: tuple = (0.8, 0.9)) -> dict:
    """01 plan step 13 item 3, plus Spearman vs 1 - Dice and accepted bad masks
    (IoU < 0.65) at 80 % and 90 % coverage."""
    s = _col(rows, score_col).astype(float)
    loss = _col(rows, "loss").astype(float)
    iou_v = _col(rows, "iou").astype(float)
    ids = _col(rows, "image_id")
    n = len(rows)
    a_score = aurc(s, loss, ids)
    a_rand = random_expected(loss)
    a_orac = float(oracle_curve(loss, ids)[1].mean())

    def delta_stat(idx: np.ndarray) -> float:
        return random_expected(loss[idx]) - aurc(s[idx], loss[idx], ids[idx])

    bs = paired_bootstrap(delta_stat, n, B, seed)
    gap = (a_rand - a_score) / (a_rand - a_orac) if a_rand - a_orac > 0 else None
    rep: dict[str, Any] = {
        "n": n, "score": score_col, "aurc_score": a_score, "aurc_random": a_rand, "aurc_oracle": a_orac,
        "delta": {"value": bs["point"], "ci_low": bs["lo"], "ci_high": bs["hi"]},
        "decision": _decision(bs["lo"], bs["hi"]), "gap_closed": gap,
        "bootstrap_seed": seed, "bootstrap_resamples": B,
        "spearman_score_vs_loss": spearman_score_loss(s, loss),
    }
    for c in (coverage_percent(x) for x in coverage_points):
        rep[f"risk_at_{c}"] = {"score": risk_at_coverage(s, loss, ids, c), "random": a_rand,
                               "oracle": risk_at_coverage(loss, loss, ids, c)}
        rep[f"accepted_bad_masks_{c}"] = accepted_bad_masks(s, iou_v, ids, c)
    return rep


def rc_table(rows: list[dict], score_col: str) -> list[dict]:
    """Rows (k, coverage, risk_baseline, risk_random_expected, risk_oracle) for k = 1..N."""
    s = _col(rows, score_col).astype(float)
    loss = _col(rows, "loss").astype(float)
    ids = _col(rows, "image_id")
    cov, risk = risk_coverage(s, loss, ids)
    _, orac = oracle_curve(loss, ids)
    rand = random_expected(loss)
    return [{"k": k + 1, "coverage": float(cov[k]), "risk_baseline": float(risk[k]),
             "risk_random_expected": rand, "risk_oracle": float(orac[k])} for k in range(len(rows))]


def summary(rows: list[dict], seed: int, B: int) -> dict:
    """Mean of each per-image metric with a paired percentile bootstrap interval."""
    out: dict[str, Any] = {"n": len(rows), "bootstrap_seed": seed, "bootstrap_resamples": B}
    for name, col in (("dice", "dice"), ("iou", "iou"), ("hd95", "hd95"), ("failure_rate", "failure"),
                      ("nll", "nll"), ("brier", "brier")):
        if col not in rows[0]:
            continue
        v = _col(rows, col).astype(float)
        bs = paired_bootstrap(lambda idx, v=v: v[idx].mean(), len(v), B, seed)
        out[name] = {"value": bs["point"], "ci_low": bs["lo"], "ci_high": bs["hi"]}
    return out


def _stat_mean(cols: dict, col: str) -> float:
    return float(cols[col].mean())


def _stat_aurc(cols: dict, col: str) -> float:
    return aurc(cols[col], cols["loss"], cols["image_id"])


def _stat_risk(c: int) -> Callable:
    return lambda cols, col: risk_at_coverage(cols[col], cols["loss"], cols["image_id"], c)


NAMED_STATS: dict[str, Callable] = {"mean": _stat_mean, "aurc": _stat_aurc,
                                    "risk80": _stat_risk(80), "risk90": _stat_risk(90)}


def paired_delta(rows_a: list[dict], col_a: str, rows_b: list[dict], col_b: str,
                 stat: Callable | str, seed: int, B: int, groups: list | None = None) -> dict:
    """Paired bootstrap of stat(a) - stat(b). Rows match on `image_id`.

    `stat` is a name ("mean", "aurc", "risk80", "risk90") or a callable `f(cols, col) -> float`,
    where `cols` maps a column name to a NumPy array of the resampled rows. "aurc" and "risk*"
    treat `col` as the score and use the `loss` column. `groups` has one label per row of
    `rows_a` (in its given order); whole groups are resampled. Both tables are sorted by
    image_id (stable), so repeated ids (06 conditions) pair in order.
    """
    fn = NAMED_STATS[stat] if isinstance(stat, str) else stat
    oa = np.argsort(_col(rows_a, "image_id").astype(str), kind="stable")
    ob = np.argsort(_col(rows_b, "image_id").astype(str), kind="stable")
    ca = {k: _col(rows_a, k)[oa] for k in rows_a[0]}
    cb = {k: _col(rows_b, k)[ob] for k in rows_b[0]}
    if len(oa) != len(ob) or not np.array_equal(ca["image_id"], cb["image_id"]):
        raise ValueError("the two tables must hold the same image_ids")
    g = None if groups is None else np.asarray(groups)[oa]

    def delta(idx: np.ndarray) -> float:
        return fn({k: v[idx] for k, v in ca.items()}, col_a) - fn({k: v[idx] for k, v in cb.items()}, col_b)

    bs = paired_bootstrap(delta, len(oa), B, seed, g)
    return {"value": bs["point"], "ci_low": bs["lo"], "ci_high": bs["hi"], "n": len(oa),
            "bootstrap_seed": seed, "bootstrap_resamples": B}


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


# ---------------------------------------------------------------- command line (scripts/evaluate.py)

REPO = Path(__file__).resolve().parents[2]
HYPOTHESIS = "H01"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def _headline(sel: dict, summ: dict) -> dict:
    d = sel["delta"]
    metrics = {
        "aurc_entropy": {"value": sel["aurc_score"], "ci_low": None, "ci_high": None},
        "aurc_random": {"value": sel["aurc_random"], "ci_low": None, "ci_high": None},
        "aurc_oracle": {"value": sel["aurc_oracle"], "ci_low": None, "ci_high": None},
        "delta_aurc_random_minus_entropy": d,
        "gap_closed": {"value": sel["gap_closed"], "ci_low": None, "ci_high": None},
        "risk_at_80": {"value": sel["risk_at_80"]["score"], "ci_low": None, "ci_high": None},
        "risk_at_90": {"value": sel["risk_at_90"]["score"], "ci_low": None, "ci_high": None},
    }
    for k in ("dice", "iou", "hd95", "failure_rate"):
        metrics[k] = summ[k]
    return {"hypothesis": HYPOTHESIS, "decision": sel["decision"], "metrics": metrics, "cuts": []}


def resolve_run(run: str | Path, results_root: str | Path | None = None) -> Path:
    """Map a run path to the results root (`--results-root`, else env RESULTS_ROOT, else unchanged).

    A relative path that starts with `results/` has that prefix replaced by the root.
    """
    root = results_root or os.environ.get("RESULTS_ROOT")
    p = Path(run)
    if not root or p.is_absolute():
        return p
    parts = p.parts
    return Path(root).joinpath(*(parts[1:] if parts and parts[0] == "results" else parts))


def main(argv: list[str] | None = None) -> int:
    """Run one evaluation stage and keep `<run>/<split>/status.json` up to date."""
    ap = _parser()
    a = ap.parse_args(argv)
    out = resolve_run(a.run, a.results_root) / a.split
    refusal = _refuse_val_rerun(a, out)
    if refusal:
        print(f"ERROR: {refusal}", file=sys.stderr)
        return 2
    (out / f"{a.split}.done.json").unlink(missing_ok=True)  # no stale marker while this stage runs
    write_status(out, state="running", stage="start", exit_code=None, error=None)
    try:
        code = _evaluate(a)
    except BaseException as e:  # noqa: BLE001 - record the failure, then re-raise
        write_status(out, state="failed", exit_code=1, error=f"{type(e).__name__}: {e}")
        raise
    write_status(out, state="done" if code == 0 else "failed", exit_code=code,
                 **({} if code == 0 else {"error": f"exit code {code}"}))
    return code


def _refuse_val_rerun(a: argparse.Namespace, out: Path) -> str | None:
    """The val stage must not overwrite a frozen selection or run after the test set was used."""
    if a.split != "val":
        return None
    if (out.parent / "test" / "test_lock.json").exists():
        return "the test set was already used; the validation outputs are frozen"
    if (out / "score_selection.json").exists() and not a.rerun_reason:
        return "val/score_selection.json exists (frozen score); give --rerun-reason to redo the val stage"
    return None


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate one run on the val or test split (01 plan steps 12-13).")
    ap.add_argument("--method", choices=["deterministic"], default="deterministic")
    ap.add_argument("--run", required=True, help="run directory with best.pt and config_resolved.yaml")
    ap.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else results/")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--device", default=None, help="default: train.device of the run config")
    ap.add_argument("--num-workers", type=int, default=2)
    return ap


def _evaluate(a: argparse.Namespace) -> int:
    import torch
    import yaml
    from torch.utils.data import DataLoader

    from .data.dataset import processed_dir
    from .guard import TestGuard, TestSetLocked, open_split
    from .predictors import get_predictor

    run = resolve_run(a.run, a.results_root)
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    out = run / a.split
    split_csv, root = _resolve(cfg["data"]["split_file"]), processed_dir(cfg["data"]["root"])
    ckpt = run / "best.pt"
    sel_path = run / "val" / "score_selection.json"
    seed, B = int(cfg["statistics"]["bootstrap_seed"]), int(cfg["statistics"]["bootstrap_resamples"])
    band_px = int(cfg["scores"]["boundary_band_px"])
    t0 = time.time()

    guard = None
    if a.split == "test":
        # The guard runs before any test image is opened (design S7 "Test discipline").
        guard = TestGuard([sel_path, ckpt], out / "test_lock.json")
        info: dict[str, Any] = {"git_sha": _git_sha(), "checkpoint_sha256": _sha256(ckpt) if ckpt.is_file() else None,
                                "chosen_score": None}
        try:
            # Checks before acquire: a failed check must not write the lock.
            if sel_path.is_file() and ckpt.is_file():
                sel = json.loads(sel_path.read_text(encoding="utf-8"))
                if sel.get("chosen") not in SCORE_COLS:
                    raise TestSetLocked(f"score_selection.json has an unknown chosen score: {sel.get('chosen')!r}")
                if sel.get("checkpoint_sha256") not in (None, info["checkpoint_sha256"]):
                    raise TestSetLocked("best.pt does not match the checkpoint of score_selection.json")
                info["chosen_score"] = sel["chosen"]
            guard.acquire(a.rerun_reason, info)
        except TestSetLocked as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2

    write_status(out, stage="inference")
    ds = open_split(split_csv, a.split, root, guard)
    loader = DataLoader(ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=False,
                        num_workers=a.num_workers)
    device = torch.device(a.device or cfg["train"].get("device", "mps"))
    predictor = get_predictor(a.method, ckpt=ckpt, cfg=cfg)
    pred = predictor.predict(loader, device)
    refs = np.stack([ds.load(i)[1] for i in range(len(ds))]).astype(np.uint8)
    t_inf = time.time() - t0

    write_status(out, stage="metrics")
    save_prediction(pred, out, a.split)
    rows = per_image_rows(pred, refs, band_px)
    write_rows(rows, out / f"per_image_{a.split}.csv")
    ps = pixel_stats(pred, refs)
    _write_json(out / f"pixel_stats_{a.split}.json", ps)
    inputs = {"best.pt": info["checkpoint_sha256"] if a.split == "test" else _sha256(ckpt),
              "split_csv": _sha256(split_csv)}

    t1 = time.time()
    if a.split == "val":
        res = select_score(rows, SCORE_COLS)
        res.update({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": _git_sha(),
                    "checkpoint_sha256": inputs["best.pt"], "n": len(rows)})
        _write_json(out / "score_selection.json", res)
        print(f"val AURC {res['aurc']}; chosen {res['chosen']}")
    else:
        chosen = info["chosen_score"]
        rep = selective_report(rows, chosen, seed, B, tuple(cfg["metrics"]["selective"]["coverage_points"]))
        summ = summary(rows, seed, B)
        summ["pixel_stats"] = ps
        write_rows(rc_table(rows, chosen), out / "rc_curve_test.csv")
        _write_json(out / "selective_test.json", rep)
        _write_json(out / "summary_test.json", summ)
        _write_json(out / "headline.json", _headline(rep, summ))
        _write_json(out / "eval_timing.json", {"inference_seconds": round(t_inf, 2),
                                               "bootstrap_seconds": round(time.time() - t1, 2)})
        print(f"test decision: {rep['decision']}")
    inputs["score_selection.json"] = _sha256(sel_path) if sel_path.is_file() else None
    write_done_marker(out, a.split, {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": _git_sha(),
                                     "inputs_sha256": inputs, "n": len(rows)})
    return 0
