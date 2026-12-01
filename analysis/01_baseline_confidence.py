"""Experiment 01 figure, table and per-image CSV (plan step 14).

Usage: uv run --frozen python -m analysis.01_baseline_confidence --run results/01-baseline-confidence/seed1
       uv run --frozen python -m analysis.01_baseline_confidence --from-csv analysis/data/01-per-image-test.csv --out DIR
(`python -m` cannot import a module name that starts with a digit by `import`, but it runs one by name.)
Reads `results/` only. Both modes round the per-image data to 6 decimals before any statistic,
so the table from `--run` and from `--from-csv` is byte-identical.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from uncertainty_seg.evaluate import (rc_table, read_rows, resolve_run, selective_report, summary,
                                      write_done_marker, write_rows)
from uncertainty_seg.runstatus import write_status

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # also run as a plain script
    sys.path.insert(0, str(REPO))

from analysis._common import plot_risk_coverage, write_table

BASE_COLS = ["image_id", "dice", "iou", "hd95", "loss", "failure", "pred_empty", "ref_empty"]
SEED, B = 42, 10000


def _round_rows(rows: list[dict], score_col: str) -> list[dict]:
    keep = BASE_COLS + [score_col]
    out = [{k: (round(float(r[k]), 6) if isinstance(r[k], float) else r[k]) for k in keep} for r in rows]
    return sorted(out, key=lambda r: r["image_id"])


def _score_col(rows: list[dict]) -> str:
    cols = [k for k in rows[0] if k.startswith("score_")]
    if len(cols) != 1:
        raise ValueError(f"expected exactly one score_* column, found {cols}")
    return cols[0]


def build_table(rows: list[dict], score_col: str, seed: int = SEED, b: int = B) -> list[dict]:
    rep = selective_report(rows, score_col, seed, b)
    summ = summary(rows, seed, b)
    t: list[dict] = []

    def add(name: str, v, lo=None, hi=None) -> None:
        t.append({"quantity": name, "value": v, "ci_low": lo, "ci_high": hi})

    for k, label in (("dice", "Dice"), ("iou", "IoU"), ("hd95", "HD95 (px)"), ("failure_rate", "Failure rate (IoU < 0.65)")):
        s = summ[k]
        add(label, s["value"], s["ci_low"], s["ci_high"])
    add("AURC entropy score", rep["aurc_score"])
    add("AURC random", rep["aurc_random"])
    add("AURC oracle", rep["aurc_oracle"])
    for c in (80, 90):
        r = rep[f"risk_at_{c}"]
        add(f"Risk at {c}% coverage, entropy score", r["score"])
        add(f"Risk at {c}% coverage, random", r["random"])
        add(f"Risk at {c}% coverage, oracle", r["oracle"])
    d = rep["delta"]
    add("Delta = AURC random - AURC entropy", d["value"], d["ci_low"], d["ci_high"])
    add("Gap closed", rep["gap_closed"])
    add("Spearman rho (score, 1 - Dice)", rep["spearman_score_vs_loss"])
    for c in (80, 90):
        add(f"Accepted bad masks at {c}% coverage (count)", rep[f"accepted_bad_masks_{c}"]["count"])
    t.append({"quantity": "Decision", "value": rep["decision"], "ci_low": None, "ci_high": None})
    return t


def make_figure(rows: list[dict], score_col: str, out_stem: Path) -> None:
    rc = rc_table(rows, score_col)
    cov = np.array([r["coverage"] for r in rc])
    risk = {k: np.array([r[k] for r in rc]) for k in ("risk_baseline", "risk_random_expected", "risk_oracle")}
    rep = selective_report(rows, score_col, SEED, 100)  # AURC values only; the bootstrap is not used here
    curves = {"Baseline entropy": (cov, risk["risk_baseline"]), "Random (expected)": (cov, risk["risk_random_expected"]),
              "Oracle": (cov, risk["risk_oracle"])}
    aurc = {"Baseline entropy": rep["aurc_score"], "Random (expected)": rep["aurc_random"], "Oracle": rep["aurc_oracle"]}
    plot_risk_coverage(curves, aurc, out_stem)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def val_boundary_maps(run: Path, out_stem: Path) -> bool:
    """Boundary maps for the best, median and worst val image. Reads val data only."""
    import yaml
    from analysis.boundary_maps import plot_boundary_maps
    from uncertainty_seg.data.dataset import IsicDataset, processed_dir
    from uncertainty_seg.predictors.base import load_prediction

    if not (run / "val" / "logits_val.npy").is_file():
        return False
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    pred = load_prediction(run / "val", "val")
    rows = {r["image_id"]: r for r in read_rows(run / "val" / "per_image_val.csv")}
    split = Path(cfg["data"]["split_file"])
    split = split if split.is_absolute() else REPO / split
    ds = IsicDataset(split, "val", processed_dir(cfg["data"]["root"]), ids=list(pred.ids))
    refs = np.stack([ds.load(i)[1] for i in range(len(ds))])
    dice = np.array([rows[i]["dice"] for i in pred.ids])
    plot_boundary_maps(pred.logits, pred.variance, refs, list(pred.ids), dice, out_stem)
    return True


def main(argv: list[str] | None = None) -> int:
    """With --run, keep `<run>/figures/status.json` up to date and write `<run>/01-figures.done.json` at the end."""
    a = _parser().parse_args(argv)
    run = resolve_run(a.run, a.results_root) if a.run else None
    if run is None:
        return _build(a, None)
    sdir = run / "figures"   # own status dir: never the training run's status.json
    (run / "01-figures.done.json").unlink(missing_ok=True)  # no stale marker while this stage runs
    write_status(sdir, state="running", stage="figures", exit_code=None, error=None)
    try:
        code = _build(a, run)
    except BaseException as e:  # noqa: BLE001 - record the failure, then re-raise
        write_status(sdir, state="failed", exit_code=1, error=f"{type(e).__name__}: {e}")
        raise
    write_status(sdir, state="done" if code == 0 else "failed", exit_code=code)
    return code


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run directory, for example results/01-baseline-confidence/seed1")
    g.add_argument("--from-csv", help="analysis/data/01-per-image-test.csv")
    ap.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else results/")
    ap.add_argument("--out", default=str(REPO / "analysis" / "figures"))
    ap.add_argument("--data-out", default=str(REPO / "analysis" / "data" / "01-per-image-test.csv"),
                    help="where --run copies the per-image CSV (D12 option A)")
    ap.add_argument("--resamples", type=int, default=B)
    return ap


def _build(a: argparse.Namespace, run: Path | None) -> int:
    out = Path(a.out)
    inputs: dict[str, str] = {}
    if run is not None:
        src = run / "test" / "per_image_test.csv"
        sel = json.loads((run / "val" / "score_selection.json").read_text(encoding="utf-8"))
        score_col = sel["chosen"]
        rows = _round_rows(read_rows(src), score_col)
        write_rows(rows, a.data_out)
        inputs[str(src)] = _sha256(src)
    else:
        src = Path(a.from_csv)
        rows = read_rows(src)
        score_col = _score_col(rows)
        rows = _round_rows(rows, score_col)
        inputs[str(src)] = _sha256(src)
    write_table(build_table(rows, score_col, SEED, a.resamples), out / "01-metrics-table")
    make_figure(rows, score_col, out / "01-risk-coverage-clean-test")
    if run is not None and val_boundary_maps(run, out / "01-boundary-maps"):
        inputs["val logits"] = _sha256(run / "val" / "logits_val.npy")
    if run is not None:
        write_done_marker(run, "01-figures", {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_sha": _git_sha(),
                                              "inputs_sha256": inputs})
    return 0


if __name__ == "__main__":
    sys.exit(main())
