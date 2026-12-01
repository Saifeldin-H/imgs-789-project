"""Experiment 03 figure and table: risk-coverage of baseline, MC dropout and ensemble (M and 3).

Usage: uv run python -m analysis.03_ensemble [--results-root results] [--fig-dir analysis/figures]
Reads results/03-.../test/{rc_data.csv,summary_test.json}; needs no image and no test file other than these.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis import _common
from uncertainty_seg import evaluate as ev
from uncertainty_seg.evaluation.selective import oracle_curve, random_expected, risk_coverage
from uncertainty_seg.experiments.e03 import DIR03, read_json

LABELS = {"baseline": "baseline (1 model)", "mc_dropout": "MC dropout"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results")
    p.add_argument("--fig-dir", default="analysis/figures")
    a = p.parse_args(argv)
    d = Path(a.results_root) / DIR03 / "test"
    rc = ev.read_rows(d / "rc_data.csv")
    summ = read_json(d / "summary_test.json")
    ids = [r["image_id"] for r in rc]
    curves, aurc = {}, {}
    for name, t in summ["table"].items():
        label = LABELS.get(name, name.replace("ensemble_m", "ensemble M = "))
        curves[label] = risk_coverage([r[f"score_{name}"] for r in rc], [r[f"loss_{name}"] for r in rc], ids)
        aurc[label] = t["aurc"]
    prim = f"ensemble_m{summ['M']}"
    losses = [r[f"loss_{prim}"] for r in rc]
    curves["oracle"] = oracle_curve(losses, ids)
    aurc["oracle"] = float(curves["oracle"][1].mean())
    cov = curves["oracle"][0]
    curves["random"] = (cov, np.full_like(cov, random_expected(losses)))
    aurc["random"] = random_expected(losses)
    fig_dir = Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _common.plot_risk_coverage(curves, aurc, fig_dir / "03-risk-coverage")
    rows = [{"method": n, "dice": t["dice"], "nll": t["nll"], "aurc": t["aurc"], "score": t["score"]}
            for n, t in summ["table"].items()]
    _common.write_table(rows, fig_dir / "03-table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
