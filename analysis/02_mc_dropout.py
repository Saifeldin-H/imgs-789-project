"""Experiment 02 figure and table: risk-coverage of MC dropout vs baseline vs random vs oracle.

Reads only saved test outputs (no model, no test images).
Usage: uv run --frozen python -m analysis.02_mc_dropout [--root DIR] [--baseline DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analysis._common import plot_risk_coverage, write_table

ROOT = "results/02-mc-dropout-vs-baseline"
BASELINE = "results/01-baseline-confidence/seed1"


def _fmt(x: float) -> float:
    return round(float(x), 6)


def make_figures(root: Path, baseline: Path, out_dir: Path) -> None:
    root, out_dir = Path(root), Path(out_dir)
    sel = json.loads((root / "test" / "selective_test.json").read_text(encoding="utf-8"))
    with (root / "test" / "rc_curve_test.csv").open(newline="", encoding="utf-8") as f:
        rc = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rc])  # noqa: E731
    cov = col("coverage")
    cmp_e, cmp_v = sel["comparison"]["entropy"], sel["comparison"]["variance"]
    curves = {
        "MC dropout entropy": (cov, col("risk_mc_entropy")),
        "MC dropout variance": (cov, col("risk_mc_variance")),
        "Baseline entropy": (cov, col("risk_baseline")),
        "Random (expected)": (cov, col("risk_random_expected")),
        "Oracle (MC dropout masks)": (cov, col("risk_oracle_mc")),
    }
    aurc = {"MC dropout entropy": cmp_e["aurc"]["mc"], "MC dropout variance": cmp_v["aurc"]["mc"],
            "Baseline entropy": cmp_e["aurc"]["baseline"], "Random (expected)": cmp_e["random_aurc"],
            "Oracle (MC dropout masks)": cmp_e["oracle_aurc"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_risk_coverage(curves, aurc, out_dir / "02-risk-coverage")

    rows = []
    for name, c in (("MC dropout entropy", cmp_e), ("MC dropout variance", cmp_v)):
        for q, label in (("aurc", "AURC"), ("risk80", "Risk at 80 % coverage"), ("risk90", "Risk at 90 % coverage"),
                         ("dice", "Mean Dice"), ("nll", "Pixel NLL")):
            rows.append({"method": name, "quantity": label, "mc_dropout": _fmt(c[q]["mc"]),
                         "baseline": _fmt(c[q]["baseline"]), "delta": _fmt(c[q]["delta"]),
                         "delta_ci_low": _fmt(c[q]["delta_ci"][0]), "delta_ci_high": _fmt(c[q]["delta_ci"][1])})
        rows.append({"method": name, "quantity": "Decision", "mc_dropout": sel["decisions"][name.split()[-1]],
                     "baseline": "", "delta": "", "delta_ci_low": "", "delta_ci_high": ""})
    write_table(rows, out_dir / "02-table")
    spread = sel.get("seed_spread_summary", {})
    if spread:
        srows = [{"quantity": k, **{m: _fmt(v) for m, v in d.items()}} for k, d in sorted(spread.items())]
        write_table(srows, out_dir / "02-seed-spread")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--out", default="analysis/figures")
    a = ap.parse_args(argv)
    make_figures(Path(a.root), Path(a.baseline), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
