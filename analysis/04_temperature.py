"""Experiment 04 figure and table: reliability diagrams before and after temperature scaling.

Usage: uv run python -m analysis.04_temperature [--results-root results] [--fig-dir analysis/figures]
Reads results/04-.../test/{reliability_test.json,summary_test.json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis import _common  # noqa: E402
from uncertainty_seg.experiments.e03 import DIR04, read_json  # noqa: E402

SHOWN = ("baseline_seed1", "mc_dropout_seed1", "ensemble")


def plot_reliability(rel: dict, out_png: Path) -> None:
    keys = [k for k in SHOWN if k in rel]
    fig, axes = plt.subplots(len(keys), 2, figsize=(6.4, 3.0 * max(len(keys), 1)), squeeze=False)
    for r, key in enumerate(keys):
        for c, when in enumerate(("before", "after")):
            ax = axes[r][c]
            b = rel[key][when]
            pts = [(x, y) for x, y in zip(b["conf"], b["acc"]) if x is not None]
            ax.plot([0.5, 1], [0.5, 1], color="0.6", lw=1)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3)
            ax.set_title(f"{key}, {when} scaling", fontsize=9)
            ax.set_xlabel("confidence")
            ax.set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results")
    p.add_argument("--fig-dir", default="analysis/figures")
    a = p.parse_args(argv)
    d = Path(a.results_root) / DIR04 / "test"
    fig_dir = Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_reliability(read_json(d / "reliability_test.json"), fig_dir / "04-reliability.png")
    res = read_json(d / "summary_test.json")["results"]
    rows = [{"model": k, "tau": r["tau"], "nll_before": r["nll_image_before"], "nll_after": r["nll_image_after"],
             "brier_before": r["brier_image_before"], "brier_after": r["brier_image_after"],
             "ece_before": r["ece_image_before"], "ece_after": r["ece_image_after"],
             "aurc_before": r["aurc_before"], "aurc_after": r["aurc_after"],
             "aurc_delta": r["aurc_delta"]["value"], "aurc_delta_low": r["aurc_delta"]["ci_low"],
             "aurc_delta_high": r["aurc_delta"]["ci_high"]} for k, r in sorted(res.items())]
    _common.write_table(rows, fig_dir / "04-table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
