"""Experiment 05 figure and table: cost table, and AURC against inference time.

Usage: uv run python -m analysis.05_cost [--results-root results] [--fig-dir analysis/figures]
Reads results/05-.../cost.json and results/03-.../test/summary_test.json (AURC per method).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis import _common  # noqa: E402
from uncertainty_seg.experiments.e03 import DIR03, DIR05, read_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results")
    p.add_argument("--fig-dir", default="analysis/figures")
    a = p.parse_args(argv)
    root = Path(a.results_root)
    cost = read_json(root / DIR05 / "cost.json")["methods"]
    aurc = {n: t["aurc"] for n, t in read_json(root / DIR03 / "test" / "summary_test.json")["table"].items()}
    fig_dir = Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, b in zip(axes, (1, 16)):
        for name, m in cost.items():
            if name in aurc:
                x = m[f"batch{b}"]["median_ms_per_image"]
                ax.scatter([x], [aurc[name]])
                ax.annotate(name, (x, aurc[name]), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel(f"ms per image, batch {b}")
    axes[0].set_ylabel("AURC (lower is better)")
    fig.tight_layout()
    fig.savefig(fig_dir / "05-aurc-vs-ms.png", dpi=200)
    plt.close(fig)
    rows = [{"method": n, "passes": m["passes"], "train_hours": m["train_hours"], "ckpt_mb": m["ckpt_mb"],
             "ms_per_image_b1": m["batch1"]["median_ms_per_image"],
             "ms_per_image_b16": m["batch16"]["median_ms_per_image"],
             "peak_mem_mb_b1": m["batch1"]["peak_mem_mb"], "peak_mem_mb_b16": m["batch16"]["peak_mem_mb"],
             "aurc": aurc.get(n)} for n, m in cost.items()]
    _common.write_table(rows, fig_dir / "05-cost-table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
