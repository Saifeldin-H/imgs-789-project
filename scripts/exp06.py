"""Experiment 06 stages: corruption robustness (no training).

Usage: uv run --frozen python scripts/exp06.py {thresholds|test|figures}
       [--config configs/06-corruption-robustness.yaml] [--results-root results]
       [--device mps|cpu] [--rerun-reason TEXT] [--fig-dir analysis/figures]

Each stage writes <output_dir>/<stage>.done.json as its last action.
Exit codes: 0 done, 2 refused (frozen file missing, or the test set was already used).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets the figures stage import analysis.06_corruption


def main(argv: list[str] | None = None) -> int:
    from uncertainty_seg.config import load_config
    from uncertainty_seg.experiments import e06
    from uncertainty_seg.guard import TestSetLocked

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["thresholds", "test", "figures"])
    p.add_argument("--config", default="configs/06-corruption-robustness.yaml")
    p.add_argument("--results-root", default=None)
    p.add_argument("--device", choices=["mps", "cpu"], default=None)
    p.add_argument("--rerun-reason", default=None)
    p.add_argument("--fig-dir", default="analysis/figures")
    a = p.parse_args(argv)
    cfg = load_config(e06.resolve(a.config))
    try:
        if a.stage == "thresholds":
            e06.run_thresholds(cfg, a.results_root)
        elif a.stage == "test":
            import torch
            device = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
            e06.run_test(cfg, a.results_root, a.rerun_reason, device)
        else:
            e06.run_figures(cfg, a.results_root, e06.resolve(a.fig_dir))
    except TestSetLocked as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
