"""Run every remaining training and evaluation stage of experiments 01-06 in sequence (plan part 3, 5.1, 5.2).

Night start (detached under caffeinate -i; prints the runner pid and returns):
    RESULTS_ROOT=<results root> ISIC_DATA_ROOT=<data root> \
        uv run --frozen python scripts/run_all.py --detach --allow-test --deadline 08:00 --backup-dir <backup dir>
Other uses:
    uv run --frozen python scripts/run_all.py --plan            # stages, done or pending, projected end
    uv run --frozen python scripts/run_all.py --only 01-val     # one stage; its needs must be done
Results root: --results-root, else env RESULTS_ROOT, else <repo>/results. Set RESULTS_ROOT outside the repo.
Progress: <results root>/_runner/status.json, _runner/state.jsonl, _runner/logs/, _runner/runner.log.
"""
import sys

from uncertainty_seg.runner import main

if __name__ == "__main__":
    sys.exit(main())
