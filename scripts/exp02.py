"""Experiment 02 stages (MC dropout vs baseline). Full design, owner decision 2026-12-02.

Usage: uv run --frozen python scripts/exp02.py STAGE [--config C] [--results-root DIR] [--root DIR]
       [--baseline DIR] [--device mps|cpu] [--rerun-reason TEXT] [--train-extra ARG ...]
Results root: --results-root, else env RESULTS_ROOT, else <repo>/results. The experiment root is
<results root>/02-mc-dropout-vs-baseline, the baseline is <results root>/01-baseline-confidence/seed1.
Each stage keeps <root>/_status/<stage>/status.json (running -> done | failed, refreshed every 30 s) and ends with
<root>/<stage>.done.json.

Stages, in run order (each writes <root>/<stage>.done.json as its last action):
  (train p 0.1, 0.3, 0.5 at seed 1 with scripts/train.py --dropout-p P --out <root>/p<P>/seed1)
  select-rate    val NLL of the 20-pass mean per rate (seed 1); writes dropout_p to selection.json
  select-passes  val NLL for T in the grid; T = smallest within 1 % of the NLL at 50; writes T
  fallback       writes fallback.json (needed if MC val Dice trails the baseline by > 0.01)
  train-fallback if needed: trains seed 1 at lr 1e-5 into <root>/p<P>/seed1_lr1e-5, keeps the run with the
                 higher val Dice; always writes selection.json key lr
  train-seeds    trains seeds 2 and 3 at the chosen rate and lr (after train-fallback)
  val            val inference of the headline run, image-score choice (entropy, variance)
  test           uses the test set once (guard); headline.json; exit 2 if a frozen file is missing
  figures        figures and table into analysis/figures/
Exit codes: 0 ok, 2 test set locked or a frozen file is missing, 1 any other failure.
"""
import argparse
import sys
import threading

from uncertainty_seg.config import load_config
from uncertainty_seg.experiments import e02
from uncertainty_seg.guard import TestSetLocked
from uncertainty_seg.runstatus import track, write_status
from uncertainty_seg.train import results_root

STAGES = ["select-rate", "select-passes", "fallback", "train-fallback", "train-seeds", "val", "test", "figures"]
DEFAULT_CONFIG = "configs/02-mc-dropout-vs-baseline.yaml"
HEARTBEAT_SECONDS = 30


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 02 stages")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--root", default=None, help="default: <results root>/02-mc-dropout-vs-baseline")
    ap.add_argument("--results-root", default=None, help="default: env RESULTS_ROOT, else <repo>/results")
    ap.add_argument("--baseline", default=None, help="the 01 seed 1 run directory")
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    ap.add_argument("--rerun-reason", default=None, help="test stage only; a second use of the test set")
    ap.add_argument("--out-figures", default=None)
    ap.add_argument("--train-extra", action="append", default=[], help="extra train.py argument (tests)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    rr = results_root(a.results_root)
    root = e02._resolve(a.root) if a.root else rr / "02-mc-dropout-vs-baseline"
    baseline = e02._resolve(a.baseline) if a.baseline else rr / "01-baseline-confidence" / "seed1"
    (root / f"{a.stage}.done.json").unlink(missing_ok=True)  # a failed rerun leaves no stale marker
    try:
        with track(root / "_status" / a.stage, a.stage):
            stop = threading.Event()

            def beat() -> None:
                while not stop.wait(HEARTBEAT_SECONDS):
                    write_status(root / "_status" / a.stage, stage=a.stage)

            threading.Thread(target=beat, daemon=True).start()
            try:
                _run(a, cfg, root, baseline)
            except TestSetLocked as e:
                write_status(root / "_status" / a.stage, error=f"TestSetLocked: {e}")
                print(f"ERROR (exit 2): {e}", file=sys.stderr)
                raise SystemExit(2)  # track records failed, exit code 2
            finally:
                stop.set()
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def _run(a, cfg, root, baseline) -> None:
    if a.stage == "select-rate":
        e02.run_select_rate(cfg, root, a.device)
    elif a.stage == "select-passes":
        e02.run_select_passes(cfg, root, a.device)
    elif a.stage == "fallback":
        e02.run_fallback(cfg, root, baseline)
    elif a.stage == "train-fallback":
        e02.run_train_fallback(cfg, a.config, root, a.train_extra)
    elif a.stage == "train-seeds":
        e02.run_train_seeds(cfg, a.config, root, a.train_extra)
    elif a.stage == "val":
        e02.run_val(cfg, root, baseline, a.device)
    elif a.stage == "test":
        e02.run_test(cfg, root, baseline, a.device, a.rerun_reason)
    else:
        e02.run_figures(root, baseline, a.out_figures)


if __name__ == "__main__":
    sys.exit(main())
