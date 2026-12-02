# 02. Does MC dropout pick out bad masks better than the baseline?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Code for the full design (owner decision after the timing probe)

- **What:** Added the MC dropout model (`models/mc_dropout.py`), `train.py --dropout-p/--lr`, `MCDropoutPredictor`, `experiments/e02.py`, `scripts/exp02.py` and `analysis/02_mc_dropout.py`. Stages: `select-rate`, `select-passes`, `fallback`, `train-fallback`, `train-seeds`, `val`, `test`, `figures`.
- **Decisions in code:** rate = lowest val NLL of the 20-pass mean (a tie goes to the smaller rate). T = smallest value in {1, 2, 5, 10, 20, 30, 50} within 1 % (relative) of the NLL at 50. The headline run is seed 1 at the chosen rate (the lr 1e-5 run if `fallback.json` says needed). Seeds 2 and 3 use the chosen lr. The seed spread is point values for seeds 1-3.
- **Result:** Unit tests only. No run yet.
- **Next:** the overnight runner trains the 3 rates and runs the stages in order.

### 2026-12-02: Night-1 results recorded

- **What:** Night run finished. p = 0.1 and T = 5 chosen on validation; the lr fallback was not needed. H02 **not refuted** (hypothesis holds): ΔAURC with entropy = +0.00085 [−0.00089, +0.00262]; MC variance is worse, +0.00930 [+0.00633, +0.01258].
- **Result:** the Outcome section of [README.md](README.md) holds the numbers with intervals and citations. Small result files are in [`analysis/data/headlines/`](../../analysis/data/headlines/02-mc-dropout-vs-baseline.json) and [`analysis/data/night1-summary.json`](../../analysis/data/night1-summary.json).
- **Next:** the final report.
