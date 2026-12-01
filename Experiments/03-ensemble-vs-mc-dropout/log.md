# 03. Does a deep ensemble beat MC dropout?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Code written, not run

- **What:** Added `EnsemblePredictor`, `scripts/exp03.py` (stages `val`, `test`, `figures`) and `analysis/03_ensemble.py`. M is read from `results/03-ensemble-vs-mc-dropout/ensemble_size.json`. Seeds 2..M train with `scripts/train.py --config configs/03-ensemble-vs-mc-dropout.yaml --seed N`. The M = 3 ensemble is reported as context when M = 5. The test stage freezes on `val/score_selection.json` and `ensemble_size.json`, and uses the test set once through `TestGuard`.
- **Result:** Tests pass on synthetic data (CPU, stub predictors). No real run yet.
- **Next:** the overnight runner runs the stages.
