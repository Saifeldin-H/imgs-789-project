# 04. Does temperature scaling change calibration, ranking, or both?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Code written, not run

- **What:** Added `calibration/temperature.py` (L-BFGS on log tau, pixel NLL), `scripts/exp04.py` (stages `fit`, `test`, `figures`) and `analysis/04_temperature.py`. `fit` writes `tau.json` (`deterministic`, `mc_dropout`, `ensemble`), `val/score_selection.json` (score re-chosen on calibrated val) and per-model detail files for every seed. `test` freezes on these files and reads saved test logits only.
- **Result:** Tests pass on synthetic data. No real run yet.
- **Next:** the overnight runner runs the stages.
