# 05. What does each method cost?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Code written, not run

- **What:** Added `timing.py` (median ms per image, batch 1 and 16, warm-up, device sync, peak MPS memory), `scripts/exp05.py` (stages `time`, `figures`) and `analysis/05_cost.py`. The `time` stage uses val images only, and also writes `test/headline.json` for the runner summary (it opens no test image).
- **Result:** Tests pass on CPU. No real run yet.
- **Next:** the overnight runner runs the stages.
