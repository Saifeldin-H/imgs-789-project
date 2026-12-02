# 06. Which method stays reliable when images degrade?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Code for stream D written (not run on real data)

- **What:** Added `data/corruptions.py`, `experiments/e06.py`, `scripts/exp06.py` (stages `thresholds`, `test`, `figures`), `analysis/06_corruption.py`, `configs/06-corruption-robustness.yaml` and the tests.
- **Decision (owner, 2026-12-02):** full design tonight: 4 types × 5 severities = 20 conditions plus clean. Models: baseline seed 1, MC dropout at the chosen p seed 1, ensemble M = 5. This replaces the night-1 cut of severities 1, 3, 5.
- **Result:** Tests use CPU, synthetic data and a stub predictor. No real run, no test image read.
- **Assumed file formats of other streams:** see the docstring of `src/uncertainty_seg/experiments/e06.py`.
- **Next:** the overnight runner calls the three stages after experiment 04.

### 2026-12-02: Night-1 results recorded

- **What:** Night run finished (4 types × 5 severities). H06 **refuted** at severity 5 (pre-registered test): the gap is larger than the clean gap for 1 of 4 types (illumination gradient). Limitation: severity 5 noise often gives empty masks, and the foreground score then reads confident.
- **Result:** the Outcome section of [README.md](README.md) holds the numbers with intervals and citations. Small result files are in [`analysis/data/headlines/`](../../analysis/data/headlines/06-corruption-robustness.json) and [`analysis/data/night1-summary.json`](../../analysis/data/night1-summary.json).
- **Next:** the final report.
