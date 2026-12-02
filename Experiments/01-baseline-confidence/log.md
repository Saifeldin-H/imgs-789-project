# 01. Does a plain U-Net's own confidence pick out bad masks?: log

Append-only. Newest entry at the bottom. Record failed runs and changed decisions too.

### 2026-12-01: Experiment created

- **What:** Split out of the original combined experiment at saif's request: one experiment per hypothesis. Planning history is in [../_shared/log.md](../_shared/log.md).
- **Result:** Plan drafted in [README.md](README.md). No code, no runs.
- **Next:** saif signs off the plan.

### 2026-12-02: Plan and Design signed off; design frozen (step 0)

- **What:** saif signed off the experiment 01 plan and the shared design on 2026-12-02. Phase set to "3. Implement and run". Decisions recorded: D1 A, D2 A, D3 A, D4 A, D5 A (Guo convention), D6 uv, D7 A, D8 A, D9 B (lesion groups if ISIC metadata has them), D10 A, D11 A (external drive), D12 A, D13 A (patience 5, gain > best + 1e-4 absolute), D14 A (keep Adam), D15 A, D16 A (standard; steps 4 and 13 risk: high).
- **Result:** the config and shared design now hold the decided values (see [_shared/log.md](../_shared/log.md)). The README Calibration row and the 01 config now report pixel NLL, Brier and ECE before scaling as context, with no hypothesis.
- **Next:** steps 1 and 2 (environment, config loader).

### 2026-12-02: Environment and config loader (steps 1–2)

- **What:** uv environment with Python 3.12, committed `uv.lock` and `.python-version`; `src/uncertainty_seg/config.py` with `load_config` and `config_hash`.
- **Result:** see [Research log.md](../../Research%20log.md) steps 27–28 for the proof commands and outputs.
- **Next:** steps 3 and 6–8 (data download, model, metrics, scores).

### 2026-12-02: Data, split, code and training start (steps 3–11)

- **What:** data downloaded and verified (2,594 images and masks, IDs match, 0 empty masks, manifest committed). Lesion IDs from the ISIC Archive API field `metadata.clinical.lesion_id` (1,098 images, 12 lesions with 2–4 images); grouped split 1,500 / 547 / 547 committed (SHA-256 `dcdb6552…9174`). Code for steps 5–9 with unit tests.
- **Timing probe (measured, not the final figure):** 23 s per epoch (epochs 2–3; epoch 1 is 29–31 s), peak MPS driver memory 4,315 MB. Projected run time 23 s × 60 = 23 min (range × 30 to × 100: 12–38 min).
- **Result:** seed 1 training started 2026-12-02 00:44 (+04), log `results/01-baseline-confidence/seed1.log`. The first 3 epochs equal the probe exactly.
- **Limitation:** 1,496 images have no lesion ID, so they cannot be grouped.
- **Next:** record the finished run (wall time, best epoch, LR halvings), back up `best.pt` (D11), then step 12.

### 2026-12-02: Evaluation code, test guard and figure script (steps 12 and 14, code only)

- **What:** `src/uncertainty_seg/evaluate.py` (per-image rows, pixel stats, score selection, selective report, summary, paired delta, CLI), `DeterministicPredictor`, `scripts/evaluate.py`, `analysis/01_baseline_confidence.py`, `analysis/boundary_maps.py`, `analysis/_common.py`. Config `eval:` block extended.
- **Result:** unit tests pass on CPU with synthetic data. The test guard uses `TestGuard` from the A0 contract: `--split test` exits 2 without `val/score_selection.json` and on a second use without `--rerun-reason`. The pixel error AUROC uses 4096 entropy bins (ties count 0.5). No real run yet: steps 13 and 15 run after the overnight runner.
- **Next:** the runner calls `scripts/evaluate.py --split val`, then `--split test`, then `analysis/01_baseline_confidence.py --run ...`.

### 2026-12-02: Night-1 results recorded

- **What:** Night run finished; test set opened once. H01 **supported**: ΔAURC (random − entropy) = 0.0461 [0.0389, 0.0536]; gap closed 0.80; bad masks accepted at 80 % coverage 11 of 47. Score chosen on validation: foreground entropy.
- **Result:** the Outcome section of [README.md](README.md) holds the numbers with intervals and citations. Small result files are in [`analysis/data/headlines/`](../../analysis/data/headlines/01-baseline-confidence.json) and [`analysis/data/night1-summary.json`](../../analysis/data/night1-summary.json).
- **Next:** the final report.
