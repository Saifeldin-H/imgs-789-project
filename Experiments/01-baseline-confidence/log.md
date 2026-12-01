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
