# Experiment configurations

Put one YAML file in this folder for each experiment. Each file records the full settings of one run, so that the run can be repeated:

- method (deterministic U-Net, MC dropout, or deep ensemble), backbone, loss, and training budget;
- random seed, number of stochastic passes, and ensemble size;
- dataset split file and the corruption types and severities to evaluate;
- calibration settings (temperature scaling on clean validation data) and the output folder in `results/`.

`_base.yaml` holds the settings shared by every experiment ([Experiments/_shared/design.md](../Experiments/_shared/design.md)). Each experiment file sets `base: _base.yaml` and overrides only what it changes:

- [`01-baseline-confidence.yaml`](01-baseline-confidence.yaml)
- [`02-mc-dropout-vs-baseline.yaml`](02-mc-dropout-vs-baseline.yaml)
- [`03-ensemble-vs-mc-dropout.yaml`](03-ensemble-vs-mc-dropout.yaml)
- [`04-temperature-scaling.yaml`](04-temperature-scaling.yaml)
- [`05-inference-cost.yaml`](05-inference-cost.yaml)
- [`06-corruption-robustness.yaml`](06-corruption-robustness.yaml)
