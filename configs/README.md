# Experiment configurations

Put one YAML file in this folder for each experiment. Each file records the full settings of one run, so that the run can be repeated:

- method (deterministic U-Net, MC dropout, or deep ensemble), backbone, loss, and training budget;
- random seed, number of stochastic passes, and ensemble size;
- dataset split file and the corruption types and severities to evaluate;
- calibration settings (temperature scaling on clean validation data) and the output folder in `results/`.

- [`01-mc-dropout-vs-ensemble.yaml`](01-mc-dropout-vs-ensemble.yaml): experiment 01 (Design draft).
