# Results

Git ignores all contents of this folder except this README. Each run writes its outputs to its own subfolder, named after its configuration file in `configs/`.

A run folder holds:

- metrics (accuracy, calibration, risk–coverage, and timing) as CSV or JSON;
- references to model checkpoints (paths and checksums; Git does not store the weights);
- training and evaluation logs, and a copy of the configuration that the run used.

Final figures do not go here. Make them in `analysis/` and save them in `analysis/figures/`.
