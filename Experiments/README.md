# Experiments

One folder per experiment, numbered in the order they start: `NN-short-name/`.

One experiment tests one hypothesis. Settings shared by all experiments (data, split, training, scores, metrics, statistics) are in [`_shared/design.md`](_shared/design.md); each experiment's README covers only what is specific to it.

| # | Experiment | Hypothesis | Trains | Phase | Issue |
|---|---|---|---|---|---|
| 01 | [Baseline confidence](01-baseline-confidence/) | A plain U-Net's entropy ranks bad masks better than chance | 1 | 3. Implement and run (outcome recorded) | [#9](https://github.com/Saifeldin-H/imgs-789-project/issues/9) |
| 02 | [MC dropout vs baseline](02-mc-dropout-vs-baseline/) | MC dropout adds little or nothing for selective review | 5 | 3. Implement and run (outcome recorded) | [#10](https://github.com/Saifeldin-H/imgs-789-project/issues/10) |
| 03 | [Ensemble vs MC dropout](03-ensemble-vs-mc-dropout/) | The ensemble beats MC dropout on Dice, NLL and AURC | 4 | 3. Implement and run (outcome recorded) | [#11](https://github.com/Saifeldin-H/imgs-789-project/issues/11) |
| 04 | [Temperature scaling](04-temperature-scaling/) | Scaling improves calibration, not ranking | 0 | 3. Implement and run (outcome recorded) | [#12](https://github.com/Saifeldin-H/imgs-789-project/issues/12) |
| 05 | [Inference cost](05-inference-cost/) | Cost is about T× (MC dropout) and M× (ensemble) | 0 | 3. Implement and run (outcome recorded) | [#13](https://github.com/Saifeldin-H/imgs-789-project/issues/13) |
| 06 | [Corruption robustness](06-corruption-robustness/) | The ensemble's advantage grows with severity | 0 | 3. Implement and run (outcome recorded) | [#14](https://github.com/Saifeldin-H/imgs-789-project/issues/14) |

The shared design's planning history is in [`_shared/log.md`](_shared/log.md).

## Each experiment folder holds

| File | Purpose |
|---|---|
| `README.md` | The experiment itself: overview (question and output), details (only what differs from the shared design), expectation (exactly one hypothesis), outcome. Short and current. |
| `log.md` | Dated, append-only record of decisions, runs, failures and changes. |

Data is shared, not per experiment: ISIC 2018 is downloaded once to `data/raw/`, and every experiment reads a committed split file from `data/splits/` (see [data/README.md](../data/README.md)). Code stays in `src/` and `scripts/`, run settings in `configs/<NN-short-name>.yaml`, and raw outputs in `results/<NN-short-name>/` (not in Git). The README links to them instead of copying them.

## Phases and gates

Every experiment moves through three phases. Each phase ends with saif's sign-off, recorded in `log.md`.

1. **Plan:** the question, the comparison, and every open choice, each with a cited reason.
2. **Design:** exact settings (split, hyperparameters, corruptions, metrics, analysis) frozen in the README and a config file.
3. **Implement and run:** code, tests, runs on the training machine, then the Outcome section.

## Rules

- Every claim cites a source with a page or table, and says why it applies here. Use the BibTeX keys in [`literature/review-latex/references.bib`](../literature/review-latex/references.bib).
- Mark each choice as *source finding*, *inference*, or *project decision*.
- Fill **Expectation** before any run. Do not edit it after results exist; add a dated note in the log instead.
- Record failed and abandoned runs in the log.

## Start a new experiment

Copy [`_template/`](_template/) to `NN-short-name/`, write down the one hypothesis it tests, add a row to the table above, and add a step to [`Research log.md`](<../Research log.md>).
