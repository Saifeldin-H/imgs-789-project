# Experiments

One folder per experiment, numbered in the order they start: `NN-short-name/`.

| # | Experiment | Phase | Status |
|---|---|---|---|
| 01 | [MC dropout vs deep ensemble for selective review](01-mc-dropout-vs-ensemble/) | 2. Design | Plan signed off 2026-12-01; design awaiting sign-off |

## Each experiment folder holds

| File | Purpose |
|---|---|
| `README.md` | The experiment itself: overview, details, expectation, outcome. Short and current. |
| `log.md` | Dated, append-only record of decisions, runs, failures and changes. |

Data is shared, not per experiment: ISIC 2018 is downloaded once to `data/raw/`, and every experiment reads a committed split file from `data/splits/` (see [data/README.md](../data/README.md)). Code stays in `src/` and `scripts/`, run settings in `configs/<NN-short-name>.yaml`, and raw outputs in `results/<NN-short-name>/` (not in Git). The README links to them instead of copying them.

## Phases and gates

Every experiment moves through three phases. Each phase ends with saif's sign-off, recorded in `log.md`.

1. **Plan:** the question, the comparison, and every open choice, each with a cited reason.
2. **Design:** exact settings (split, hyperparameters, corruptions, metrics, analysis) frozen in the README and a config file.
3. **Implement and run:** code, tests, runs on the Mac or GPU box, then the Outcome section.

## Rules

- Every claim cites a source with a page or table, and says why it applies here. Use the BibTeX keys in [`literature/review-latex/references.bib`](../literature/review-latex/references.bib).
- Mark each choice as *source finding*, *inference*, or *project decision*.
- Fill **Expectation** before any run. Do not edit it after results exist; add a dated note in the log instead.
- Record failed and abandoned runs in the log.

## Start a new experiment

Copy [`_template/`](_template/) to `NN-short-name/`, add a row to the table above, and add a step to [`Research log.md`](<../Research log.md>).
