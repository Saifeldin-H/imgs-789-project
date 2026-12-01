# IMGS-789 repository guide

## Project

This repository supports Saifeldin Hassan’s IMGS-789 final project: uncertainty-aware skin lesion segmentation using Bayesian deep learning.

The research question is recorded in [Research question.md](<Research question.md>). The project compares deterministic U-Net confidence, MC dropout, and deep ensembles under controlled image degradation.

Measure mask accuracy, probability calibration, image-level selective review, and computational cost separately. The project contains proposal and literature materials and placeholder scaffolding for the experiment. Model training and experimental results are not yet recorded.

## Repository map

| Path | Purpose |
|---|---|
| `README.md` | Project summary, folder map, and workflow phases |
| `Research question.md` | Current research question and proposed evaluation controls |
| `Research log.md` | Sequential record of work, decisions, verification, and remaining tasks |
| `proposal/abstract.md` | Project proposal and intended experiment |
| `proposal/IMGS789_Project_Proposal_Saifeldin_Hassan.pdf` | Submitted proposal PDF |
| `literature/papers/` | Nine source-paper PDFs |
| `literature/notes/` | Detailed paper notes and source-page images |
| `literature/literature-review.md` | Extended synthesis with embedded source evidence |
| `literature/reading-order.md` | Suggested reading sequence |
| `literature/review-latex/main.tex` | Editable two-page literature review |
| `literature/review-latex/references.bib` | Bibliography and established citation keys, shared with the report |
| `literature/review-latex/README.md` | Review scope and build instructions |
| `literature/IMGS789-Assignment3-Saifeldin_Hassan.pdf` | Compiled literature review (Assignment 3): two body pages and one reference page |
| `src/uncertainty_seg/` | Python package: `data/`, `models/`, `uncertainty/`, `evaluation/` (placeholders) |
| `Experiments/` | One folder per experiment and hypothesis (`NN-short-name/`) with `README.md` and `log.md`; shared settings in `_shared/design.md`; `_template/` for new ones |
| `configs/` | `_base.yaml` (shared) plus one YAML file per experiment |
| `scripts/` | Train, evaluate, and corrupt entry points |
| `tests/` | Unit tests for the package |
| `data/` | ISIC 2018 Task 1 data (gitignored except `README.md`) |
| `results/` | Run outputs: metrics, checkpoint references, logs (gitignored except `README.md`) |
| `analysis/` | Notebooks and figure scripts; final figures in `analysis/figures/` |
| `presentation/` | Final presentation |
| `report/main.tex` | Final report preamble; `\input`s each section |
| `report/sections/` | One `.tex` file per report section (abstract through conclusion, optional appendix) |
| `report/figures/` | Report-only figures (analysis figures stay in `analysis/figures/`) |

## Required research-log updates

1. Read `Research log.md` before starting substantive work.
2. Update `Research log.md` whenever you complete substantive research, planning, writing, implementation, experiments, verification, or publication.
3. Update the log before ending the session or handing work to another agent.
4. Append dated steps in chronological order. Continue the existing step numbers.
5. Record the request, action, result, affected paths, verification, and remaining work for each substantive step.
6. Distinguish proposed, attempted, completed, failed, and unverified work.
7. Record failures, material limitations, and changed decisions. Do not rewrite an unsuccessful attempt as a success.
8. Preserve earlier entries. Add a dated correction when evidence changes a previous conclusion.
9. Use relative repository links for project files. Add commit hashes and PR links when available.
10. Keep credentials, secrets, private tokens, and unrelated personal information out of the log.

For parallel work, the coordinator collects worker results and records consolidated steps. Workers must report evidence and limitations to the coordinator.

A log entry can use this format:

```markdown
### N. YYYY-MM-DD — Action

- Request: ...
- Work and result: ...
- Files: ...
- Verification: ...
- Remaining: ...
```

Update the current-status section when the project state changes. Keep plans separate from completed results.

## Research and writing

- Read the source evidence before making claims. Keep page, section, figure, or table locations where useful.
- Cite all sources used in the review. Preserve existing BibTeX keys.
- Distinguish source findings, interpretation, and proposed experiments.
- Do not compare raw scores across incompatible datasets, splits, metric definitions, or hardware protocols.
- Keep predictive entropy, prediction variance, calibration, and whole-image review distinct.
- Treat the contribution as a controlled evaluation unless additional evidence establishes methodological novelty.
- Do not infer clinical benefit from segmentation scores or synthetic corruption tests.
- Preserve the four-section LaTeX structure unless the user requests a change.
- Keep the review body within two pages. References begin on a separate page.
- Compile after meaningful LaTeX changes. Check citations, page count, and rendered layout.
- Verify relative image links after Markdown changes. Use embedded image syntax when images must display in the review.

## Repository workflow

Follow the user’s global branch and worktree rules. Use a dedicated branch and worktree for changes. Do not edit the default checkout directly.

Merge only when the user authorizes a merge. Keep worktrees until the user requests removal.

Keep permanent project documentation (agent guide, research question, research log, README) at the repository root. Keep each phase in its folder: proposal materials in `proposal/`, literature-review deliverables and supporting evidence in `literature/`, code in `src/`, `configs/`, `scripts/` and `tests/`, analysis and final figures in `analysis/`, the presentation in `presentation/`, and the final report in `report/`.

Keep downloaded datasets, model weights, training outputs, temporary environments, and LaTeX intermediates out of Git. Follow `.gitignore`.
