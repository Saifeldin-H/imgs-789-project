# Research log

This log records the work completed for the IMGS-789 final project. Entries follow the sequence of the work. Dates use Asia/Dubai time.

## Current status

- Topic: uncertainty-aware skin lesion segmentation using Bayesian deep learning.
- Research question: [Research question.md](<Research question.md>).
- Completed: nine-paper reading, extended synthesis, report planning, and a cited two-page literature review draft.
- Published: the literature-review materials and image correction reached `main` through PRs #1 and #2. The review revisions reached `main` through [PR #4](https://github.com/Saifeldin-H/imgs-789-project/pull/4), merged as `26f8e4f` (step 18).
- Project documentation: the root [README](README.md), research question, research log, and agent guide.
- Repository layout: `proposal/`, `literature/`, code scaffolding, `Experiments/`, `data/`, `results/`, `analysis/`, `presentation/`, and `report/` (steps 19–21; PRs #5 and #6 merged).
- Experiments: six experiments, one per hypothesis ([index](Experiments/README.md)); experiment 01 and the shared design were signed off on 2026-12-02 and experiment 01 is in the Implement phase: data verified, split committed, code for plan steps 3–9 built, and the seed 1 baseline training started on 2026-12-02 (steps 27–31); experiments 02–06 are in the Plan phase; shared design in [Experiments/_shared/design.md](Experiments/_shared/design.md) (steps 21–24 and 26–32). No evaluation, corruption test, or experimental result is recorded.
- Review assessment: the 2026-11-15 source audit supports the controlled-evaluation question and assignment compliance. See steps 14–18.
- Remaining research: finalize remaining protocol parameters, implement the comparison, and test its hypotheses. No new experiments are complete.

## Sequential record

### 1. 2026-11-15 — Inspect the project context and paper collection

- Request: read every paper in `Resources/` and prepare material for a literature review.
- Work and result: inspected the proposal, reading order, review README, LaTeX template, bibliography, and proposal PDF.
- Files: [proposal](proposal/abstract.md), [reading order](literature/reading-order.md), [review instructions](literature/review-latex/README.md), and [proposal PDF](proposal/IMGS789_Project_Proposal_Saifeldin_Hassan.pdf).
- Verification: identified nine local source-paper PDFs. The template and original bibliography already existed before this work.
- Remaining: read and compare the papers.

### 2. 2026-11-15 — Assign one worker per paper

- Work and result: started nine independent workers. Each worker received one complete PDF and the shared project context.
- Papers: Codella; Ronneberger; Gal and Ghahramani; Lakshminarayanan; Czolbe; Mehrtash; Mirikharaji; Singh; Kutlu and Çolak.
- Method: extracted page-labelled text with temporary Python tools. Workers inspected important source figures and tables.
- Verification: all nine workers reported successful completion. The work used the supplied PDFs; no broader novelty search was completed.
- Remaining: synthesize and check the evidence.

### 3. 2026-11-15 — Produce detailed paper evidence notes

- Work and result: collected nine evidence notes covering questions, methods, data, metrics, findings, limitations, and citation boundaries.
- Files: [paper notes](literature/notes/), with 38 retained source-page images.
- Verification: workers reported complete readings and visual checks. Notes distinguish local preprint versions from unverified publisher versions.
- Important limits: several papers contain inconsistent counts, equations, metrics, or protocols. The notes preserve those qualifications.
- Remaining: combine the findings into an integrated review.

### 4. 2026-11-15 — Write the extended literature review

- Work and result: produced an approximately 4,900-word review with summaries of all nine papers, thematic synthesis, and project recommendations.
- File: [extended literature review](literature/literature-review.md).
- Verification: checked central numerical claims against source text, nine evidence-note links, and all existing BibTeX keys.
- Decision: separate mask accuracy, probability calibration, whole-image review, and computational cost.
- Limit: the supplied collection supports a bounded project rationale, not a literature-wide novelty claim.

### 5. 2026-11-15 — Add review materials to repository artifacts

- Request: put the literature review in the repository’s artifacts folder.
- Work and result: created branch `literature-review-artifact`. Copied the review, nine notes, and 38 source images into `Artifacts/`.
- Verification: all relative links resolved. The main checkout remained unchanged during editing.
- Remaining: prepare the shorter course report.

### 6. 2026-11-15 — Plan the two-page report

- Request: plan a report that identifies key themes, analyzes credible sources, explains foundations, and states literature gaps.
- Work and result: defined four sections and three themes: uncertainty and annotation ambiguity; accuracy and calibration; review decisions and computation.
- Core sources: Czolbe, Mehrtash, D-LEMA, SkiNet, and UncerKAN-Mamba. Four additional sources support the dataset and methods.
- Artifact: the plan was kept outside the repository and is not part of it.
- Decision: target approximately 1,100 body words. Follow the existing template’s two-page body limit, excluding references.
- Remaining: write and typeset the draft.

### 7. 2026-11-15 — Define the central research question

- Work and result: narrowed the project to comparing whole-image mask selection under controlled degradation.
- Question: “At equal retained-image coverage, do MC dropout or deep ensembles reduce segmentation error beyond deterministic U-Net confidence under controlled image degradation?”
- Definitions: coverage is the fraction accepted without review. Retained risk is mean mask loss among accepted images.
- Decision: treat reliability gains as hypotheses. Combining established methods does not itself establish a new architecture.
- Remaining: save the question as a separate project document when requested.

### 8. 2026-11-15 — Write and verify the LaTeX draft

- Request: create the two-page draft using the existing LaTeX structure and cite every source used.
- Work and result: replaced placeholders in [main.tex](literature/review-latex/main.tex). Preserved Research Problem, Methodological Foundations, Evidence Across Studies, and Gap and Project Rationale.
- Files: [LaTeX source](literature/review-latex/main.tex), [build instructions](literature/review-latex/README.md), and [compiled draft](literature/IMGS789-Assignment3-Saifeldin_Hassan.pdf).
- Build: used temporary Tectonic 0.17.0 because no TeX compiler was initially available on the shell path.
- Verification: the final PDF contains two body pages and one reference page. All nine citations resolve. All three pages received visual inspection.
- Formatting: added font encoding, balanced columns, and avoided broken words across page boundaries. The final build had no text overflow.
- Remaining: student review of the draft; no experimental results were claimed.

### 9. 2026-11-15 — Publish the literature-review materials

- Request: push all changes to `main`.
- Work and result: committed 51 changed files, pushed the branch, and squash-merged [PR #1](https://github.com/Saifeldin-H/imgs-789-project/pull/1).
- Main commit: `9b327a3` — Add literature review draft and paper evidence.
- Verification: fast-forwarded the local main checkout. Local `main` matched the remote and was clean.
- Remaining: the Markdown review still linked indirectly to source images through its evidence notes.

### 10. 2026-11-15 — Embed images directly in the Markdown review

- Request: make images visible in `Artifacts/literature-review.md`.
- Work and result: created branch `literature-review-images`. Embedded one existing source-page image beneath each of the nine paper summaries.
- File: [extended literature review](literature/literature-review.md), with captions, attribution, and page references.
- Verification: all nine image paths resolved to valid PNG files. `git diff --check` passed.
- Publication: squash-merged [PR #2](https://github.com/Saifeldin-H/imgs-789-project/pull/2) as `a1b7b3b`.
- Verification: local `main` became clean and current. The two-page LaTeX draft did not change.

### 11. 2026-11-15 — Save the research question

- Request: save the exact question as `Research question.md`.
- Work and result: created branch `research-question`. Saved the exact sentence in [Research question.md](<Research question.md>) at the repository root.
- Verification: the file contains the requested wording. The file remained uncommitted at completion of that step.
- Remaining: publication was not part of that save request.

### 12. 2026-11-15 — Add the research log and agent instructions

- Request: create this sequential log and a root agent guide that requires agents to update the log.
- Work and result: created [Research log.md](<Research log.md>) and [AGENTS.md](AGENTS.md), on the `research-question` branch.
- Naming: used the standard `AGENTS.md` filename for automatic agent discovery.
- Instructions: require dated chronological updates after substantive work and before ending a work session or handing work over. Preserve failures, evidence, decisions, and remaining tasks.
- Verification: checked relative file links, sequential step numbering, the exact saved research question, and Git whitespace checks.
- Remaining: the three root documents are local and uncommitted. No additional merge was requested for these documents.

### 13. 2026-11-15 — Publish root documents and remove working branches

- Request: push all current changes and delete the working copies.
- Work and result: checked every working copy for tracked, untracked, and ignored files before removal.
- Verification: both literature-review working copies were clean and had no extra files. Their exact heads matched merged PRs #1 and #2.
- Cleanup completed: removed the `literature-review-artifact` and `literature-review-images` working copies, including their local branches.
- Publication: committed and pushed the three root documents; opened [PR #3](https://github.com/Saifeldin-H/imgs-789-project/pull/3) into `main`.
- Final cleanup: after the pull request merges, fast-forward `main` and remove the `research-question` working copy.
- Preservation: retain the main checkout, repository contents, and published history. Do not force removal of uncommitted or unpublished work.

### 14. 2026-11-15 — Review the draft and validate the research question

- Request: assess the two-page literature review against the original abstract, assignment criteria, and repository sources. Use subagents for mechanical tasks only.
- Work and result: the primary agent assessed alignment, evidence strength, research gaps, and experimental interpretation. One subagent checked PDF structure, source-text consistency, and citation resolution.
- Findings: the draft meets the two-page body requirement and synthesizes five substantive studies with four supporting sources. The question supports a controlled evaluation; a positive result and literature-wide novelty remain unestablished.
- Proposed revisions: distinguish mask accuracy from selection quality through within-model random-retention references; specify calibration; identify Czolbe as the closest comparison; state Mehrtash’s 50-model ensemble size; strengthen the UncerKAN-Mamba limitations.
- Source limitations: UncerKAN-Mamba describes reconstructed paired statistics with an assumed correlation on PDF page 15 and excludes MC dropout from Figure 9 on page 26. Its pixel-removal protocol does not test whole-image deferral.
- Files reviewed: [abstract](proposal/abstract.md), [research question](<Research question.md>), [draft PDF](literature/IMGS789-Assignment3-Saifeldin_Hassan.pdf), [LaTeX source](literature/review-latex/main.tex), [bibliography](literature/review-latex/references.bib), and nine PDFs in [Resources](literature/papers/).
- Review artifact: the written assessment was kept outside the repository and is not part of it.
- Verification: inspected all three rendered draft pages; checked cited numerical results against source tables; confirmed nine resolved references and matching committed LaTeX body. Selected source pages received visual checks. No layout defects appeared.
- Existing change: the main checkout has uncommitted author-block edits in `Literature-Review/main.tex`. The reviewed PDF predates those edits. Those edits remain untouched.
- Workflow: created branch `review-validation`. Only this research log changed on it. The review, abstract, question, and PDF remain unchanged.
- Remaining: user review of the assessment; proposed document revisions and experimental protocol decisions. No model experiments, broader novelty search, commit, push, or merge occurred.

### 15. 2026-11-15 — Apply the assessment revisions

- Request: perform the assessment revisions.
- Work and result: revised the four-section literature review and saved research question. Added within-model random-retention references, explicit Dice-loss risk, full-coverage risk, clean-validation temperature scaling, paired image-level evaluation, and separate operational-threshold evaluation.
- Evidence revisions: identified Czolbe’s existing ISIC18 comparison, qualified its active-learning result, added the loss-function tradeoff and Mehrtash’s 50-model ensemble size, and specified UncerKAN-Mamba’s reconstructed statistics and excluded MC dropout comparator. Added citations beside foundational definitions and reduced repeated distinctions.
- Calibration decision: propose one scalar temperature per method, fitted on clean validation data by negative log-likelihood. Apply scaling after stochastic probability averaging. Compare calibrated and uncalibrated outputs; keep raw prediction variance separate. This is a proposed protocol, not a completed experiment.
- Author details: carried the existing student-ID and Assignment 3 wording into the source and compiled PDF. The `main` branch remains untouched.
- Files: [LaTeX review](literature/review-latex/main.tex), [compiled PDF](literature/IMGS789-Assignment3-Saifeldin_Hassan.pdf), [research question and controls](<Research question.md>), [review README](literature/review-latex/README.md), and this log. Existing bibliography keys and the original abstract remain unchanged.
- Verification: Tectonic 0.17.0 compiled successfully. The PDF has two body pages and one reference page. All three pages received visual inspection; no clipping or overlap appeared. Underfull-box spacing and font-substitution warnings remain, without overfull boxes or visible defects. The mechanical check confirmed nine cited and resolved references, matching author details, and matching research-question wording. Git whitespace checks passed.
- Remaining: choose aggregation and empty-mask rules, boundary metric, calibration bins and regions, corruption severity grids, training budgets, and sampling counts before experiments. No training, commit, push, or merge occurred.

### 16. 2026-11-15 — Commit and push assessment revisions

- Request: commit and push the revised files.
- Work and result: committed the five revised project files as `55aa290` (`Revise literature review evidence and evaluation controls`) and pushed branch `review-validation` to `origin`.
- Files: the review source, compiled PDF, README, research question, and research log from step 15.
- Verification: `git diff --check` passed before the commit; Git confirmed creation of the remote branch and upstream tracking. The PDF and citation verification from step 15 remains applicable because the review content did not change.
- Publication record: this log update accompanies the completed branch publication in a separate documentation commit.
- Remaining: no pull request or merge was requested. The `main` branch remains untouched.

### 17. 2026-11-15 — Prepare the authorized merge

- Request: merge the assessment revisions.
- Work and result: opened [PR #4](https://github.com/Saifeldin-H/imgs-789-project/pull/4) from `review-validation` into `main`. This entry accompanies the authorized merge preparation; the PR records the final merge outcome.
- Access limitation: the GitHub connector returned HTTP 404. The authenticated GitHub CLI successfully created the pull request.
- Verification: the branch was clean and synchronized before publication. The PDF, citation, and whitespace checks in step 15 remain applicable; no review content changed during merge preparation.
- Files: the five project files listed in step 15, including this publication record.
- Remaining at this checkpoint: execute and verify the authorized merge. Record the resulting merge hash in the assessment. Preserve the existing local edits.

### 18. 2026-11-29 — Record the PR #4 merge (correction to step 17)

- Request: record the merge outcome that step 17 left open.
- Work and result: [PR #4](https://github.com/Saifeldin-H/imgs-789-project/pull/4) merged into `main` as `26f8e4f` (`Clarify literature review evidence and evaluation controls (#4)`) on 2026-11-15.
- Correction: step 17 recorded the PR as open at that checkpoint. That entry stays as it was; this entry records the final outcome.
- Later change on `main`: commit `5423d16` renamed `Artifacts/literature-review-draft.pdf` to `Artifacts/IMGS789-Assignment3-Saifeldin_Hassan.pdf`. Earlier links to the draft PDF now point to the renamed file (step 19).
- Verification: `git log` on `origin/main` shows `26f8e4f` dated 2026-11-15 and `5423d16` as a pure rename.
- Remaining: none for PR #4.

### 19. 2026-11-29 — Restructure the repository for the next project phases

- Request: change the repository layout for the experiment, analysis, presentation, and final-report phases. Keep Git history and do not merge.
- Work and result: created branch `restructure-repo` from `origin/main`. Moved all files with `git mv`:
  - `Project - main.md` → [proposal/abstract.md](proposal/abstract.md); the proposal PDF → [proposal/](proposal/).
  - `Resources/*.pdf` → [literature/papers/](literature/papers/); `Artifacts/paper-notes/` → [literature/notes/](literature/notes/).
  - `Artifacts/literature-review.md` → [literature/literature-review.md](literature/literature-review.md); `reading order.md` → [literature/reading-order.md](literature/reading-order.md).
  - `Literature-Review/` → [literature/review-latex/](literature/review-latex/); the Assignment 3 PDF → [literature/](literature/IMGS789-Assignment3-Saifeldin_Hassan.pdf).
  - Removed the empty `Artifacts/`, `Resources/`, and `Literature-Review/` folders.
- New files: [README.md](README.md); placeholder package [src/uncertainty_seg/](src/uncertainty_seg/) with `data`, `models`, `uncertainty`, and `evaluation` subpackages; [pyproject.toml](pyproject.toml); README files in [configs/](configs/README.md), [scripts/](scripts/README.md), [data/](data/README.md), [results/](results/README.md), [analysis/](analysis/README.md), [presentation/](presentation/README.md), and [report/](report/README.md); `tests/.gitkeep`; `analysis/figures/.gitkeep`; the report skeleton [report/main.tex](report/main.tex); and the link checker [scripts/check_links.py](scripts/check_links.py).
- Reference updates: changed relative link targets in all Markdown files, including earlier log entries, so that they resolve. The text of earlier entries is unchanged. Updated source-path mentions in the paper notes and the extended review. Replaced the stale draft-PDF references with the Assignment 3 PDF.
- Configuration: `.gitignore` now ignores `data/**` and `results/**` except their README files, and the LaTeX build files in `literature/review-latex/` and `report/`. Other rules are unchanged. [AGENTS.md](AGENTS.md) has a new repository map and folder rule; other rules are unchanged.
- Verification: `scripts/check_links.py` found 0 broken relative links. Python imported all five package modules, and the TOML parser read `pyproject.toml`. `git status` showed the moves as renames. `git diff --check` passed.
- Not verified: no TeX compiler (Tectonic, latexmk, or pdflatex) was available on this machine. Neither `literature/review-latex/main.tex` nor `report/main.tex` was compiled. The review source is unchanged except for its path, but the report skeleton and its bibliography path remain unverified.
- Remaining: user review and merge of the pull request; compile both LaTeX files when a TeX compiler is available; start the experiment phase.

### 20. 2026-11-29 — Split the report into a per-section LaTeX template

- Request: make `report/` an empty LaTeX template with one file per section, all included from `main.tex`.
- Correction to step 19: PR #5 merged into `main` as `e084f6a`. This work branches from that commit.
- Work and result: [report/main.tex](report/main.tex) now holds only the preamble and `\input`s [abstract](report/sections/abstract.tex), [introduction](report/sections/introduction.tex), [related work](report/sections/related-work.tex), [methods](report/sections/methods.tex), [experimental setup](report/sections/experimental-setup.tex), [results](report/sections/results.tex), [discussion](report/sections/discussion.tex), and [conclusion](report/sections/conclusion.tex). An optional [appendix](report/sections/appendix.tex) is included but commented out. Each section file holds its heading, a `\label{sec:...}`, and a TODO comment carrying the scope notes from the old skeleton. Added `report/figures/` (with `.gitkeep`) and put it on `\graphicspath` ahead of `../analysis/figures/`. The bibliography still points to [literature/review-latex/references.bib](literature/review-latex/references.bib); `\nocite` lists the four core keys because BibTeX fails on an empty citation list. Updated [report/README.md](report/README.md), [AGENTS.md](AGENTS.md), and [README.md](README.md).
- Verification: TeX Live 2023 (pdflatex, BibTeX, latexmk) installed in a Linux container. `latexmk -pdf` built `report/main.tex` with exit 0 and no warnings: one page with all eight headings and four references. The appendix variant also built. `literature/review-latex/main.tex` (unchanged) built to three pages with no warnings, which resolves the "not verified" note in step 19 for both files.
- Remaining: write the section content; remove `\nocite` once sections cite sources (optional).

### 21. 2026-12-01 — Open experiment 01 and draft its plan

- Request: create `Experiments/` with a labelled folder for the approved method (pretrained U-Net with MC dropout and temperature scaling, deterministic baseline, deep-ensemble comparison). Use a reusable README structure (title/overview, details, expectation, outcome) and an experiment log. Plan first, then design, then implement, with saif's sign-off at each gate. Every claim must cite a paper and give its rationale.
- Work and result: added [Experiments/README.md](Experiments/README.md) (index, phases, rules), a reusable [template](Experiments/_template/README.md) with [log template](Experiments/_template/log.md), and [experiment 01](Experiments/_shared/design.md) with its [log](Experiments/_shared/log.md). The plan proposes data, model, methods, calibration, scores, corruptions, metrics, a ten-run training budget, five pre-registered hypotheses, and seven open questions. Each row cites a paper and page and labels itself as source finding, inference, or project decision. Added `Experiments/` to [README.md](README.md) and [AGENTS.md](AGENTS.md).
- Verification: `scripts/check_links.py .` reports no broken relative links. Cited page numbers were checked against the paper notes, not re-read from the PDFs.
- Not verified: three proposed sources outside the nine papers (Guo et al. 2017; Geifman and El-Yaniv 2017; Hendrycks and Dietterich 2019) are not yet in the bibliography or read in this project. The per-run training time (about 1 hour on the M5 Pro) is a guess.
- Remaining: saif answers the open questions and signs off the plan; then the Design phase.

### 22. 2026-12-01 — Settle compute and shared data for experiments

- Request: saif reported an M5 Pro with 24 GB RAM and asked to download the dataset once and reuse it across experiments.
- Work and result: recorded MPS as the training backend in [experiment 01](Experiments/_shared/design.md). Added a shared-data rule to [data/README.md](data/README.md) and [Experiments/README.md](Experiments/README.md): one download in `data/raw/`, a committed split in `data/splits/` (new `.gitignore` exception), corruptions regenerated from a seed, data root overridable by `ISIC_DATA_ROOT`.
- Verification: `git check-ignore` confirms `data/splits/` files are tracked and `data/raw/` files are ignored; link check passes.
- Remaining: open questions 2–7; download/verify and split scripts belong to the Implement phase.

### 23. 2026-12-01 — Sign off the experiment 01 plan and draft its design

- Request: saif accepted the plan recommendations (split 1,500/547/547, tuning the dropout rate, M = 5, excluding the test corruptions from augmentation with a disclosure in the report, three new sources, cut order). Move to design.
- Work and result: added `guo2017calibration`, `geifman2017selective` and `hendrycks2019corruptions` to [references.bib](literature/review-latex/references.bib), with evidence notes ([Guo](literature/notes/Guo-2017-Temperature-Scaling.md), [Geifman](literature/notes/Geifman-2017-Selective-Classification.md), [Hendrycks](literature/notes/Hendrycks-2019-ImageNet-C.md)). Wrote the design specification D1–D10 in the [experiment README](Experiments/_shared/design.md) and [configs/01-mc-dropout-vs-ensemble.yaml](configs/_base.yaml).
- Verification: the YAML parses; link check passes. ImageNet-C severity parameters were read from the authors' `corruptions.py`.
- Limitation: the PDFs of the three new sources could not be downloaded (HTTP 403). They were read as arXiv HTML and are cited by section, not page; their tables were not checked.
- Remaining: saif signs off the design; implementation.

### 24. 2026-12-01 — Justify every experiment 01 design value

- Request: saif asked for a cited reason behind every decision and number.
- Work and result: rewrote the [design specification](Experiments/_shared/design.md#shared-settings) D1–D10 as tables with a source (paper and page or section) or a stated reason for every value. Values that moved to follow a source: geometric augmentation (Kutlu), weight decay 1e-4, 10,000 bootstrap resamples, batch-1 timing. Recorded Czolbe's 1e-5 learning-rate finding for skin-lesion MC dropout as a caution, with a logged fallback. Synced the [config](configs/_base.yaml) and the [Guo note](literature/notes/Guo-2017-Temperature-Scaling.md) (M = 15 bins).
- Verification: page numbers were checked by text search of the local PDFs with pdftotext. The YAML parses and the link check passes.
- Remaining: saif signs off the design.

### 25. 2026-12-01 — Build the final presentation deck

- Request: build the 15–20 minute course presentation from the RIT template, switch the template's fonts to Calibri, and cover the problem, the robust ML method, and implementation and results. Results do not exist yet, so mark them as placeholders. Numbered after steps 21–23 in PR #7.
- Work and result: saif approved a 19-slide outline. [presentation/build_deck.py](presentation/build_deck.py) generates [presentation/IMGS789_Final_Presentation.pptx](presentation/IMGS789_Final_Presentation.pptx) from the unchanged [template](presentation/template/RIT_Presentation_template.pptx). Every typeface in the theme, masters, layouts and slides is now Calibri, and the embedded Aldrich and Figtree fonts are removed. Content claims come from the Experiment 01 README (PR #7) and the paper notes, with page or section citations on each slide. Every slide has speaker notes with timings, about 17 minutes in total.
- Placeholders: slides 14–16 (accuracy and calibration, risk–coverage and robustness, cost) and the findings box on slide 17. Slide 12 is labelled "planned". The risk–coverage chart on slide 10 uses simulated curves and is labelled as illustrative.
- Verification: the pptx skill validator passed against the template. LibreOffice render of all 19 slides was inspected and the overlap and spacing issues found were fixed. The rendering was checked in LibreOffice, not PowerPoint.
- Remaining: saif's review; fill the results slides after Experiment 01; the final method is chosen after the experiment.

### 26. 2026-12-01 — Split the combined experiment into one experiment per hypothesis

- Request: saif found the combined experiment too big and asked for one experiment per hypothesis, each in its own folder with its own plan and a single focus.
- Work and result: moved the shared settings (data, split, training, calibration method, uncertainty scores, corruptions, metrics, statistics) to [Experiments/_shared/design.md](Experiments/_shared/design.md) as S1–S7, and the planning log to [Experiments/_shared/log.md](Experiments/_shared/log.md). Created six experiments, each with a README (overview, details, one hypothesis with basis and refutation test, outcome) and log: [01 baseline confidence](Experiments/01-baseline-confidence/README.md), [02 MC dropout vs baseline](Experiments/02-mc-dropout-vs-baseline/README.md), [03 ensemble vs MC dropout](Experiments/03-ensemble-vs-mc-dropout/README.md), [04 temperature scaling](Experiments/04-temperature-scaling/README.md), [05 inference cost](Experiments/05-inference-cost/README.md) and [06 corruption robustness](Experiments/06-corruption-robustness/README.md). Old H1–H5 became H02–H06 (H1 is now H03, restricted to ensemble vs MC dropout); H01 is new (baseline vs random). Split the config into [configs/_base.yaml](configs/_base.yaml) plus one file per experiment. Updated the index and template. Retargeted earlier log links to the moved files; their text is unchanged.
- Verification: all YAML files parse; link check passes.
- Remaining: saif signs off each experiment's plan; experiment 01 is implemented first.

### 27. 2026-12-02 — Experiment 01 step 0: sign-off and design freeze

- Request: implement step 0 of the [experiment 01 log](Experiments/01-baseline-confidence/log.md). saif signed off the plan and the shared design on 2026-12-02 and decided D1–D16 (all as recommended; D9 = B lesion groups if ISIC metadata has them, D13 = patience 5 with gain > best + 1e-4 absolute, D14 = keep Adam).
- Work and result: added the decided values to [configs/_base.yaml](configs/_base.yaml) (augmentation probabilities and elastic parameters, HD95 rule, integer coverage index, bootstrap seed 42, gain rule, split grouping) and to [the shared design](Experiments/_shared/design.md). Clarified the S2 LR-schedule and early-stopping rows (halvings at the 6th and 12th epoch without a gain, stop at the 15th), corrected the S2 weight-decay citation (Kutlu used AdamW; this design keeps Adam with coupled L2), and added the empty/empty HD95 value to S6. Changed the 01 README Calibration row and Output line and the 01 config for pixel NLL, Brier and ECE as context. Recorded the sign-off in the [01 log](Experiments/01-baseline-confidence/log.md) and the [shared log](Experiments/_shared/log.md). Changed the status lines from "draft, awaiting sign-off" to signed off in the design, the 01 README and `configs/_base.yaml` and `configs/01-baseline-confidence.yaml`. The configs of experiments 02–06 still say "Draft, awaiting sign-off" because they are not signed off.
- Files: [configs/_base.yaml](configs/_base.yaml), [configs/01-baseline-confidence.yaml](configs/01-baseline-confidence.yaml), [Experiments/_shared/design.md](Experiments/_shared/design.md), [Experiments/_shared/log.md](Experiments/_shared/log.md), [Experiments/01-baseline-confidence/README.md](Experiments/01-baseline-confidence/README.md), [Experiments/01-baseline-confidence/log.md](Experiments/01-baseline-confidence/log.md).
- Verification: both YAML files parse (`uv run --no-project --with pyyaml`, exit 0); `scripts/check_links.py .` reports 287 links, 0 broken.
- Remaining: steps 3–15 of the plan. If D9 option B finds no lesion IDs (step 4a), the plain split is used and the limitation is recorded.

### 28. 2026-12-02 — Experiment 01 steps 1–2: uv environment and config loader

- Request: implement steps 1 and 2 of the plan (D6 = uv).
- Work and result: installed `uv` 0.13.10 with Homebrew. Pinned Python 3.12 (`.python-version`; `requires-python = ">=3.12,<3.13"`). Added the runtime packages and a `dev` group with pytest; pinned `torch==2.15.0`, `segmentation-models-pytorch==0.6.0`, `albumentations==2.0.8`, `numpy==2.5.5` and `pyyaml==6.0.4` in [pyproject.toml](pyproject.toml); [uv.lock](uv.lock) pins all other packages. Added [tests/test_env.py](tests/test_env.py) (imports, interpreter, ResNet34 U-Net forward pass on MPS) and a "Set up" section in the [README](README.md). Added [src/uncertainty_seg/config.py](src/uncertainty_seg/config.py) (`load_config`, `config_hash`) with [tests/test_config.py](tests/test_config.py).
- Verification: after deleting `.venv/`, `uv sync --frozen` exit 0; `uv lock --check` exit 0; `uv run --frozen pytest tests/test_env.py -q` 3 passed, 0 skipped; `torch.backends.mps.is_available()` prints `True`; tomllib finds the 5 `==` pins; `git check-ignore .venv` exit 0; `uv run --frozen pytest tests/test_config.py -q` 5 passed.
- Not verified: `uv sync --frozen` on a clean clone (only on a deleted `.venv/`).
- Remaining: steps 3 and 6–8 can run in parallel.

### 29. 2026-12-02 — Experiment 01 steps 3 and 5–9: data, model, metrics and training code

- Request: implement plan steps 3–11 fast, in one PR (owner: "get to training and running results fast").
- Work and result: added the download and verify script ([scripts/get_isic2018.py](scripts/get_isic2018.py), [src/uncertainty_seg/data/isic.py](src/uncertainty_seg/data/isic.py)), the 256 px cache, dataset and geometric augmentation ([scripts/preprocess_isic2018.py](scripts/preprocess_isic2018.py), [dataset.py](src/uncertainty_seg/data/dataset.py), [transforms.py](src/uncertainty_seg/data/transforms.py)), the ResNet34 U-Net, Dice+BCE loss and Adam ([unet.py](src/uncertainty_seg/models/unet.py), [losses.py](src/uncertainty_seg/models/losses.py)), the metrics, risk–coverage, bootstrap and calibration ([src/uncertainty_seg/evaluation/](src/uncertainty_seg/evaluation/)), pixel entropy and image scores (a)–(d) ([src/uncertainty_seg/uncertainty/](src/uncertainty_seg/uncertainty/)) and the training loop ([train.py](src/uncertainty_seg/train.py), [scripts/train.py](scripts/train.py)). One gain rule (val Dice > best + 1e-4) drives the LR halving, early stop and checkpoint (D13).
- Files: the paths above, `tests/test_*.py`, [.gitignore](.gitignore), [data/README.md](data/README.md).
- Verification: `uv run --frozen pytest -q`: 47 passed, 1 skipped (the network test; it passes with `RUN_NETWORK_TESTS=1`). The scripted LR sequence gives halvings at epochs 9 and 15 and a stop at 18, as in the plan.
- Correction to the plan: step 7 says `math.ceil(0.7 * 10)` gives 8. In IEEE 754 doubles `0.7 * 10 == 7.0`, so it gives 7. The test uses `0.07 * 100 == 7.000000000000001` as the float example.
- Remaining: step 12 (evaluation and the test guard) and later.

### 30. 2026-12-02 — Experiment 01 steps 3–4: data verified and split committed

- Work and result: downloaded ISIC 2018 Task 1 from the new `isic-archive.s3.amazonaws.com/challenges/2018/` URLs to a local directory set through `ISIC_DATA_ROOT` (outside the repository). The input archive came in through 8 parallel HTTP range requests after a single-stream start; the script then examined the zip signature, the byte count (11,165,358,566 and 27,402,895) and the ground-truth MD5. Result: `images=2594 masks=2594 ids_match=True`; 0 masks with no foreground; all mask values in {0, 255}. Wrote [data/checksums/isic2018_task1.sha256](data/checksums/isic2018_task1.sha256) (5,190 entries) and deleted the archives (D8). Archive SHA-256: input `80f98572…675f`, ground truth `99f8b2bb…604c`.
- Step 4a (D9): the ISIC Archive API (`https://api.isic-archive.com/api/v2/images/<id>/`) has the field `metadata.clinical.lesion_id`. It is present for 1,098 of 2,594 images: 1,083 lesions, of which 12 have 2–4 images (27 images). Images without a lesion ID are their own group. [data/splits/isic2018_lesion_groups.csv](data/splits/isic2018_lesion_groups.csv) holds the values.
- Step 4b: [data/splits/isic2018_seed42.csv](data/splits/isic2018_seed42.csv), grouped first-fit split ([split.py](src/uncertainty_seg/data/split.py), [scripts/make_split.py](scripts/make_split.py)): 1,500 / 547 / 547; no lesion in two partitions; SHA-256 `dcdb655296741b2d7258d4dab0fe97ee264ede6b123929051201cd2ac0fd9174`. 508 images have a different partition from the plain split, because the 12 groups change the group permutation.
- Limitation: 1,496 images have no lesion ID in the metadata, so same-lesion images without an ID cannot be grouped.
- Verification: second `get_isic2018.py` run exit 0, "no download needed"; `make_split.py --check` exit 0; `git check-ignore` exit 1 for the split and the manifest, exit 0 for `data/raw/x.jpg`; `tests/test_split.py` 7 passed, including the rebuild of the committed file.
- Remaining: none for steps 3–4. CAUTION: do not change the split after step 11 started.

### 31. 2026-12-02 — Experiment 01 steps 5, 10 and 11: cache, timing probe, baseline training started

- Work and result: `preprocess_isic2018.py` wrote 2,594 images and 2,594 masks to `$ISIC_DATA_ROOT/processed/isic2018_256`. Timing probe (3 epochs, `results/01-baseline-confidence/probe/`): 28.5–30.7 s for epoch 1, 22.9–23.2 s for epochs 2–3, peak MPS driver memory 4,315 MB, peak RSS 702 MB; `encoder_weights_path` and its SHA-256 are non-null. Started the seed 1 baseline at 00:44 (+04) with `nohup caffeinate -i uv run --frozen python scripts/train.py --config configs/01-baseline-confidence.yaml --seed 1`; log `results/01-baseline-confidence/seed1.log`, outputs in `results/01-baseline-confidence/seed1/`.
- Verification: the first 3 epochs of the run equal the probe exactly (loss 0.3968, 0.2628, 0.2145; val Dice 0.7944, 0.8547, 0.8484), so the seeding repeats.
- Not verified: the run is not finished. Projected run time 23 s × 60 epochs ≈ 23 min (range 12–38 min for 30–100 epochs).
- Remaining: record `total_wall_seconds`, best epoch, best val Dice and the LR halvings in the 01 log and `_shared/log.md` when the run ends; back up `best.pt` (D11).

### 32. 2026-12-02 — Owner decisions: aim, boundary maps, secondary metrics, attribution text

- Request: saif decided on 2026-12-02 (relayed by the coordinator): (1) the report frames the project with the expected outcome in the last paragraph of the [proposal abstract](proposal/abstract.md): better identification of unreliable masks, uncertainty that matches the error, the cost, selective review, and a reproducible evaluation of advantages and limits; (2) image score (c) (±5 px boundary band) is no longer "first to drop", and pixel entropy maps near the lesion border are a required figure in each experiment, built from saved outputs with no extra training; (3) three secondary metrics; (4) "no AI attribution" in the experiment READMEs.
- Work and result: added an "Aim" section with the exact text to [Research question.md](<Research question.md>) and [README.md](README.md). Changed plan decision 7 and the score (c) row and added a "Boundary entropy maps" row in [design.md](Experiments/_shared/design.md). Added S6 rows and code for Spearman ρ between the image score and 1 − Dice [`kutlu2026uncerkan`, p. 14, Table 8], pixel error-detection AUROC [`czolbe2021useful`, pp. 7–8] and accepted bad masks (IoU < 0.65; 0.65 is not bad) at 80 % and 90 % coverage [`codella2019isic`, p. 3, Section 2.1] in [secondary.py](src/uncertainty_seg/evaluation/secondary.py) with [tests](tests/test_secondary.py). These metrics change no hypothesis or decision rule. Changed line 19 of the six experiment READMEs to "no AI attribution".
- Verification: `tests/test_secondary.py` 4 passed.
- Remaining: the entropy maps need saved validation logits, which step 12 writes.

### 33. 2026-12-02 — Experiments 01–06 code merged; overnight runner and results summary

- Request: finish all code, then run all training and evaluation overnight in sequence on MPS (owner decision 2026-12-02, full design of plan 5.1: 02 rate sweep p ∈ {0.1, 0.3, 0.5}, pass selection, fallback, seeds 2–3; 03 M = 5; 06 all 5 severities). Owner rule 5.2: detached runs with durable output.
- Work and result: the stage code is in PR [#17](https://github.com/Saifeldin-H/imgs-789-project/pull/17) (01 evaluation, test guard, figures, shared contract), [#18](https://github.com/Saifeldin-H/imgs-789-project/pull/18) (02 MC dropout), [#19](https://github.com/Saifeldin-H/imgs-789-project/pull/19) (03 ensemble, 04 temperature scaling, 05 inference cost) and [#20](https://github.com/Saifeldin-H/imgs-789-project/pull/20) (06 corruptions), all merged. This step adds the overnight runner ([scripts/run_all.py](scripts/run_all.py), [runner.py](src/uncertainty_seg/runner.py)), the results summary ([summary.py](src/uncertainty_seg/summary.py)) and a backup stage. The runner has 33 stages: 9 training runs, the 02 selection stages, val, test and figures of 01–06, the summary and the backup. Each stage runs as its own child process in its own session. A training stage gets one retry. A test stage never retries, never gets `--rerun-reason`, and starts only with `--allow-test` and after its val marker. The summary writes `summary/summary.json` (6 experiments; "not run" for a missing headline) and `summary/figures/*.png`. The backup copies the results root with `rsync -a` and compares the SHA-256 of every `best.pt`. Use is in [scripts/README.md](scripts/README.md).
- Files: [scripts/run_all.py](scripts/run_all.py), [src/uncertainty_seg/runner.py](src/uncertainty_seg/runner.py), [src/uncertainty_seg/summary.py](src/uncertainty_seg/summary.py), [tests/test_runner.py](tests/test_runner.py), [tests/test_summary.py](tests/test_summary.py), [scripts/README.md](scripts/README.md).
- Verification: `tests/test_runner.py` and `tests/test_summary.py` pass with fake stage commands (resume, partial-dir rename, no test stage without `--allow-test` or before its val marker, failure skips only dependants, one training retry, no test retry, stale status, deadline, detached launcher). Dry run of all 33 stages on a 16/16/8-image subset with 2 epochs on MPS in a temporary results root: every stage process exited 0, and the summary has the 6 experiments and 8 figures. The dry run found one runner bug (the summary and backup stages have no marker and were marked failed); it is fixed and a second start skipped the 31 done stages and exited 0. The dry run found no bug in the stage code of #17–#20. `--plan` on the real results root lists 33 stages, 01 seed 1 done, about 6.2 h pending.
- Not verified: the full-size night run. Stage time estimates other than training (18.3 min measured) are not measured yet.
- Remaining: start the night run after the merge; record the results of each experiment in its log.

### 34. 2026-12-02 — Night-1 run finished; results recorded

- Request: run all training and evaluation overnight, then record the results in the experiment READMEs, the presentation and the repository.
- Work and result: the night run finished with 33 stages, 0 failed, 0 skipped (data: ISIC 2018, 1,500 / 547 / 547 images, 256 × 256, Apple M5 Pro, PyTorch MPS). Decisions: 01 supported (ΔAURC random − entropy 0.0461 [0.0389, 0.0536]); 02 not refuted, so MC dropout adds no ranking gain (+0.00085 [−0.00089, +0.00262]); 03 refuted on AURC by the pre-registered comparison (−0.00047 [−0.00309, +0.00216]), while Dice and NLL favour the ensemble, and a post-hoc entropy-versus-entropy analysis gives −0.00325 [−0.00490, −0.00168]; 04 refuted (NLL and ECE fall, AURC rises by +0.00065 [+0.00002, +0.00128] for the baseline); 05 supported (MC dropout 4.43×, ensemble 5.22× at batch 1); 06 refuted at severity 5 (gap larger for 1 of 4 types), with the limitation that severity 5 noise often gives empty masks. The Outcome section of each Experiments README holds the numbers, intervals and citations. The presentation now has the real results, the answer to the aim, the limitations and the references.
- Files: [Experiments/](Experiments/README.md), [presentation/](presentation/README.md), [analysis/data/](analysis/data/README.md).
- Verification: the deck is rebuilt by `presentation/build_deck.py` (exit 0). Each number was compared with the cited results report and the committed headline files. Link check and tests are listed in the PR.
- Remaining: open points for the owner: which AURC comparison is primary in 03 (the pre-registered one is kept), whether to test the ensemble entropy score after scaling in 04, and whether to change the empty-mask handling of the foreground score before any claim on degraded images.


### 35. 2026-12-08 — Repository cleanup and reproducible README

- Request: make the repository clean and coherent, and make the README explain how to reproduce every experiment. No change to results or experiment logic.
- Work and result: audited the branches, tags and commit messages (no AI attribution found; no stray files in history). Rewrote the [README](README.md) with setup from the lock file, data, environment variables, one command block per experiment 01–06, expected outputs and run times, and the figure and summary steps. Removed stale wording ("placeholder", "planned", machine-specific text) from [AGENTS.md](AGENTS.md), [Experiments/README.md](Experiments/README.md), [data/README.md](data/README.md), [analysis/README.md](analysis/README.md), [scripts/README.md](scripts/README.md) and [results/README.md](results/README.md). Added `tests/conftest.py`: the tests failed when `ISIC_DATA_ROOT` was set in the shell (11 failures in `test_config.py` and `test_e06.py`); they now clear both environment variables. Removed `tests/.gitkeep`.
- Files: the files named above, [tests/conftest.py](tests/conftest.py).
- Verification: from a clean clone, `uv sync --frozen`, `pytest -q` (214 passed, 1 skipped), link check, data verify, split check, `run_all.py --plan`, a 1-epoch training on 32 images with 01 val, test and figures, and the 04, 05 and 06 first stages and all figure stages on copies of the night-1 results. Full-size training and the 02, 03 and 06 test stages were not run.
- Remaining: owner review of the pull request.
