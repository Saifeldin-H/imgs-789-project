# Research log

This log records the work completed for the IMGS-789 final project. Entries follow the session’s sequence. Dates use Asia/Dubai time.

## Current status

- Topic: uncertainty-aware skin lesion segmentation using Bayesian deep learning.
- Research question: [Research question.md](<Research question.md>).
- Completed: nine-paper reading, extended synthesis, report planning, and a cited two-page literature review draft.
- Published: the literature-review materials and image correction reached `main` through PRs #1 and #2.
- Project documentation: the root research question, research log, and agent guide. Publication and cleanup are tracked below.
- Experiments: no dataset preparation, model training, corruption evaluation, or experimental results are recorded in this session.
- Remaining research: implement the proposed comparison and test its hypotheses. The draft remains subject to the student’s review.

## Sequential record

### 1. 2026-11-15 — Inspect the project context and paper collection

- Request: read every paper in `Resources/` and prepare material for a literature review.
- Work and result: inspected the proposal, reading order, review README, LaTeX template, bibliography, and proposal PDF.
- Files: [proposal](<Project - main.md>), [reading order](<reading order.md>), [review instructions](Literature-Review/README.md), and [proposal PDF](Artifacts/IMGS789_Project_Proposal_Saifeldin_Hassan.pdf).
- Verification: identified nine local source-paper PDFs. The template and original bibliography already existed before this work.
- Remaining: read and compare the papers.

### 2. 2026-11-15 — Assign one Orca worker per paper

- Work and result: started nine independent Codex workers through Orca orchestration. Each worker received one complete PDF and the shared project context.
- Papers: Codella; Ronneberger; Gal and Ghahramani; Lakshminarayanan; Czolbe; Mehrtash; Mirikharaji; Singh; Kutlu and Çolak.
- Method: extracted page-labelled text with temporary Python tools. Workers inspected important source figures and tables.
- Verification: all nine workers reported successful completion. The work used the supplied PDFs; no broader novelty search was completed.
- Remaining: synthesize and check the evidence.

### 3. 2026-11-15 — Produce detailed paper evidence notes

- Work and result: collected nine evidence notes covering questions, methods, data, metrics, findings, limitations, and citation boundaries.
- Files: [paper notes](Artifacts/paper-notes/), with 38 retained source-page images.
- Verification: workers reported complete readings and visual checks. Notes distinguish local preprint versions from unverified publisher versions.
- Important limits: several papers contain inconsistent counts, equations, metrics, or protocols. The notes preserve those qualifications.
- Remaining: combine the findings into an integrated review.

### 4. 2026-11-15 — Write the extended literature review

- Work and result: produced an approximately 4,900-word review with summaries of all nine papers, thematic synthesis, and project recommendations.
- File: [extended literature review](Artifacts/literature-review.md).
- Initial destination: `/Users/saif/Documents/ai-reports/Final project/2026-11-15-literature-review/`.
- Verification: checked central numerical claims against source text, nine evidence-note links, and all existing BibTeX keys.
- Decision: separate mask accuracy, probability calibration, whole-image review, and computational cost.
- Limit: the supplied collection supports a bounded project rationale, not a literature-wide novelty claim.

### 5. 2026-11-15 — Add review materials to repository artifacts

- Request: put the literature review in the repository’s artifacts folder.
- Work and result: created branch `literature-review-artifact` with `git wt add`. Copied the review, nine notes, and 38 source images into `Artifacts/`.
- Verification: all relative links resolved. The main checkout remained unchanged during editing.
- Remaining: prepare the shorter course report.

### 6. 2026-11-15 — Plan the two-page report

- Request: plan a report that identifies key themes, analyzes credible sources, explains foundations, and states literature gaps.
- Work and result: defined four sections and three themes: uncertainty and annotation ambiguity; accuracy and calibration; review decisions and computation.
- Core sources: Czolbe, Mehrtash, D-LEMA, SkiNet, and UncerKAN-Mamba. Four additional sources support the dataset and methods.
- Artifact: `/Users/saif/Documents/ai-reports/Final project/2026-11-15-literature-review/two-page-report-plan.md`.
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
- Work and result: replaced placeholders in [main.tex](Literature-Review/main.tex). Preserved Research Problem, Methodological Foundations, Evidence Across Studies, and Gap and Project Rationale.
- Files: [LaTeX source](Literature-Review/main.tex), [build instructions](Literature-Review/README.md), and [compiled draft](Artifacts/literature-review-draft.pdf).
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
- File: [extended literature review](Artifacts/literature-review.md), with captions, attribution, and page references.
- Verification: all nine image paths resolved to valid PNG files. `git diff --check` passed.
- Publication: squash-merged [PR #2](https://github.com/Saifeldin-H/imgs-789-project/pull/2) as `a1b7b3b`.
- Verification: local `main` became clean and current. The two-page LaTeX draft did not change.

### 11. 2026-11-15 — Save the research question

- Request: save the exact question as `Research question.md`.
- Work and result: created branch and worktree `research-question`. Saved the exact sentence in [Research question.md](<Research question.md>) at the worktree root.
- Verification: the file contains the requested wording. The file remained uncommitted at completion of that step.
- Remaining: publication was not part of that save request.

### 12. 2026-11-15 — Add the research log and agent instructions

- Request: create this sequential log and a root agent guide that requires agents to update the log.
- Work and result: created [Research log.md](<Research log.md>) and [AGENTS.md](AGENTS.md) in the existing `research-question` worktree.
- Naming: used the standard `AGENTS.md` filename for automatic agent discovery.
- Instructions: require dated chronological updates after substantive work and before session completion or handoff. Preserve failures, evidence, decisions, and remaining tasks.
- Agreements: updated `/Users/saif/Documents/ai-reports/AGREEMENTS.md` with the repository-specific convention and a dated changelog entry.
- Verification: checked relative file links, sequential step numbering, the exact saved research question, and Git whitespace checks.
- Remaining: the three root documents are local and uncommitted. No additional merge was requested for these documents.

### 13. 2026-11-15 — Publish root documents and remove session worktrees

- Request: push all current changes and delete the worktrees.
- Work and result: checked every registered worktree for tracked, untracked, and ignored files before removal.
- Verification: both literature-review worktrees were clean and had no extra files. Their exact heads matched merged PRs #1 and #2.
- Cleanup completed: removed `literature-review-artifact` and `literature-review-images` with `git wt rm`, including their local branches.
- Publication: committed and pushed the three root documents; opened [PR #3](https://github.com/Saifeldin-H/imgs-789-project/pull/3) into `main`.
- Final cleanup: after the pull request merges, fast-forward the main checkout and remove `research-question` with `git wt rm`.
- Preservation: retain the main checkout, repository contents, and published history. Do not force removal of uncommitted or unpublished work.
