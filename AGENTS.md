# IMGS-789 repository guide

## Project

This repository supports Saifeldin Hassan’s IMGS-789 final project: uncertainty-aware skin lesion segmentation using Bayesian deep learning.

The research question is recorded in [Research question.md](<Research question.md>). The project compares deterministic U-Net confidence, MC dropout, and deep ensembles under controlled image degradation.

Measure mask accuracy, probability calibration, image-level selective review, and computational cost separately. The project currently contains literature and proposal materials. Model training and experimental results are not yet recorded.

## Repository map

| Path | Purpose |
|---|---|
| `Project - main.md` | Project proposal and intended experiment |
| `Research question.md` | Current research question |
| `Research log.md` | Sequential record of work, decisions, verification, and remaining tasks |
| `Resources/` | Nine source-paper PDFs |
| `reading order.md` | Suggested reading sequence |
| `Literature-Review/main.tex` | Editable literature review draft |
| `Literature-Review/references.bib` | Bibliography and established citation keys |
| `Literature-Review/README.md` | Review scope and build instructions |
| `Artifacts/literature-review.md` | Extended synthesis with embedded source evidence |
| `Artifacts/literature-review-draft.pdf` | Compiled draft: two body pages and one reference page |
| `Artifacts/paper-notes/` | Detailed paper notes and source-page images |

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

Keep permanent project documentation at the repository root. The user requested literature-review deliverables and supporting evidence in `Artifacts/`.

Keep downloaded datasets, model weights, training outputs, temporary environments, and LaTeX intermediates out of Git. Follow `.gitignore`.
