# Final report

`main.tex` is the final report. It holds only the preamble and `\input{}`s one file per section from `sections/`:

| File | Section |
|---|---|
| `sections/abstract.tex` | Abstract |
| `sections/introduction.tex` | Introduction |
| `sections/related-work.tex` | Related Work |
| `sections/methods.tex` | Methods |
| `sections/experimental-setup.tex` | Experimental Setup |
| `sections/results.tex` | Results |
| `sections/discussion.tex` | Discussion |
| `sections/conclusion.tex` | Conclusion |
| `sections/appendix.tex` | Optional appendix (commented out in `main.tex`) |

Edit section files, not `main.tex`, when writing content. Each section has a `\label{sec:...}` for cross-references.

The bibliography is shared with the literature review: [`../literature/review-latex/references.bib`](../literature/review-latex/references.bib). Keep the existing citation keys and add new entries there.

Figures: put report-only figures in `figures/`; final analysis figures stay in `../analysis/figures/`. Both are on the `\graphicspath`, so use `\includegraphics{name}` without a folder.

Build from this folder with `latexmk -pdf -halt-on-error main.tex` or `tectonic main.tex`. Git ignores the LaTeX build files and `main.pdf`.
