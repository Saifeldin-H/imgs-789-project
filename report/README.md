# Final report

`main.tex` is the final report. It has the sections Introduction, Related Work, Methods, Experiments, Results, Discussion, and Conclusion. It uses the bibliography in [`../literature/review-latex/references.bib`](../literature/review-latex/references.bib); keep the existing citation keys.

Build from this folder with `latexmk -pdf -halt-on-error main.tex` or `tectonic main.tex`. Git ignores the LaTeX build files and `main.pdf`. Include figures from `../analysis/figures/`.
