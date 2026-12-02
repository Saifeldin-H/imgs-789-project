# Presentation

Final presentation (15–20 minutes) built from the RIT template.

| File | Purpose |
|---|---|
| `IMGS789_Final_Presentation.pptx` | The deck: 21 slides with speaker notes and timings, with the night-1 results |
| `build_deck.py` | Script that generates the deck from the template |
| `template/RIT_Presentation_template.pptx` | Original RIT template, unchanged |

The script switches every font in the template to Calibri (theme, masters, layouts, slides) and removes the embedded Aldrich and Figtree fonts.

Structure: problem and aim (slides 3–5), method and setup (6–9), six experiments and results (10–16), outcome (17–18), future work (19), references (20), closing (21). Slides 2–21 carry a slide number.

Slides 3, 5 and 6 reproduce figures from the cited papers (`figures/paper-*.png`, each with a caption that names the paper, figure and page). The equations on slides 7 and 8 are native PowerPoint equations (Office Math, written as OMML by `build_deck.py`). The decision table on slide 11 is a native table. The results slides use the figures in `presentation/figures/` (copies of the night-1 summary figures; the deck never reads files outside the repository) and the numbers in the Outcome section of each experiment README. The pre-registered decision of each experiment is shown as the result; the entropy-versus-entropy comparison in experiment 03 is labelled as a post-hoc sensitivity analysis.

Rebuild:

```bash
python presentation/build_deck.py presentation/template/RIT_Presentation_template.pptx \
    presentation/IMGS789_Final_Presentation.pptx
```

Requires `python-pptx`, `lxml` and `pillow` (all in `pyproject.toml`; run with `uv run python presentation/build_deck.py ...`). Edits made directly in PowerPoint are lost on rebuild, so either edit the script or stop using it once you start hand-editing the deck.

Speaker-notes lines "Figure x: ..." and "Table y: ..." come from `add_figure_notes.py` (`uv run python presentation/add_figure_notes.py presentation/IMGS789_Final_Presentation.pptx`; safe to run again). After hand edits in PowerPoint, do not rebuild the deck with `build_deck.py`: the .pptx is now the source.
