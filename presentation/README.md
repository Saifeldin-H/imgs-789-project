# Presentation

Final presentation (15–20 minutes) built from the RIT template.

| File | Purpose |
|---|---|
| `IMGS789_Final_Presentation.pptx` | The deck: 19 slides with speaker notes and timings |
| `build_deck.py` | Script that generates the deck from the template |
| `template/RIT_Presentation_template.pptx` | Original RIT template, unchanged |

The script switches every font in the template to Calibri (theme, masters, layouts, slides) and removes the embedded Aldrich and Figtree fonts.

Structure: problem and significance (slides 3–5), robust ML method (6–11), implementation and results (12–16), conclusion (17), references (18).

Slides 14–16 and the findings box on slide 17 are **placeholders** marked "Results pending". Fill them after Experiment 01 runs, using figures from `analysis/figures/`; do not make separate copies of results for the slides. The risk–coverage chart on slide 10 is simulated and labelled as illustrative.

Rebuild:

```bash
python presentation/build_deck.py presentation/template/RIT_Presentation_template.pptx \
    presentation/IMGS789_Final_Presentation.pptx
```

Requires `python-pptx`, `lxml` and `numpy`. Edits made directly in PowerPoint are lost on rebuild, so either edit the script or stop using it once you start hand-editing the deck.
