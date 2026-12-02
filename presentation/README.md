# Presentation

Final presentation (15–20 minutes) built from the RIT template.

| File | Purpose |
|---|---|
| `IMGS789_Final_Presentation.pptx` | The deck: 20 slides with speaker notes and timings, with the night-1 results |
| `build_deck.py` | Script that generates the deck from the template |
| `template/RIT_Presentation_template.pptx` | Original RIT template, unchanged |

The script switches every font in the template to Calibri (theme, masters, layouts, slides) and removes the embedded Aldrich and Figtree fonts.

Structure: problem and significance (slides 3–4), robust ML method (5–9), implementation and results (10–16), conclusion (17–18), references (19), closing (20).

The results slides use the figures in `presentation/figures/` (copies of the night-1 summary figures; the deck never reads files outside the repository) and the numbers in the Outcome section of each experiment README. The risk–coverage chart on slide 8 is simulated and labelled as illustrative. The pre-registered decision of each experiment is shown as the result; the entropy-versus-entropy comparison in experiment 03 is labelled as a post-hoc sensitivity analysis.

Rebuild:

```bash
python presentation/build_deck.py presentation/template/RIT_Presentation_template.pptx \
    presentation/IMGS789_Final_Presentation.pptx
```

Requires `python-pptx`, `lxml` and `numpy`. Edits made directly in PowerPoint are lost on rebuild, so either edit the script or stop using it once you start hand-editing the deck.
