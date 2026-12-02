"""Write a plain-English line for every figure and table into the speaker notes.

Run (the .pptx is the source of truth; do NOT rebuild it with build_deck.py):

    uv run python presentation/add_figure_notes.py presentation/IMGS789_Final_Presentation.pptx

What it does
- Finds every picture shape (plots, paper figures, masks) and every native table, in slide
  order, and numbers them: "Figure 1, 2, ..." and "Table 1, 2, ..." across the deck.
- Adds one notes paragraph per item: "Figure x: <plain-English meaning>".
- Idempotent. Paragraphs that start with "Figure <n>: " or "Table <n>: " belong to this
  script. A run removes them and writes them again, so a second run gives the same file
  content. All other notes text (the owner's) is kept as it is.
- Slide XML is never touched: only notes pages change.
- A picture is skipped when it is decorative: alt text or name contains "logo", or it is
  smaller than 0.75 inch on a side. Skipped pictures are listed on stdout.
- A figure is matched to its text by the SHA-1 of the image bytes. An unknown image makes
  the script stop with exit code 1: add a line for it in FIGURES.
"""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import sys
import zipfile

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

# Notes text of each figure, keyed by a short name. _HASHES maps image bytes to the name.
_TEXT = {
    "table_codella": (
        "This is Table 1 of the ISIC 2018 challenge paper. Each row is one of the top five "
        "entries, and the columns show the failure rate (F), the thresholded Jaccard (TJ) and "
        "the mean Jaccard (J). Read the first three columns: the best entry has J = 0.838, but "
        "9.3% of its masks fail, so a good average hides bad single masks "
        "(from Codella et al., 2019)."
    ),
    "mehrtash": (
        "Left: three MRI tasks (prostate, brain tumour, heart). Each dot is one case; the "
        "x-axis is the average uncertainty (entropy) of its predicted mask and the y-axis is "
        "its accuracy score, logit-Dice. The lines fall from top left to bottom right "
        "(r = -0.92, -0.78, -0.77): more uncertain masks are less accurate, so an image-level "
        "uncertainty score is a sensible candidate (from Mehrtash et al., 2020)."
    ),
    "czolbe": (
        "Right: how uncertain four methods are on each kind of pixel, for skin lesions (left "
        "panel) and lung cancer (right panel). TP and TN are correct pixels, FP and FN are "
        "errors; a higher dot means more uncertain. Errors get high uncertainty for every "
        "method, but MC dropout (blue) is also uncertain on correct lesion pixels, so the "
        "simple baseline is hard to beat (from Czolbe et al., 2021)."
    ),
    "unet": (
        "The U-Net. The image goes in on the left, is shrunk step by step to find what is in "
        "it, then grown back on the right to draw the mask. The grey arrows pass fine detail "
        "straight across. Our model uses the same layout with a pretrained ResNet34 on the "
        "shrinking side (from Ronneberger et al., 2015)."
    ),
    "e01_curve": (
        "Large plot, left. The x-axis is how many images we accept without review, from none "
        "(0) to all (1.0). The y-axis is the average error of the accepted images (1 minus "
        "Dice), lower is better. Random order (red, flat at 0.0999) is the worst case, the "
        "perfect order (green, 0.0423) is the best case, and the plain U-Net's entropy (blue, "
        "0.0538) lies close to the perfect one. This is the main result of experiment 01."
    ),
    "e01_best": (
        "Entropy map of the best case (Dice 0.993), top row, first image. Bright means the "
        "model is unsure; cyan is the predicted outline and the green dashed line is the "
        "expert outline. The model is unsure only at the image border, so this mask is "
        "trustworthy."
    ),
    "e01_median": (
        "Entropy map of a typical case (Dice 0.938), top row, second image. The model is "
        "unsure only along the lesion edge, where the two outlines almost agree. This is what "
        "a good mask looks like."
    ),
    "e01_worst": (
        "Entropy map of the worst case (Dice 0.000), top row, third image. The model "
        "predicted no lesion, so there is no cyan outline, and the entropy is low and patchy "
        "over the missed lesion. This is the failure that entropy can miss: a confident "
        "empty mask."
    ),
    "e0203_curve": (
        "Same kind of plot as experiment 01, now for all methods. The x-axis is the share of "
        "images accepted, the y-axis is the average error of the accepted images, lower is "
        "better. The baseline, MC dropout and the two ensembles lie on top of each other "
        "(AURC 0.0519 to 0.0546), well above the perfect order (orange, 0.0405) and well "
        "below random (brown, 0.0931). The point: extra models do not rank bad masks better."
    ),
    "e04_reliability": (
        "Reliability diagrams for the baseline, MC dropout and the ensemble. Left column is "
        "before temperature scaling and right column is after. The x-axis is how confident the "
        "model is, the y-axis is how often it is right, and the grey diagonal is perfect "
        "calibration. Every curve is below the diagonal (over-confident) and moves toward it "
        "after scaling. The point: calibration improves, even though ranking does not."
    ),
    "e05_cost": (
        "Two small plots of cost against ranking quality. The x-axis is time per image "
        "(left: one image at a time, right: 16 at a time; log scale), the y-axis is AURC, "
        "lower is better. The baseline (blue, 7.96 ms at batch 1) is far left and about as "
        "good as the others, which are 3 to 5 times slower. The point: more cost does not "
        "buy a better review order."
    ),
    "e06_corruptions": (
        "Four small plots, left to right: noise, blur, contrast and illumination gradient. "
        "The x-axis is how strong the damage is (0 = clean image, 5 = strongest). The y-axis "
        "is AURC, lower is better; 1.0 means every accepted mask is a failure. Blue is the "
        "baseline, orange is MC dropout, green is the ensemble. Noise and low contrast push "
        "all three methods toward 1.0, blur and illumination barely matter, and no method is "
        "safe under strong damage."
    ),
}

# SHA-1 prefix of the image bytes -> key into _TEXT.
_HASHES = {
    "18b235ce": "table_codella",
    "0afdbbb8": "mehrtash",
    "42ed4930": "czolbe",
    "214bc01e": "unet",
    "26d186a1": "e01_curve",
    "fd71eeb8": "e01_best",
    "bc2a91ee": "e01_median",
    "dabbca34": "e01_worst",
    "0557b9d4": "e0203_curve",
    "0f4b78df": "e04_reliability",
    "63034636": "e05_cost",
    "682e2b99": "e06_corruptions",
}

_MARK = re.compile(r"^(Figure|Table) \d+: ")


def _items(slide):
    """Return (pictures, tables, skipped) of one slide, in reading order."""
    pics, tables, skipped = [], [], []

    def walk(shapes):
        for sh in shapes:
            if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                walk(sh.shapes)
            elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                descr = sh._element.xpath("./p:nvPicPr/p:cNvPr/@descr")
                label = (sh.name + " " + (descr[0] if descr else "")).lower()
                if "logo" in label or sh.width < Inches(0.75) or sh.height < Inches(0.75):
                    skipped.append(sh)
                else:
                    pics.append(sh)
            elif getattr(sh, "has_table", False) and sh.has_table:
                tables.append(sh)

    walk(slide.shapes)
    pics.sort(key=lambda s: (s.left, s.top))
    tables.sort(key=lambda s: (s.top, s.left))
    return pics, tables, skipped


def main(path: str) -> int:
    prs = Presentation(path)
    table_text = TABLES
    fig_n = tab_n = 0
    report, skipped_all, bad = [], [], []
    touched = []  # partnames of the notes pages this run edits
    for sn, slide in enumerate(prs.slides, 1):
        pics, tables, skipped = _items(slide)
        for sh in skipped:
            skipped_all.append((sn, sh.name))
        lines = []
        for sh in pics:
            h = hashlib.sha1(sh.image.blob).hexdigest()
            key = next((k for p, k in _HASHES.items() if h.startswith(p)), None)
            if key is None:
                bad.append((sn, sh.name, h[:8]))
                continue
            fig_n += 1
            lines.append(f"Figure {fig_n}: {_TEXT[key]}")
        for sh in tables:
            tab_n += 1
            key = table_text.get((sn, tab_n))
            if key is None:
                bad.append((sn, sh.name, f"table-{tab_n}"))
                continue
            lines.append(f"Table {tab_n}: {key}")
        if not lines:
            continue
        if not slide.has_notes_slide:
            print(f"slide {sn} has no notes page; add one in PowerPoint first", file=sys.stderr)
            return 1
        touched.append(str(slide.notes_slide.part.partname).lstrip("/"))
        tf = slide.notes_slide.notes_text_frame
        for p in list(tf.paragraphs):
            if _MARK.match(p.text):
                p._p.getparent().remove(p._p)
        rest = tf.paragraphs
        if len(rest) == 1 and not rest[0].text.strip():
            rest[0].text = lines[0]
            lines = lines[1:]
        for line in lines:
            tf.add_paragraph().text = line
        report.append((sn, [ln for ln in tf.text.split("\n") if _MARK.match(ln)]))
    if bad:
        print("No text for these items (add them to the script):", bad, file=sys.stderr)
        return 1
    _splice(prs, path, touched)
    for sn, lns in report:
        for ln in lns:
            print(f"slide {sn}: {ln}")
    for sn, name in skipped_all:
        print(f"skipped slide {sn}: {name}")
    print(f"{fig_n} figures, {tab_n} tables")
    return 0


def _splice(prs, path: str, touched: list[str]) -> None:
    """Copy the original file and replace only the edited notes XML parts.

    python-pptx re-serialises every part on save, which would change slide XML. This keeps
    all other bytes (slides, layouts, rels, content types) exactly as the owner saved them.
    """
    buf = io.BytesIO()
    prs.save(buf)
    new = zipfile.ZipFile(buf)
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w") as dst:
        for info in src.infolist():
            data = new.read(info.filename) if info.filename in touched else src.read(info.filename)
            dst.writestr(info, data, compress_type=info.compress_type)
    shutil.move(tmp, path)


TABLES: dict[tuple[int, int], str] = {
    (10, 1): (
        "The six experiments, one row each. The columns are the experiment number, what it "
        "tests, and the hypothesis we wrote down before the run. The point: every claim was "
        "fixed before we saw any result."
    ),
    (11, 2): (
        "The result of each hypothesis. Read across a row: the hypothesis, the decision "
        "(supported, not refuted or refuted), the key number with its 95% interval, and a "
        "short reading. Two are supported, one is not refuted, three are refuted, and "
        "foreground entropy closes 80% of the gap to the perfect order in experiment 01."
    ),
    (14, 3): (
        "Calibration before and after temperature scaling, for the baseline, MC dropout and "
        "the ensemble. tau is the one number fitted per model; every tau is above 1, so all "
        "models were over-confident. NLL and ECE (lower is better) fall in every row, while "
        "the AURC change is slightly positive, which means the ranking gets a little worse."
    ),
    (15, 4): (
        "The cost of each method. Read each row: number of passes, milliseconds per image at "
        "batch 1 and batch 16 with the ratio to the baseline, training hours and checkpoint "
        "size. MC dropout with 5 passes costs 4.43 times the baseline and the 5-member "
        "ensemble 5.22 times, so cost grows with passes and members."
    ),
    (16, 5): (
        "The test of the corruption hypothesis at the strongest damage (severity 5). Each row "
        "is one corruption; the number is how much the ensemble's advantage over the baseline "
        "changed compared with clean images, with its 95% interval. Only illumination grows, "
        "and only just; under noise and low contrast the ensemble ranks worse."
    ),
    (18, 6): (
        "The three methods side by side. Read left to right: time per image, cost compared "
        "with the baseline, Dice, NLL, AURC, and how many of the 47 bad masks are still "
        "accepted at 80% coverage (baseline 11 of 47, MC dropout 7 of 47, ensemble 8 of 44). Cost rises 4 to 5 times, but the review "
        "order barely improves."
    ),
}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
