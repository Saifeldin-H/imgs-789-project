"""Build the IMGS 789 final presentation from the RIT template.

Usage:
    python presentation/build_deck.py presentation/template/RIT_Presentation_template.pptx \
        presentation/IMGS789_Final_Presentation.pptx

Every font in the template (theme, masters, layouts, slides) is switched to Calibri.
Results slides use figures from presentation/figures/ and numbers from the night-1 results.
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

SRC, OUT = sys.argv[1], sys.argv[2]
FONT = "Calibri"

ORANGE = RGBColor(0xF3, 0x70, 0x21)   # RIT orange used on the template's closing slide
TINT = RGBColor(0xFD, 0xE6, 0xD5)     # light orange for highlight panels
DARK = RGBColor(0x26, 0x26, 0x26)
MUTED = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xC8, 0xC8, 0xC8)

prs = Presentation(SRC)
tpl = list(prs.slides)               # 0 title, 1 contents, 2 content, 3 conclusion, 4 thank you
CONTENT_LAYOUT = tpl[2].slide_layout


# ---------------------------------------------------------------- helpers
def _font(run, size, color, bold=False, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color


def _bullet(paragraph, char="•", indent=0.18):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(indent)))
    for tag in ("a:buNone", "a:buChar", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", FONT)
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", char)


def text(slide, x, y, w, h, paras, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, margin=0.04, space_after=4, name=None):
    """paras: list of str | list[(text, opts)] | {"runs"/"text", "bullet", "size", ...}."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        spec = para if isinstance(para, dict) else {"runs": para}
        runs = spec.get("runs", spec.get("text"))
        if isinstance(runs, str):
            runs = [(runs, {})]
        p.alignment = spec.get("align", align)
        p.space_after = Pt(spec.get("space_after", space_after))
        if spec.get("bullet"):
            _bullet(p)
        for t, o in runs:
            r = p.add_run()
            r.text = t
            _font(r, o.get("size", spec.get("size", size)), o.get("color", spec.get("color", color)),
                  o.get("bold", spec.get("bold", bold)), o.get("italic", False))
    return tb


def box(slide, x, y, w, h, fill=WHITE, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.06, dash=False, line_w=1.0, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
        if dash:
            s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    s.shadow.inherit = False
    s.text_frame.text = ""
    return s


def boxtext(slide, x, y, w, h, paras, fill=WHITE, line=None, size=14, color=DARK,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, pad=0.12, dash=False, name=None, **kw):
    b = box(slide, x, y, w, h, fill=fill, line=line, dash=dash, name=name)
    text(slide, x + pad, y + pad * 0.8, w - 2 * pad, h - 1.6 * pad, paras, size=size,
         color=color, align=align, anchor=anchor, **kw)
    return b


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.5, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


FIG = Path(__file__).resolve().parent / "figures"


def pic(slide, name, x, y, w=None, h=None):
    """Add a figure from presentation/figures/ at the given width or height (inches)."""
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def pic_crop(slide, name, box_px, x, y, w):
    """Add a crop (left, top, right, bottom in pixels) of a figure at width w inches."""
    l, t, r, b = box_px
    with Image.open(FIG / name) as im:
        im = im.convert("RGB").crop(box_px)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    return slide.shapes.add_picture(buf, Inches(x), Inches(y), Inches(w), Inches(w * (b - t) / (r - l)))


SECTIONS = {1: "01  PROBLEM AND SIGNIFICANCE", 2: "02  ROBUST ML METHOD",
            3: "03  IMPLEMENTATION AND RESULTS", 4: "04  CONCLUSION"}


def new_slide(title, section=None, notes=None, cite=None):
    s = prs.slides.add_slide(CONTENT_LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(3.9), Inches(0.04), Inches(5.85), Inches(0.7)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = ""
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = title
    _font(r, 22, DARK, bold=True)
    if section:
        text(s, 0.4, 0.86, 6.0, 0.3, [SECTIONS[section]], size=11, color=ORANGE, bold=True,
             margin=0, name="Section kicker")
    if cite:
        text(s, 0.4, 5.2, 9.2, 0.32, [cite], size=10, color=MUTED, margin=0,
             anchor=MSO_ANCHOR.BOTTOM, name="Sources")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def pending_tag(slide, label="RESULTS PENDING  ·  filled after Experiment 01 runs"):
    b = box(slide, 5.35, 0.84, 4.25, 0.32, fill=ORANGE, radius=0.5, name="Pending tag")
    tf = b.text_frame
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    _font(r, 11, WHITE, bold=True)


def table(slide, x, y, w, h, rows, col_w=None, size=12, first_col_bold=True, name=None):
    gt = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        gt.name = name
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK if ri == 0 else WHITE
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 or not str(val).strip("—–") == "" else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            _font(r, size, WHITE if ri == 0 else (MUTED if val == "—" else DARK),
                  bold=(ri == 0) or (ci == 0 and first_col_bold))
    return tbl


# ---------------------------------------------------------------- slide 1: title
s1 = tpl[0]
for sh in s1.shapes:
    if not sh.has_text_frame:
        continue
    if sh.text_frame.text.startswith("Project Title"):
        tf = sh.text_frame
        tf.text = ""
        for i, (line, sz) in enumerate([("Uncertainty-Aware Skin Lesion Segmentation", 32),
                                        ("Using Bayesian Deep Learning", 24)]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = line
            _font(r, sz, ORANGE if i == 0 else DARK, bold=(i == 0))
    elif sh.text_frame.text.startswith("Department"):
        sh.top = Inches(2.3)
        tf = sh.text_frame
        tf.text = ""
        r = tf.paragraphs[0].add_run()
        r.text = "IMGS 789  ·  Final Project"
        _font(r, 18, DARK, bold=True)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    elif sh.text_frame.text.startswith("Team"):
        tf = sh.text_frame
        tf.text = ""
        for i, (line, b) in enumerate([("Saifeldin Hassan", True), ("Student ID 814000896", False),
                                       ("December 2026", False)]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = line
            _font(r, 16, DARK, bold=b)
s1.notes_slide.notes_text_frame.text = (
    "~30 s. Introduce the project: we segment skin lesions and ask whether the model can tell us "
    "which of its masks not to trust, especially when the image quality degrades.")

# ---------------------------------------------------------------- slide 2: contents
s2 = tpl[1]
toc = {"01": "Problem and why it matters", "02": "Robust ML method",
       "03": "Implementation and results", "04": "Conclusion"}
for sh in list(s2.shapes):
    if not sh.has_text_frame:
        continue
    t = sh.text_frame.text.strip()
    key = t[:2]
    if key in toc:
        sh.width = Inches(3.7)
        tf = sh.text_frame
        tf.word_wrap = True
        tf.text = ""
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = key + "   "
        _font(r, 24, ORANGE, bold=True)
        r = p.add_run()
        r.text = toc[key]
        _font(r, 18, DARK, bold=True)
    elif t == "":
        sh._element.getparent().remove(sh._element)
    elif t.startswith("TABLE"):
        tf = sh.text_frame
        tf.text = ""
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = "CONTENTS"
        _font(r, 20, DARK, bold=True)
s2.notes_slide.notes_text_frame.text = (
    "~30 s. Three parts, matching the brief: the problem and why it matters, the robust ML method, "
    "then the implementation and results, followed by a short conclusion.")

# ---------------------------------------------------------------- 3: the task
s = new_slide("Segmenting skin lesions", 1,
              cite="Codella et al. 2019, pp. 2–4, p. 10, Table 1 (ISIC 2018 Task 1; the 0.65 Jaccard cut-off is the challenge's failure rule, not a clinical threshold).",
              notes="~1 min. Task 1 of ISIC 2018: given a dermoscopic image, output a binary lesion mask. "
                    "2,594 training images have expert masks; validation and test masks were withheld at "
                    "challenge time, so we split the 2,594 ourselves. Boundaries feed later diagnosis steps, "
                    "so a bad boundary propagates. Real images are hard: low contrast, uneven lighting, hair "
                    "and other occlusion, and fuzzy borders. The 2018 winner averaged Jaccard 0.838, but 9.3% of "
                    "its masks fell below 0.65, the challenge's failure line; the top five teams failed on 7.9 to "
                    "9.3%. The average does not say which masks are bad: that is the gap this project targets.")
# schematic: image -> model -> mask
box(s, 0.5, 1.45, 1.6, 1.6, fill=RGBColor(0xE8, 0xC4, 0xA8), radius=0.04, name="Dermoscopy image")
les = box(s, 0.85, 1.8, 0.95, 0.85, fill=RGBColor(0x6B, 0x3E, 0x2E), shape=MSO_SHAPE.OVAL)
for hx in (0.6, 1.25, 1.7):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(hx), Inches(1.5), Inches(hx + 0.35), Inches(2.95))
    c.line.color.rgb = RGBColor(0x3A, 0x2A, 0x20)
    c.line.width = Pt(0.75)
arrow(s, 2.2, 2.25, 2.75, 2.25, color=DARK, width=2)
boxtext(s, 2.8, 1.85, 1.2, 0.8, [{"runs": "U-Net", "bold": True, "align": PP_ALIGN.CENTER}],
        fill=DARK, color=WHITE, size=16, anchor=MSO_ANCHOR.MIDDLE)
arrow(s, 4.05, 2.25, 4.6, 2.25, color=DARK, width=2)
box(s, 4.65, 1.45, 1.6, 1.6, fill=DARK, radius=0.04, name="Mask")
box(s, 5.0, 1.8, 0.95, 0.85, fill=WHITE, shape=MSO_SHAPE.OVAL)
text(s, 0.5, 3.12, 1.6, 0.3, ["Dermoscopic image"], size=12, color=MUTED, align=PP_ALIGN.CENTER, margin=0)
text(s, 4.65, 3.12, 1.6, 0.3, ["Lesion mask"], size=12, color=MUTED, align=PP_ALIGN.CENTER, margin=0)
boxtext(s, 0.5, 3.5, 5.75, 1.6, [
    {"runs": [("ISIC 2018 Task 1  ", {"bold": True, "color": ORANGE}),
              ("lesion boundary segmentation", {"bold": True})]},
    {"runs": "2,594 training images with expert masks", "bullet": True},
    {"runs": "Validation and test masks withheld, so we split the 2,594 ourselves", "bullet": True},
    {"runs": "The 2018 winner: mean Jaccard 0.838, yet 9.3% of its masks failed (Jaccard < 0.65)", "bullet": True},
], size=14)
text(s, 6.6, 1.3, 3.0, 0.35, ["What makes it hard"], size=16, bold=True, margin=0)
for i, (head, body) in enumerate([("Low contrast", "Lesion close to skin tone"),
                                  ("Uneven lighting", "Shading across the field"),
                                  ("Occlusion", "Hair, rulers, bubbles"),
                                  ("Fuzzy borders", "No crisp edge to follow")]):
    y = 1.75 + i * 0.83
    boxtext(s, 6.6, y, 3.0, 0.7, [{"runs": head, "bold": True, "space_after": 0},
                                  {"runs": body, "color": MUTED, "size": 13}], size=14, pad=0.1)

# ---------------------------------------------------------------- 5: gap + RQ
s = new_slide("Why uncertainty is not solved yet", 1,
              cite="Mehrtash et al. 2020, pp. 6–8, 12 · Czolbe et al. 2021, pp. 7–8, Fig. 4 · Kutlu & Çolak 2026, p. 18, Table 12 (their own protocol).",
              notes="~1.5 min. Three findings from the literature motivate the study. One: calibration depends on "
                    "method, task and metric, so you cannot assume a method is calibrated. Two: on ISIC skin "
                    "images, a plain U-Net's entropy already tracks pixel errors, and MC dropout stays uncertain "
                    "on many correct pixels, so the simple baseline is hard to beat. Three: cost differs a lot; "
                    "one paper reports 137 ms for MC dropout versus 23 ms for a 3-model ensemble. Nobody has "
                    "tested these methods for whole-image review under controlled dermoscopic corruption. "
                    "Read the research question.")
cards = [("Calibration is not guaranteed",
          "Calibration varies by method, task and metric. No method is calibrated everywhere.", "Mehrtash 2020"),
         ("The baseline is strong",
          "A plain U-Net's entropy already tracks pixel errors on ISIC; MC dropout stays uncertain on correct skin pixels.",
          "Czolbe 2021"),
         ("Uncertainty is not free",
          "Reported latency: MC dropout 136.8 ms vs 3-model ensemble 23.1 ms per image.", "Kutlu 2026")]
for i, (h, b, c) in enumerate(cards):
    x = 0.5 + i * 3.05
    boxtext(s, x, 1.3, 2.9, 2.05, [{"runs": h, "bold": True, "size": 15, "space_after": 6},
                                   {"runs": b, "size": 13},
                                   {"runs": c, "size": 11, "color": ORANGE, "bold": True}], size=13)
boxtext(s, 0.5, 3.55, 9.0, 1.5, [
    {"runs": "RESEARCH QUESTION", "size": 11, "bold": True, "color": ORANGE, "space_after": 2},
    {"runs": "At matched whole-image coverage, how does retained mean Dice loss compare among deterministic "
             "U-Net confidence, MC dropout and deep ensembles, on clean and corrupted ISIC 2018 images?",
     "size": 16, "bold": True}], fill=DARK, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, pad=0.2)

# ---------------------------------------------------------------- 6: pipeline
s = new_slide("Method at a glance", 2,
              cite="Pipeline from the shared design (Experiments/_shared/design.md, S1–S7), run as six experiments.",
              notes="~1 min. The whole method on one slide. Split once. Train three kinds of model on identical "
                    "settings. Fit one temperature per method on clean validation data. Turn the probabilities "
                    "into pixel uncertainty, then into one score per image. Accept the lowest-uncertainty images "
                    "and defer the rest to a human. Evaluate with risk-coverage curves on clean test images and "
                    "on 20 corrupted versions. Robustness here means: does the uncertainty still flag the bad "
                    "masks when the images shift?")
row1 = [("1  Data", "ISIC 2018, split once\n1,500 / 547 / 547"),
        ("2  Three models", "Deterministic · MC dropout · Deep ensemble"),
        ("3  Calibrate", "Temperature scaling on clean validation"),
        ("4  Pixel uncertainty", "Entropy; variance across passes")]
row2 = [("5  Image score", "One number per image, rule chosen on validation"),
        ("6  Accept or defer", "Lowest scores accepted; rest go to review"),
        ("7  Risk–coverage", "Error kept vs share accepted")]
W, H, G = 2.1, 1.35, 0.2
for i, (h, b) in enumerate(row1):
    x = 0.5 + i * (W + G + 0.03)
    boxtext(s, x, 1.3, W, H, [{"runs": h, "bold": True, "color": ORANGE, "size": 14},
                              {"runs": b, "size": 13}])
    if i < 3:
        arrow(s, x + W + 0.02, 1.3 + H / 2, x + W + G + 0.01, 1.3 + H / 2, color=DARK)
xs = [0.5 + i * (W + G + 0.03) for i in range(4)]
arrow(s, xs[3] + W / 2, 1.3 + H + 0.02, xs[3] + W / 2, 3.2 - 0.02, color=DARK)
for j, (h, b) in enumerate(row2):
    x = xs[3 - j]
    boxtext(s, x, 3.2, W, H, [{"runs": h, "bold": True, "color": ORANGE, "size": 14},
                              {"runs": b, "size": 13}], fill=WHITE)
    if j < 2:
        arrow(s, x - 0.02, 3.2 + H / 2, xs[3 - j - 1] + W + 0.02, 3.2 + H / 2, color=DARK)
boxtext(s, xs[0], 3.2, W, H, [{"runs": "Robustness test", "bold": True, "size": 14},
                              {"runs": "4 corruptions × 5 severities, test images only", "size": 13}],
        fill=TINT, line=ORANGE, dash=True)
arrow(s, xs[0] + W + 0.02, 3.2 + H / 2, xs[1] - 0.02, 3.2 + H / 2, color=ORANGE, dash=True)

# ---------------------------------------------------------------- 7: backbone
s = new_slide("One backbone for every method", 2,
              cite="Ronneberger et al. 2015, pp. 2–7 · Kutlu & Çolak 2026, pp. 6–8, 12 · Czolbe et al. 2021, pp. 5–7 · Gal & Ghahramani 2016, pp. 3–4.",
              notes="~1 min. All three methods share one network so that only the uncertainty method differs. "
                    "U-Net's skip connections carry fine detail from the encoder to the decoder, which suits "
                    "precise masks from a small dataset. We use an ImageNet-pretrained ResNet34 encoder; that is "
                    "an adaptation of the original U-Net and we state it. Same loss, optimiser and schedule for "
                    "all. The orange dots show where the MC dropout variant adds dropout: the bottleneck and "
                    "after each decoder block. The deterministic and ensemble models have no dropout.")
bx = 0.55
encx = [bx + 0.45 * i for i in range(4)]
ys = [1.6 + 0.6 * i for i in range(5)]
bw, bh = 0.34, 0.44
botx = bx + 0.45 * 4
decx = [2 * (botx + bw / 2) - (ex + bw) for ex in encx]
for i in range(4):
    box(s, encx[i], ys[i], bw, bh, fill=DARK, radius=0.1)
    box(s, decx[i], ys[i], bw, bh, fill=RGBColor(0x7F, 0x7F, 0x7F), radius=0.1)
    arrow(s, encx[i] + bw, ys[i] + bh / 2, decx[i], ys[i] + bh / 2, color=ORANGE, width=1.25, dash=True)
    nx_e = encx[i + 1] if i < 3 else botx
    nx_d = decx[i + 1] if i < 3 else botx
    arrow(s, encx[i] + bw / 2, ys[i] + bh, nx_e + bw / 2 - 0.05, ys[i + 1], color=DARK, width=1.25)
    arrow(s, nx_d + bw / 2 + 0.05, ys[i + 1], decx[i] + bw / 2, ys[i] + bh, color=DARK, width=1.25)
box(s, botx, ys[4], bw, bh, fill=DARK, radius=0.1)
for (dx, dy) in [(botx, ys[4])] + [(decx[i], ys[i]) for i in range(4)]:
    box(s, dx + bw - 0.1, dy - 0.07, 0.17, 0.17, fill=ORANGE, shape=MSO_SHAPE.OVAL)
text(s, 0.4, 1.2, 2.4, 0.3, ["Encoder: ResNet34 (ImageNet)"], size=12, bold=True, margin=0)
text(s, decx[0] - 1.0, 1.2, 1.85, 0.3, ["Decoder"], size=12, bold=True, margin=0, align=PP_ALIGN.RIGHT)
text(s, botx + bw + 0.15, ys[4] + 0.08, 1.2, 0.28, ["Bottleneck"], size=11, color=MUTED, margin=0)
text(s, 0.4, 4.8, 4.7, 0.3, [[("- - ▸ ", {"color": ORANGE, "bold": True}), ("skip connection     ", {}),
                               ("●  ", {"color": ORANGE}), ("dropout (MC variant only)", {})]],
     size=11, color=MUTED, margin=0)
boxtext(s, 5.4, 1.15, 4.2, 3.85, [
    {"runs": "Held constant across methods", "bold": True, "color": ORANGE, "size": 15, "space_after": 8},
    {"runs": [("Input  ", {"bold": True}), ("256 × 256 RGB, ImageNet-normalised", {})], "bullet": True},
    {"runs": [("Network  ", {"bold": True}), ("U-Net, ResNet34 encoder, one logit per pixel", {})], "bullet": True},
    {"runs": [("Loss  ", {"bold": True}), ("0.5 soft Dice + 0.5 BCE", {})], "bullet": True},
    {"runs": [("Optimiser  ", {"bold": True}), ("Adam, lr 1e-4, batch 16", {})], "bullet": True},
    {"runs": [("Stopping  ", {"bold": True}), ("best validation Dice, patience 15", {})], "bullet": True},
    {"runs": [("Augment  ", {"bold": True}), ("flips, rotation, scale, mild colour; no noise, blur, contrast or brightness", {})], "bullet": True},
], size=14, pad=0.18, space_after=6)

# ---------------------------------------------------------------- 8: three methods
s = new_slide("Three ways to get uncertainty", 2,
              cite="Gal & Ghahramani 2016, p. 4, Eq. 6 · Lakshminarayanan et al. 2017, pp. 4–5, 8 · Czolbe et al. 2021, p. 7 · prior work used p = 0.3–0.5 and T = 16–50; here p and T were chosen on validation.",
              notes="~1.5 min. All three end in an averaged foreground probability p-bar, and its entropy is the "
                    "shared uncertainty score. Deterministic: one pass, its own softmax, here sigmoid, confidence. "
                    "MC dropout keeps dropout on at test time and averages T passes; Gal and Ghahramani show this "
                    "approximates Bayesian model averaging. We tuned the rate over 0.1, 0.3, 0.5 and T on "
                    "validation by NLL: p = 0.1 and T = 5. Deep ensemble: five independently seeded networks, averaged. "
                    "Strongest in prior work but five times the training. Caveat: with a shared pretrained "
                    "encoder the members may be less diverse than in the original paper.")
cols = [("Deterministic U-Net", "Baseline", "p = σ(f(x))",
         ["Pixel entropy of its own output", "1 model · 1 pass"]),
        ("MC dropout", "Main candidate", "p̄ = 1/T · Σₜ σ(f(x; ωₜ))",
         ["Dropout on at test time, T passes", "p = 0.1, T = 5 (chosen on val)", "1 model · T passes"]),
        ("Deep ensemble", "Strong reference", "p̄ = 1/M · Σₘ σ(fₘ(x))",
         ["M = 5 seeds (M = 3 also reported)", "No dropout in members", "M models · M passes"])]
for i, (h, tag, eq, pts) in enumerate(cols):
    x = 0.5 + i * 3.05
    hl = i == 1
    b = box(s, x, 1.3, 2.9, 3.0, fill=WHITE, line=ORANGE if hl else None, line_w=2)
    text(s, x + 0.15, 1.4, 2.6, 0.3, [tag.upper()], size=11, bold=True, color=ORANGE if hl else MUTED, margin=0)
    text(s, x + 0.15, 1.68, 2.6, 0.4, [h], size=17, bold=True, margin=0)
    boxtext(s, x + 0.15, 2.15, 2.6, 0.5, [{"runs": eq, "align": PP_ALIGN.CENTER}], fill=TINT if hl else
            RGBColor(0xF2, 0xF2, 0xF2), size=15, anchor=MSO_ANCHOR.MIDDLE, pad=0.05)
    text(s, x + 0.15, 2.8, 2.6, 1.45, [{"runs": p_, "bullet": True} for p_ in pts], size=13, margin=0)
boxtext(s, 0.5, 4.45, 9.0, 0.62, [{"runs": [
    ("Shared score: ", {"bold": True, "color": ORANGE}),
    ("entropy H(p̄) = −p̄ log p̄ − (1 − p̄) log(1 − p̄), pooled to one number per image (foreground entropy won on validation); variance across passes or members is reported separately.", {})]}],
    fill=WHITE, size=14, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 10: risk–coverage
s = new_slide("How we judge it: risk–coverage", 2,
              cite="Geifman & El-Yaniv 2017, §2, Eq. 1 (coverage, selective risk). Curve shapes are simulated for illustration only.",
              notes="~1.5 min. The key evaluation. Sort test images from most to least confident. Accept the "
                    "top fraction, that is coverage, and send the rest to a human. Risk is the mean of one minus "
                    "Dice over accepted images. A good uncertainty score makes risk fall quickly as we review "
                    "more. Random order gives a flat line at the model's full-coverage risk; the oracle sorts by "
                    "true error and is the best possible. Primary outcome: area under this curve; we also report "
                    "risk at 80 and 90% coverage. These curves are illustrative, not results.")
rng = np.random.default_rng(7)
loss = rng.beta(1.2, 7.0, 547)
score = loss + rng.normal(0, 0.09, loss.size)
cov = np.linspace(0.05, 1.0, 40)


def curve(order):
    l_ = loss[order]
    return [float(l_[: max(1, int(round(c * l_.size)))].mean()) for c in cov]


cd = XyChartData()
for nm, ys_ in [("Random order", [float(loss.mean())] * len(cov)), ("Uncertainty score", curve(np.argsort(score))),
                ("Oracle", curve(np.argsort(loss)))]:
    ser = cd.add_series(nm)
    for c, v in zip(cov, ys_):
        ser.add_data_point(float(c), v)
box(s, 0.5, 1.25, 5.6, 3.8, fill=WHITE)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.6), Inches(1.3),
                        Inches(5.4), Inches(3.7), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12)
ch.legend.font.name = FONT
for ser, col, dash in zip(ch.plots[0].series, [MUTED, ORANGE, DARK], [MSO_LINE_DASH_STYLE.DASH, None, MSO_LINE_DASH_STYLE.ROUND_DOT]):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(2.5 if col == ORANGE else 1.75)
    if dash:
        ser.format.line.dash_style = dash
    ser.smooth = False
for ax, ttl in [(ch.category_axis, "Coverage (share of images accepted)"), (ch.value_axis, "Risk = mean (1 − Dice)")]:
    ax.has_title = True
    ax.axis_title.text_frame.text = ttl
    r = ax.axis_title.text_frame.paragraphs[0].runs[0]
    _font(r, 12, MUTED)
    ax.tick_labels.font.size = Pt(11)
    ax.tick_labels.font.name = FONT
    ax.tick_labels.font.color.rgb = MUTED
    ax.has_major_gridlines = False
ch.category_axis.minimum_scale, ch.category_axis.maximum_scale = 0, 1
ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.number_format = '0%'
ch.category_axis.tick_labels.number_format_is_linked = False
ch.font.name = FONT
ch.has_title = True
ch.chart_title.text_frame.text = "Illustrative shape, not data"
_font(ch.chart_title.text_frame.paragraphs[0].runs[0], 12, ORANGE, bold=True)
boxtext(s, 6.3, 1.25, 3.3, 3.8, [
    {"runs": "Definitions", "bold": True, "size": 16, "color": ORANGE},
    {"runs": [("Coverage: ", {"bold": True}), ("share of images accepted without review", {})], "bullet": True},
    {"runs": [("Risk: ", {"bold": True}), ("mean 1 − Dice of accepted images", {})], "bullet": True},
    {"runs": [("Primary outcome: ", {"bold": True}), ("area under the curve (lower is better)", {})], "bullet": True},
    {"runs": [("Also: ", {"bold": True}), ("risk at 80% and 90% coverage; random and oracle references", {})], "bullet": True},
], size=14, space_after=6)

# ---------------------------------------------------------------- 11: corruptions
s = new_slide("Stress test: controlled corruptions", 2,
              cite="Hendrycks & Dietterich 2019, §4 (five severities; noise, blur, contrast). Lighting ramp is a project choice. Prior skin work tested one noise level (Kutlu 2026, pp. 16–17).",
              notes="~1 min. Robustness is tested with four corruptions at five severities each, applied to test "
                    "images only, masks unchanged. Noise, blur and contrast follow ImageNet-C. ImageNet-C "
                    "brightness is a uniform shift, but dermoscopic lighting is uneven, so we use a brightness "
                    "ramp instead. None of these four are in the training augmentation, so they are a true shift; "
                    "the report will say so. 547 test images times 21 conditions. We also carry the 80%-coverage "
                    "threshold from clean validation to each corrupted set to see how coverage drifts.")
crs = [("Gaussian noise", "σ = 0.08 → 0.38"), ("Gaussian blur", "σ = 1 → 6 px"),
       ("Contrast loss", "c = 0.4 → 0.05"), ("Uneven lighting", "ramp a = 0.1 → 0.5")]
for i, (h, rngtxt) in enumerate(crs):
    x = 0.5 + i * 2.29
    b = box(s, x, 1.3, 2.14, 2.15, fill=WHITE)
    # severity bar: 5 squares from light to dark orange
    for k in range(5):
        lv = int(0xE6 - k * 0x22)
        box(s, x + 0.17 + k * 0.37, 1.48, 0.3, 0.3,
            fill=RGBColor(0xF3, max(0x40, 0x70 + (4 - k) * 0x1C), max(0x21, lv - 0x60)), radius=0.15)
    text(s, x + 0.15, 1.95, 1.9, 0.4, [h], size=16, bold=True, margin=0)
    text(s, x + 0.15, 2.38, 1.9, 0.35, [rngtxt], size=14, color=MUTED, margin=0)
    text(s, x + 0.15, 2.85, 1.9, 0.4, ["severity 1 → 5"], size=12, color=MUTED, margin=0)
for i, (big, small) in enumerate([("21", "test conditions (clean + 4 × 5)"), ("547", "test images in each"),
                                  ("0", "corruptions seen in training")]):
    x = 0.5 + i * 3.05
    boxtext(s, x, 3.65, 2.9, 1.4, [{"runs": big, "size": 36, "bold": True,
                                    "color": ORANGE if i == 2 else DARK, "space_after": 0},
                                   {"runs": small, "size": 14, "color": MUTED}], fill=TINT if i == 2 else WHITE,
            anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 10b: six experiments
s = new_slide("Six experiments, one hypothesis each", 3,
              cite="Hypotheses from the README of each experiment under Experiments/, written before any run. Shared settings: Experiments/_shared/design.md (S1–S7).",
              notes="~1 min. The work is split into six experiments, one hypothesis each, fixed before the run. "
                    "01 asks whether the plain U-Net's entropy beats random order. 02 asks whether MC dropout adds "
                    "anything. 03 compares the ensemble with MC dropout. 04 asks what temperature scaling changes. "
                    "05 measures cost. 06 stresses all three under corruption. Data: ISIC 2018, 1,500, 547 and 547 "
                    "images at 256 by 256. One overnight run on an Apple M5 Pro: 33 stages, none failed.")
table(s, 0.5, 1.25, 9.0, 3.1, [
    ["#", "Experiment", "Hypothesis (written before the run)"],
    ["01", "Baseline confidence", "Baseline entropy ranks bad masks better than random order"],
    ["02", "MC dropout vs baseline", "MC dropout's AURC is not lower than the baseline's"],
    ["03", "Ensemble vs MC dropout", "A 5-member ensemble beats MC dropout on Dice, NLL and AURC"],
    ["04", "Temperature scaling", "Scaling lowers NLL and ECE; the AURC change stays inside its interval"],
    ["05", "Inference cost", "MC dropout costs about T×, the ensemble about M×"],
    ["06", "Corruption robustness", "The ensemble's AURC advantage over the baseline grows with severity"],
], col_w=[0.5, 2.7, 5.8], size=13)
boxtext(s, 0.5, 4.5, 9.0, 0.6, [{"runs": [("One night run: ", {"bold": True, "color": ORANGE}),
    ("33 stages, 0 failed, on an Apple M5 Pro (PyTorch MPS, fp32). The test set was opened once per experiment.", {})]}],
    fill=TINT, size=13, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 11: decision table
s = new_slide("Six hypotheses, six decisions", 3,
              cite="Decisions from summary/summary.json of the night-1 run (committed as analysis/data/night1-summary.json). 95% paired-bootstrap intervals, 547 test images.",
              notes="~1 min. Night-1 run: 33 stages, none failed. Six experiments, one pre-registered hypothesis "
                    "each, all written before any run. Two are supported (01 baseline entropy beats random, 05 cost "
                    "scales as expected). 02 is 'not refuted': the hypothesis was that MC dropout adds nothing, and "
                    "that holds. 03, 04 and 06 are refuted. A refuted hypothesis is still a finding. The next slides "
                    "give the key number and interval for each.")
pic(s, "00-headlines.png", 0.5, 1.2, w=9.0)

# ---------------------------------------------------------------- 12: experiment 01
s = new_slide("01  The plain U-Net already ranks bad masks", 3,
              cite="Czolbe et al. 2021, pp. 7–8 · Geifman & El-Yaniv 2017, §5 · Mehrtash et al. 2020, p. 8. Clean test, 547 images, seed 1; foreground-entropy score chosen on validation.",
              notes="~1.5 min. Hypothesis H01: the baseline's entropy orders images better than random. Supported: "
                    "AURC of random order minus entropy order is 0.0461, interval 0.0389 to 0.0536, so it excludes "
                    "zero. The entropy order closes 80% of the gap between random and the oracle. Reviewing the 20% "
                    "most uncertain images cuts accepted bad masks (IoU below 0.65) from 47 to 11. Right top: entropy "
                    "maps for a best, median and worst case. The entropy sits on the lesion edge for the good masks. "
                    "For the worst mask the prediction is empty, so no cyan contour and entropy is low and patchy.")
pic(s, "01-risk-coverage-clean-test.png", 0.4, 1.2, w=4.4)
for i, (a, b) in enumerate([(20, 625), (640, 1245), (1255, 1860)]):
    pic_crop(s, "01-boundary-maps.png", (0, a, 640, b), 5.0 + i * 1.55, 1.25, w=1.5)
text(s, 5.0, 2.72, 4.6, 0.25, ["Entropy maps: best, median, worst mask. Cyan = prediction, green = reference."],
     size=9, color=MUTED, margin=0)
boxtext(s, 5.0, 3.0, 4.6, 2.1, [
    {"runs": [("SUPPORTED  ", {"bold": True, "color": ORANGE}), ("H01", {"bold": True})], "size": 15},
    {"runs": [("ΔAURC (random − entropy) = 0.0461  [0.0389, 0.0536]", {"bold": True})], "bullet": True},
    {"runs": "Gap to oracle closed: 0.80", "bullet": True},
    {"runs": "Bad masks accepted at 80% coverage: 11 of 47 (risk 0.0691 vs 0.0999 random)", "bullet": True},
    {"runs": "Dice 0.9001 [0.8905, 0.9089]; failure rate 8.6%", "bullet": True},
], size=12, space_after=3)
boxtext(s, 0.4, 4.5, 4.4, 0.62, [{"runs": "Curves: retained risk vs coverage, with random and oracle order as references. Lower is better.",
                                  "size": 11, "color": MUTED}], fill=None, size=11, pad=0.05)

# ---------------------------------------------------------------- 13: experiments 02 and 03
s = new_slide("02 and 03  MC dropout and ensemble", 3,
              cite="Czolbe et al. 2021, pp. 7–8 · Geifman & El-Yaniv 2017, §1, §5 · Mehrtash et al. 2020, p. 7 · Lakshminarayanan et al. 2017, p. 8. Clean test, seed 1 for baseline and MC dropout; p = 0.1, T = 5.",
              notes="~1.5 min. 02: the hypothesis is that MC dropout adds little or nothing. It holds. MC entropy AURC "
                    "minus baseline is +0.00085, interval spans zero. MC variance is clearly worse, +0.0093. 03: the "
                    "ensemble beats MC dropout on Dice, +0.006, and NLL, -0.014, both with intervals that exclude "
                    "zero. On AURC the pre-registered comparison uses the score chosen on validation for each method: "
                    "ensemble variance against MC entropy. That gives -0.00047 with an interval spanning zero, so H03 "
                    "is refuted. The dashed box is a post-hoc sensitivity analysis: with entropy on both sides the "
                    "ensemble does win, -0.00325. It was not the pre-registered decision and does not change it.")
pic(s, "03-risk-coverage.png", 0.4, 1.2, w=4.0)
boxtext(s, 0.4, 4.15, 4.0, 0.98, [
    {"runs": [("Post-hoc sensitivity (not the decision)  ", {"bold": True, "color": ORANGE}),
              ("entropy vs entropy: ΔAURC (ensemble − MC) = −0.00325 [−0.00490, −0.00168]", {})]}],
    fill=None, line=ORANGE, dash=True, size=12, anchor=MSO_ANCHOR.MIDDLE, pad=0.08)
boxtext(s, 4.6, 1.2, 5.0, 1.75, [
    {"runs": [("02  NOT REFUTED  ", {"bold": True, "color": ORANGE}), ("MC dropout adds no gain", {"bold": True})], "size": 14},
    {"runs": "ΔAURC entropy (MC − baseline) = +0.00085 [−0.00089, +0.00262]", "bullet": True},
    {"runs": "ΔAURC variance = +0.00930 [+0.00633, +0.01258]: worse", "bullet": True},
    {"runs": "Dice +0.00070 [−0.00457, +0.00560]", "bullet": True},
], size=12, space_after=3)
boxtext(s, 4.6, 3.05, 5.0, 2.07, [
    {"runs": [("03  REFUTED on AURC  ", {"bold": True, "color": ORANGE}), ("ensemble M = 5 vs MC dropout", {"bold": True})], "size": 14},
    {"runs": "Dice +0.00614 [+0.00225, +0.01039]; NLL −0.01422 [−0.02594, −0.00527]: ensemble better", "bullet": True},
    {"runs": [("Pre-registered AURC (val-chosen scores: ensemble variance vs MC entropy) = −0.00047 [−0.00309, +0.00216]", {"bold": True})], "bullet": True},
    {"runs": "The interval includes 0, so no clear ranking gain", "bullet": True},
], size=12, space_after=3)

# ---------------------------------------------------------------- 14: experiment 04
s = new_slide("04  Calibration improves, ranking does not", 3,
              cite="Guo et al. 2017, §4.2, §5 · Mehrtash et al. 2020, p. 6. Clean test; τ fit on clean validation NLL. Ensemble: score is variance of unscaled probabilities.",
              notes="~45 s. One temperature per model, fit on validation. Every tau is above 1, so all models were "
                    "over-confident. Left: reliability diagrams before and after scaling; the curves move toward the "
                    "diagonal. NLL and ECE fall for all nine models. But AURC gets slightly worse, by 0.00065 for the "
                    "baseline and 0.00075 for MC dropout, both with intervals that exclude zero, so H04 is refuted. "
                    "The ensemble ranking arm is not tested: its chosen score is variance, computed from unscaled "
                    "probabilities, so its AURC change is zero by construction. The decision rests on the baseline "
                    "and MC dropout.")
pic(s, "04-reliability.png", 0.5, 1.2, h=3.9)
table(s, 3.6, 1.25, 6.0, 1.6, [
    ["Model", "τ", "NLL before → after", "ECE before → after", "ΔAURC [95% CI]"],
    ["Baseline s1", "1.372", "0.1114 → 0.1024", "0.0194 → 0.0113", "+0.00065 [+0.00002, +0.00128]"],
    ["MC dropout s1", "1.326", "0.1053 → 0.0992", "0.0173 → 0.0115", "+0.00075 [+0.00017, +0.00129]"],
    ["Ensemble M = 5", "1.321", "0.0911 → 0.0870", "0.0129 → 0.0071", "0 by construction"],
], col_w=[1.2, 0.55, 1.2, 1.2, 1.85], size=10)
boxtext(s, 3.6, 3.15, 6.0, 1.95, [
    {"runs": [("REFUTED  ", {"bold": True, "color": ORANGE}), ("H04", {"bold": True})], "size": 14},
    {"runs": "NLL and ECE fall for all 9 models; masks are unchanged", "bullet": True},
    {"runs": "AURC rises slightly for baseline and MC dropout, with intervals that exclude 0", "bullet": True},
    {"runs": "Ensemble ranking arm not tested: variance uses unscaled probabilities, so ΔAURC = 0 by construction", "bullet": True},
    {"runs": "Use scaling to report probabilities, not to choose which images to review", "bullet": True},
], size=12, space_after=3)

# ---------------------------------------------------------------- 15: experiment 05
s = new_slide("05  Cost grows with passes and members", 3,
              cite="Lakshminarayanan et al. 2017, p. 9 · Kutlu & Çolak 2026, p. 18 (own protocol). Apple M5 Pro, PyTorch MPS, fp32; median ms per image, 10 warm-up and 30 timed batches, val images.",
              notes="~45 s. H05: MC dropout costs about T times and the ensemble about M times. Supported. At batch 1 "
                    "MC dropout with T = 5 is 4.43 times the baseline and the 5-member ensemble 5.22 times; training "
                    "the ensemble takes 5.55 times as long and its checkpoint is 5 times as large. Batching the "
                    "passes does not hide the cost: 5.12 times at batch 16. Memory: only the baseline value at batch "
                    "1, 165 MB, is a clean per-model number. The other peak-memory values are cumulative MPS memory, "
                    "so we do not report them.")
table(s, 0.5, 1.25, 9.0, 1.75, [
    ["Method", "Passes", "ms/img b1", "× b1", "ms/img b16", "× b16", "Train h", "Checkpoint MB"],
    ["Baseline", "1", "7.96", "1", "3.05", "1", "0.31", "93.4"],
    ["MC dropout", "5", "35.26", "4.43", "15.62", "5.12", "0.27", "93.4"],
    ["Ensemble M = 3", "3", "24.73", "3.11", "9.93", "3.25", "1.08", "280.1"],
    ["Ensemble M = 5", "5", "41.54", "5.22", "16.37", "5.36", "1.70", "466.9"],
], col_w=[1.7, 0.8, 1.1, 0.8, 1.15, 0.8, 0.9, 1.75], size=12)
pic(s, "05-aurc-vs-ms.png", 0.5, 3.15, w=4.6)
boxtext(s, 5.3, 3.15, 4.3, 1.95, [
    {"runs": [("SUPPORTED  ", {"bold": True, "color": ORANGE}), ("H05", {"bold": True})], "size": 14},
    {"runs": "Every ratio is within a factor of 2 of T or M", "bullet": True},
    {"runs": "Ensemble training 5.55×; storage 5.0×", "bullet": True},
    {"runs": "Peak memory: baseline at batch 1 only, 165 MB; other values are cumulative MPS memory", "bullet": True},
], size=12, space_after=3)

# ---------------------------------------------------------------- 16: experiment 06
s = new_slide("06  No method is safe under strong shift", 3,
              cite="Hendrycks & Dietterich 2019, §4 · Lakshminarayanan et al. 2017, p. 8 · Mehrtash et al. 2020, p. 8. Noise σ 0.08–0.38, blur σ 1–6 px, contrast c 0.4–0.05, illumination a 0.1–0.5; severities 1–5; 547 test images.",
              notes="~1.25 min. Four corruptions at five severities, applied to test images only. Training used "
                    "geometric augmentation only, so these are a true shift. H06: the ensemble's AURC advantage "
                    "over the baseline grows with severity. Pre-registered test at severity 5: refuted, the gap "
                    "grows for one of four types, illumination, and only just. For noise and contrast the ensemble "
                    "ranks significantly worse. Limitation: at severity 5 noise often gives empty masks, 297 of 547 "
                    "for the baseline and 541 for the ensemble, and the foreground score then reads confident. "
                    "MC dropout accepts 97.4% of images at the clean threshold while their risk is 1.000. So severity "
                    "5 mostly measures which model collapses least. The curves for severities 1 to 5 are shown for context.")
pic(s, "06-aurc-vs-severity.png", 0.4, 1.2, w=9.2)
table(s, 0.5, 3.2, 5.5, 1.8, [
    ["Severity 5", "Gap change vs clean [95% CI]", "Reading"],
    ["Gaussian noise", "−0.070 [−0.096, −0.048]", "Ensemble worse"],
    ["Gaussian blur", "+0.012 [−0.004, +0.035]", "CI includes 0"],
    ["Contrast", "−0.032 [−0.043, −0.023]", "Ensemble worse"],
    ["Illumination", "+0.0086 [+0.0002, +0.0245]", "Larger, just"],
], col_w=[1.35, 2.5, 1.65], size=11)
boxtext(s, 6.2, 3.2, 3.4, 1.9, [
    {"runs": [("REFUTED  ", {"bold": True, "color": ORANGE}), ("H06 at severity 5", {"bold": True})], "size": 13},
    {"runs": "Gap grows for 1 of 4 types", "bullet": True},
    {"runs": "Limitation: noise at severity 5 gives empty masks (297 / 533 / 541 of 547); the foreground score then reads confident", "bullet": True},
], size=11, space_after=2, pad=0.1)

# ---------------------------------------------------------------- 17: answer to the aim
s = new_slide("Answer to the project aim", 4,
              cite="Aim: Research question.md. Numbers: clean test, 547 images, seed 1; one training run per method. No clinical claim.",
              notes="~1 min. The aim had four parts. One: better identification of unreliable masks. Yes, and the "
                    "plain U-Net's entropy already does most of it. Two: uncertainty that matches real errors. The "
                    "baseline score and the loss have Spearman correlation 0.717. Three: the computation cost. 4.4 "
                    "times for MC dropout, 5.2 times for the ensemble, at batch 1. Four: does selective review reduce "
                    "accepted bad masks, and does it hold under degradation. On clean images yes; under strong noise "
                    "and low contrast no, because the masks collapse to empty and the score reads confident.")
items = [("Identify unreliable masks", "Yes. Reviewing the 20% most uncertain images cuts accepted bad masks from 47 to 11 with the plain U-Net. MC dropout and the ensemble give no clear ranking gain."),
         ("Uncertainty matches real error", "Spearman ρ between the baseline score and 1 − Dice is 0.717. Temperature scaling improves probabilities but not the ranking."),
         ("Computation cost", "At batch 1: MC dropout (T = 5) 4.4×, ensemble (M = 5) 5.2× the baseline. The ensemble buys better Dice (+0.006) and NLL (−0.014), not a clearly better review order."),
         ("Selective review under shift", "Holds on clean images. Under strong noise and low contrast the masks go empty and every score accepts them.")]
for i, (h, b) in enumerate(items):
    x = 0.5 + (i % 2) * 4.6
    y = 1.3 + (i // 2) * 1.9
    boxtext(s, x, y, 4.4, 1.75, [{"runs": h, "bold": True, "size": 15, "color": ORANGE, "space_after": 4},
                                 {"runs": b, "size": 13}], size=13)

# ---------------------------------------------------------------- 18: conclusion
s = new_slide("Conclusion: cost versus reliability", 4,
              cite="Sources: Experiments 01, 03, 05, 06 (night-1 run). Clean AURC uses each method's validation-chosen score. Scope: a controlled evaluation of established methods, not a clinical claim.",
              notes="~1.25 min. Read the table left to right: cost rises with passes and members, but the review "
                    "order does not improve in step. The cheapest model already does most of the selection. "
                    "Calibration is cheap and fixes probabilities but not ranking. Limitations: single training "
                    "seeds, one ensemble, timings on Apple MPS not a CUDA GPU, geometric-only augmentation so the "
                    "corruptions are a true shift, partial lesion grouping in the split, one reference mask per "
                    "image, synthetic corruptions. None of this is evidence of clinical benefit.")
table(s, 0.5, 1.25, 9.0, 1.65, [
    ["Method", "ms/img (b1)", "× baseline", "Dice", "NLL", "Clean AURC", "Bad masks accepted at 80%"],
    ["Baseline", "7.96", "1", "0.900", "0.111", "0.0538", "11 of 47"],
    ["MC dropout (T = 5)", "35.26", "4.4", "0.901", "0.105", "0.0546", "7 of 47"],
    ["Ensemble M = 5", "41.54", "5.2", "0.907", "0.091", "0.0542", "8 of 44"],
], col_w=[1.9, 1.1, 1.1, 0.8, 0.8, 1.2, 2.1], size=12)
boxtext(s, 0.5, 3.1, 4.5, 2.0, [
    {"runs": "What we conclude", "bold": True, "size": 14, "color": ORANGE},
    {"runs": "The cheapest model already does most of the selection", "bullet": True},
    {"runs": "Extra compute buys better masks, not a clearly better review order", "bullet": True},
    {"runs": "Calibration fixes probabilities, not ranking", "bullet": True},
    {"runs": "No method is safe under strong unseen photometric shift", "bullet": True},
], size=12, space_after=3)
boxtext(s, 5.2, 3.1, 4.4, 2.0, [
    {"runs": "Limitations", "bold": True, "size": 14},
    {"runs": "Single training seeds; one ensemble", "bullet": True},
    {"runs": "Timings on Apple MPS, not a CUDA GPU", "bullet": True},
    {"runs": "Geometric-only augmentation; partial lesion grouping; one reference mask per image", "bullet": True},
    {"runs": "Synthetic corruptions; no clinical claim", "bullet": True},
], size=12, space_after=3)

# ---------------------------------------------------------------- 18: references
s = new_slide("References", None,
              notes="Not presented; for reference.")
refs = [
    "codella2019isic: Codella, N. et al. (2019). Skin lesion analysis toward melanoma detection 2018: A challenge hosted by ISIC. arXiv:1902.03368.",
    "czolbe2021useful: Czolbe, S., Arnavaz, K., Krause, O., Feragen, A. (2021). Is segmentation uncertainty useful? IPMI, 715–726.",
    "gal2016dropout: Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation. ICML, PMLR 48, 1050–1059.",
    "geifman2017selective: Geifman, Y., El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS 30.",
    "guo2017calibration: Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML, PMLR 70.",
    "hendrycks2019corruptions: Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR.",
    "kutlu2026uncerkan: Kutlu, H., Çolak, C. (2026). UncerKAN-Mamba: Low-latency skin lesion segmentation with deterministic single-pass uncertainty. MAKE 8(6), 153.",
    "lakshminarayanan2017ensembles: Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS 30, 6402–6413.",
    "mehrtash2020calibration: Mehrtash, A. et al. (2020). Confidence calibration and predictive uncertainty estimation for deep medical image segmentation. IEEE TMI 39(12), 3868–3878.",
    "ronneberger2015unet: Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI, 234–241.",
]
half = 5
for i, chunk in enumerate([refs[:half], refs[half:]]):
    text(s, 0.5 + i * 4.6, 1.0, 4.4, 4.4, chunk, size=10, space_after=4, margin=0)

# ---------------------------------------------------------------- closing slide
s5 = tpl[4]
for sh in s5.shapes:
    if sh.has_text_frame and "Thank" in sh.text_frame.text:
        tf = sh.text_frame
        tf.text = ""
        for i, (line, sz) in enumerate([("Thank you!", 54), ("Questions?", 32)]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = line
            _font(r, sz, DARK, bold=(i == 0))
s5.notes_slide.notes_text_frame.text = "Open for questions."

# ---------------------------------------------------------------- order: drop template 3 and 4, move closing to end
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
for el in (ids[2], ids[3]):
    prs.part.drop_rel(el.get(qn("r:id")))
    sldIdLst.remove(el)
closing = ids[4]
sldIdLst.remove(closing)
sldIdLst.append(closing)

# Drop the template's embedded Aldrich/Figtree fonts; nothing references them after the switch to Calibri.
pres_el = prs.part._element
efl = pres_el.find(qn("p:embeddedFontLst"))
if efl is not None:
    rids = [el.get(qn("r:id")) for el in efl.iter() if el.get(qn("r:id"))]
    pres_el.remove(efl)
    for rid in rids:
        prs.part.drop_rel(rid)
for attr in ("embedTrueTypeFonts", "saveSubsetFonts"):
    if attr in pres_el.attrib:
        del pres_el.attrib[attr]
prs.save(OUT)

# ---------------------------------------------------------------- Calibri everywhere
# Rewrite every typeface in theme, masters, layouts and slides (Aldrich, Figtree, Arial, ...) to Calibri.
TYPEFACE = re.compile(rb'typeface="(?!\+m[nj]-)(?!Calibri")[^"]+"')
tmp = OUT + ".tmp"
with zipfile.ZipFile(OUT) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("ppt/") and item.filename.endswith(".xml"):
            data = re.sub(rb'(<a:(?:latin|ea|cs|sym|buFont)\b[^>]*?)typeface="[^"]*"',
                          lambda m: m.group(1) + b'typeface="Calibri"', data)
            data = re.sub(rb'<a:font script="[^"]+" typeface="[^"]*"/>', b"", data)
        zout.writestr(item, data)
import os
os.replace(tmp, OUT)
print("wrote", OUT)
