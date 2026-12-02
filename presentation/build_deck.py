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

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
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


SECTIONS = {1: "01  PROBLEM AND AIM", 2: "02  METHOD AND SETUP",
            3: "03  SIX EXPERIMENTS AND RESULTS", 4: "04  OUTCOME AND FUTURE WORK"}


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
        text(s, 0.4, 5.2, 8.6, 0.32, [cite], size=10, color=MUTED, margin=0,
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
                                        ("Selective review with a U-Net, MC dropout and deep ensembles", 20)]):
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
    "~30 s. Introduce the project: we segment skin lesions with a U-Net, and ask whether a plain U-Net, "
    "MC dropout or a deep ensemble can tell us which of its masks not to trust, on clean images and under "
    "image degradation. Six experiments on ISIC 2018, run overnight on one machine.")

# ---------------------------------------------------------------- slide 2: contents
s2 = tpl[1]
toc = {"01": "Problem and aim", "02": "Method and setup",
       "03": "Six experiments and results", "04": "Outcome and future work"}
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
    "~30 s. Four parts: the problem and aim, the method and setup, the six experiments with their "
    "results, and the outcome with future work.")

# ---------------------------------------------------------------- native equations (OMML)
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"


class Math:
    """Tiny OMML builder. Every method returns an XML string for one math element."""

    def __init__(self, size):
        self.size = int(size * 100)

    def r(self, t, plain=False):
        t = t.replace("&", "&amp;").replace("<", "&lt;")
        sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
        return (f'<m:r>{sty}<a:rPr lang="en-US" sz="{self.size}" i="{0 if plain else 1}">'
                f'<a:latin typeface="Cambria Math" panose="02040503050406030204" pitchFamily="18" charset="0"/>'
                f'<a:ea typeface="Cambria Math" panose="02040503050406030204" pitchFamily="18" charset="0"/></a:rPr>'
                f'<m:t>{t}</m:t></m:r>')

    def p(self, t):          # upright text such as digits, operators, function names
        return self.r(t, plain=True)

    def sub(self, base, s):
        return f"<m:sSub><m:e>{base}</m:e><m:sub>{s}</m:sub></m:sSub>"

    def bar(self, base):
        return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{base}</m:e></m:bar>'

    def frac(self, n, d):
        return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"

    def paren(self, inner):
        return f"<m:d><m:e>{inner}</m:e></m:d>"

    def sum_(self, lo, hi, body):
        return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
                f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")

    def sup(self, base, s):
        return f"<m:sSup><m:e>{base}</m:e><m:sup>{s}</m:sup></m:sSup>"


def equation(slide, x, y, w, h, build, size=16, align="ctr", fallback="", fill=None, name="Equation"):
    """Add a text box that holds one native PowerPoint equation (a14:m / m:oMathPara)."""
    mth = Math(size)
    omml = build(mth)
    xml = (
        f'<a:p xmlns:a="{NS_A}" xmlns:m="{NS_M}" xmlns:mc="{NS_MC}" xmlns:a14="{NS_A14}">'
        f'<a:pPr algn="{align}"/>'
        f'<mc:AlternateContent><mc:Choice Requires="a14"><a14:m>'
        f'<m:oMathPara><m:oMathParaPr><m:jc m:val="{"center" if align == "ctr" else "left"}"/></m:oMathParaPr>'
        f"<m:oMath>{omml}</m:oMath></m:oMathPara></a14:m></mc:Choice>"
        f'<mc:Fallback><a:r><a:rPr lang="en-US" sz="{int(size * 100)}"/><a:t>{fallback}</a:t></a:r></mc:Fallback>'
        f"</mc:AlternateContent></a:p>")
    tb = text(slide, x, y, w, h, [""], size=size, anchor=MSO_ANCHOR.MIDDLE, margin=0.04, name=name)
    txBody = tb.text_frame._txBody
    old = txBody.findall(qn("a:p"))
    for o in old:
        txBody.remove(o)
    txBody.append(etree.fromstring(xml))
    if fill is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = fill
    return tb


def sigma_f(M, inner):
    return M.p("σ") + M.paren(inner)


def eq_baseline(M):
    return M.r("p") + M.p("=") + sigma_f(M, M.r("f") + M.paren(M.r("x")))


def eq_mc(M):
    return (M.bar(M.r("p")) + M.p("=") + M.frac(M.p("1"), M.r("T"))
            + M.sum_(M.r("t") + M.p("=1"), M.r("T"),
                     sigma_f(M, M.r("f") + M.paren(M.r("x") + M.p(";") + M.sub(M.r("ω"), M.r("t"))))))


def eq_ens(M):
    return (M.bar(M.r("p")) + M.p("=") + M.frac(M.p("1"), M.r("M"))
            + M.sum_(M.r("m") + M.p("=1"), M.r("M"),
                     sigma_f(M, M.sub(M.r("f"), M.r("m")) + M.paren(M.r("x")))))


def eq_entropy(M):
    pb = M.bar(M.r("p"))
    one_m = M.paren(M.p("1−") + pb)
    return (M.r("H") + M.paren(pb) + M.p("=−") + pb + M.p("log") + pb + M.p("−") + one_m
            + M.p("log") + M.paren(M.p("1−") + pb))


def eq_variance(M):
    return (M.r("v") + M.p("=") + M.frac(M.p("1"), M.r("K"))
            + M.sum_(M.r("k") + M.p("=1"), M.r("K"),
                     M.sup(M.paren(M.sub(M.r("p"), M.r("k")) + M.p("−") + M.bar(M.r("p"))), M.p("2"))))


def eq_temperature(M):
    return (M.sub(M.bar(M.r("p")), M.r("τ")) + M.p("=σ") +
            M.paren(M.frac(M.p("logit") + M.paren(M.bar(M.r("p"))), M.r("τ"))))


def eq_risk(M):
    return (M.sub(M.r("R"), M.r("k")) + M.p("=") + M.frac(M.p("1"), M.r("k"))
            + M.sum_(M.r("i") + M.p("=1"), M.r("k"), M.sub(M.r("ℓ"), M.r("i"))))


def eq_loss(M):
    return M.sub(M.r("ℓ"), M.r("i")) + M.p("=1−") + M.sub(M.p("Dice"), M.r("i"))


def eq_aurc(M):
    return (M.p("AURC") + M.p("=") + M.frac(M.p("1"), M.r("N"))
            + M.sum_(M.r("k") + M.p("=1"), M.r("N"), M.sub(M.r("R"), M.r("k"))))


# ---------------------------------------------------------------- 3: the problem
s = new_slide("The problem: silent bad masks", 1,
              cite="Codella et al. (2019), p. 10, Table 1. The 0.65 Jaccard cut-off is the ISIC 2018 failure rule, not a clinical threshold.",
              notes="~1 min. ISIC 2018 Task 1: from a dermoscopic image, output a binary lesion mask; 2,594 images "
                    "have expert masks. The table is from the challenge paper. The winning entry had a mean Jaccard "
                    "of 0.838, yet 9.3% of its masks scored below 0.65, which the challenge counts as failures. The "
                    "top five entries failed on 7.9 to 9.3%. A mean hides single bad masks, and the model gives a "
                    "mask for every image without saying that one is wrong. So we need a score that tells us which "
                    "masks not to trust.")
pic(s, "paper-codella-table1.png", 1.0, 1.25, w=8.0)
text(s, 1.0, 3.15, 8.0, 0.25, ["Top five submissions to ISIC 2018 Task 1 (F = failure rate, Jaccard < 0.65). "
                              "Reproduced from Codella et al. (2019), Table 1, p. 10."],
     size=10, color=MUTED, margin=0, align=PP_ALIGN.CENTER)
boxtext(s, 0.5, 3.55, 9.0, 1.6, [
    {"runs": [("ISIC 2018 Task 1  ", {"bold": True, "color": ORANGE}),
              ("dermoscopic image in, binary lesion mask out; 2,594 images with expert masks", {"bold": True})]},
    {"runs": "Winner: mean Jaccard 0.838, but 9.3% of its masks scored below 0.65; the top five entries failed on 7.9% to 9.3%",
     "bullet": True},
    {"runs": "A high mean hides single bad masks, and the model returns a mask for every image without flagging the wrong ones",
     "bullet": True},
    {"runs": "A useful system must segment the lesion and say when its own mask should not be trusted", "bullet": True},
], size=13, space_after=3)

# ---------------------------------------------------------------- 4: aim, question, gap
s = new_slide("Aim, research question and gap", 1,
              cite="Aim: proposal abstract. Question: Research question.md. Gap: literature review; the contribution is a controlled comparison of established methods, not a new method.",
              notes="~1.5 min. The proposal states four aims: find unreliable masks, make uncertainty match real "
                    "errors, quantify the computation cost, and test whether selective review reduces accepted bad "
                    "masks, also on degraded images. The literature shows that pixel uncertainty relates to pixel "
                    "error and that ensembles improve probabilities. It does not show whether these signals pick out "
                    "whole bad masks for review on dermoscopic images, or how that holds when image quality falls. "
                    "The research question compares three methods at matched whole-image coverage. Our contribution "
                    "is a controlled comparison, not a new method.")
boxtext(s, 0.5, 1.3, 4.4, 2.25, [
    {"runs": "AIM: FOUR POINTS", "size": 11, "bold": True, "color": ORANGE, "space_after": 4},
    {"runs": "Better identification of unreliable masks", "bullet": True},
    {"runs": "Uncertainty that corresponds to real errors", "bullet": True},
    {"runs": "The compute cost of uncertainty estimation", "bullet": True},
    {"runs": "Whether selective review reduces accepted bad masks, also on degraded images", "bullet": True},
], size=13, space_after=4)
boxtext(s, 5.1, 1.3, 4.4, 2.25, [
    {"runs": "THE GAP", "size": 11, "bold": True, "color": ORANGE, "space_after": 4},
    {"runs": "Known: pixel uncertainty relates to pixel error; ensembles improve probabilities", "bullet": True},
    {"runs": "Not shown: whether these signals pick out whole bad masks for review on dermoscopic images, and how that holds when image quality falls", "bullet": True},
], size=13, space_after=4)
boxtext(s, 0.5, 3.75, 9.0, 1.35, [
    {"runs": "RESEARCH QUESTION", "size": 11, "bold": True, "color": ORANGE, "space_after": 2},
    {"runs": "At matched whole-image coverage, how does retained mean Dice loss compare among deterministic "
             "U-Net confidence, MC dropout and deep ensembles, on clean ISIC 2018 images and under controlled "
             "noise, blur, contrast reduction and illumination changes?",
     "size": 15, "bold": True}], fill=DARK, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, pad=0.2)

# ---------------------------------------------------------------- 5: what is known
s = new_slide("What is known: uncertainty in segmentation", 1,
              cite="Czolbe et al. (2021), Fig. 4, p. 7 · Mehrtash et al. (2020), Fig. 3, p. 8. Both figures are reproduced from the papers.",
              notes="~1.5 min. Two published results motivate the study. Left: Mehrtash et al. show, in three MRI tasks, "
                    "that mean predicted-foreground entropy of a mask correlates with its logit-Dice (r = -0.92, -0.78, "
                    "-0.77). So an image-level score from foreground entropy is a sensible candidate. Right: Czolbe et "
                    "al. show on ISIC 2018 that pixel entropy is high on errors for every method, but MC dropout also "
                    "stays uncertain on correct skin pixels. So the simple baseline is hard to beat. Neither paper "
                    "tests whole-image review on dermoscopic images, which is our question.")
pic(s, "paper-mehrtash-fig3.png", 0.4, 1.2, w=3.9)
pic(s, "paper-czolbe-fig4.png", 4.5, 1.2, w=5.1)
text(s, 0.4, 3.42, 3.9, 0.4, ["Mean foreground entropy vs logit(Dice), three MRI tasks. Reproduced from Mehrtash et al. (2020), Fig. 3, p. 8."],
     size=9, color=MUTED, margin=0)
text(s, 4.5, 3.05, 5.1, 0.4, ["Pixel entropy by outcome (TP, FP, FN, TN); (a) skin lesions. Reproduced from Czolbe et al. (2021), Fig. 4, p. 7."],
     size=9, color=MUTED, margin=0)
boxtext(s, 0.4, 3.9, 9.2, 1.25, [
    {"runs": "What we take from it", "bold": True, "color": ORANGE, "size": 13, "space_after": 2},
    {"runs": "Mean foreground entropy tracks image-level Dice in MRI, so it is a candidate image score here", "bullet": True},
    {"runs": "On ISIC, errors (FP, FN) have high entropy for all methods; MC dropout also stays uncertain on correct (TP) pixels", "bullet": True},
    {"runs": "Neither paper tests whole-image review on dermoscopic images, with or without image degradation", "bullet": True},
], size=11, space_after=1, pad=0.1)

# ---------------------------------------------------------------- 6: data, model, training
s = new_slide("Data, model and training", 2,
              cite="Setup: Experiments/_shared/design.md (S1–S2). Figure reproduced from Ronneberger et al. (2015), Fig. 1, p. 2. Split sizes as in Czolbe et al. (2021), p. 5.",
              notes="~1 min. Data: ISIC 2018 Task 1, 2,594 images, split once with seed 42 into 1,500 train, 547 "
                    "validation and 547 test, grouped by lesion where an ID exists. Only 1,098 images have a lesion "
                    "ID, so the grouping is partial. All images are 256 by 256. Model: a U-Net with an ImageNet-"
                    "pretrained ResNet34 encoder, as in the figure but with a pretrained encoder. Loss, optimiser "
                    "and schedule are the same for every method. Augmentation is geometric only, so the corruptions "
                    "later are a true shift. Every choice was frozen on validation, and each test set was used once.")
pic(s, "paper-ronneberger-fig1.png", 0.4, 1.25, w=4.1)
text(s, 0.4, 3.75, 4.1, 0.5, ["U-Net: contracting path, expanding path and skip connections. We use the same layout with a pretrained ResNet34 encoder. Reproduced from Ronneberger et al. (2015), Fig. 1, p. 2."],
     size=9, color=MUTED, margin=0)
boxtext(s, 4.7, 1.2, 4.9, 3.9, [
    {"runs": "What was run", "bold": True, "color": ORANGE, "size": 14, "space_after": 5},
    {"runs": [("Data  ", {"bold": True}), ("ISIC 2018 Task 1, 2,594 images; 1,500 / 547 / 547, seed 42, grouped by lesion where an ID exists (1,098 images have one)", {})], "bullet": True},
    {"runs": [("Input  ", {"bold": True}), ("256 × 256 pixels", {})], "bullet": True},
    {"runs": [("Model  ", {"bold": True}), ("U-Net, ImageNet-pretrained ResNet34 encoder, one logit", {})], "bullet": True},
    {"runs": [("Training  ", {"bold": True}), ("0.5 Dice + 0.5 BCE; Adam, lr 1e-4, weight decay 1e-4, batch 16, fp32; early stop on validation Dice", {})], "bullet": True},
    {"runs": [("Augmentation  ", {"bold": True}), ("geometric only: no noise, blur, colour, contrast or brightness", {})], "bullet": True},
    {"runs": [("Methods  ", {"bold": True}), ("baseline; MC dropout (bottleneck and decoder, p = 0.1, T = 5 chosen on validation); ensemble of 5 seeds", {})], "bullet": True},
], size=11, pad=0.15, space_after=4)
boxtext(s, 0.4, 4.35, 4.1, 0.75, [{"runs": [("Test discipline: ", {"bold": True, "color": ORANGE}),
        ("all choices frozen on validation; each test set used once.", {})]}],
        fill=TINT, size=11, anchor=MSO_ANCHOR.MIDDLE, pad=0.1)

# ---------------------------------------------------------------- 7: three methods, equations
s = new_slide("Three methods and their scores", 2,
              cite="Gal & Ghahramani (2016), pp. 2–4 · Lakshminarayanan et al. (2017), pp. 3–5 · Guo et al. (2017), §4.2. p = 0.1 and T = 5 were chosen on validation NLL; prior work used p = 0.5 and T = 16–50.",
              notes="~1.5 min. Three methods, one shared output: the mean foreground probability p-bar. Baseline: one "
                    "deterministic pass. MC dropout: keep dropout on at test time and average T = 5 passes; rate 0.1 "
                    "and T = 5 were chosen on validation. Deep ensemble: five U-Nets with seeds 1 to 5, averaged. "
                    "Uncertainty per pixel is the entropy of p-bar for every method, or the variance across passes or "
                    "members for the stochastic ones. One temperature tau per model is fitted on validation NLL. "
                    "The image score then aggregates the pixel values; it was chosen on validation from four candidates. "
                    "All equations are native PowerPoint equations.")
cols = [("Baseline", "Deterministic U-Net", eq_baseline, "p = σ(f(x))",
         ["One model, one pass", "Entropy of its own output"]),
        ("MC dropout", "Dropout on at test time", eq_mc, "p̄ = (1/T) Σ σ(f(x; ωt))",
         ["p = 0.1, T = 5 (chosen on validation)", "One model, T passes"]),
        ("Deep ensemble", "Five seeded U-Nets", eq_ens, "p̄ = (1/M) Σ σ(fm(x))",
         ["M = 5 (seeds 1–5); M = 3 also reported", "M models, M passes"])]
for i, (tag, h, eqf, fb, pts) in enumerate(cols):
    x = 0.5 + i * 3.05
    hl = i == 1
    box(s, x, 1.25, 2.9, 2.35, fill=WHITE, line=ORANGE if hl else None, line_w=2)
    text(s, x + 0.15, 1.32, 2.6, 0.25, [tag.upper()], size=11, bold=True, color=ORANGE if hl else MUTED, margin=0)
    text(s, x + 0.15, 1.56, 2.6, 0.32, [h], size=14, bold=True, margin=0)
    equation(s, x + 0.1, 1.95, 2.7, 0.7, eqf, size=14, fallback=fb, fill=TINT if hl else RGBColor(0xF2, 0xF2, 0xF2),
             name=f"Equation {tag}")
    text(s, x + 0.15, 2.8, 2.6, 0.75, [{"runs": p_, "bullet": True} for p_ in pts], size=12, margin=0)
box(s, 0.5, 3.75, 9.0, 1.35, fill=WHITE)
text(s, 0.65, 3.8, 8.7, 0.28, [[("Pixel uncertainty, calibration and image score", {"bold": True, "color": ORANGE})]], size=12, margin=0)
equation(s, 0.6, 4.1, 3.9, 0.5, eq_entropy, size=13, fallback="H(p̄) = −p̄ log p̄ − (1 − p̄) log(1 − p̄)", name="Equation entropy")
equation(s, 4.5, 4.1, 2.2, 0.5, eq_variance, size=13, fallback="v = (1/K) Σ (pk − p̄)²", name="Equation variance")
equation(s, 6.7, 4.1, 2.8, 0.5, eq_temperature, size=13, fallback="p̄τ = σ(logit(p̄)/τ)", name="Equation temperature")
text(s, 0.65, 4.62, 8.7, 0.45, ["Entropy: all methods. Variance across passes or members: stochastic methods. Temperature τ: one per model, fitted on clean validation NLL; ECE uses 15 bins. The image score aggregates pixel values; foreground entropy won on validation."],
     size=10, color=MUTED, margin=0)

# ---------------------------------------------------------------- 8: how review is measured
s = new_slide("How review is measured", 2,
              cite="Geifman & El-Yaniv (2017), §2 (risk–coverage) · bad mask: IoU < 0.65 after Codella et al. (2019), p. 10. Intervals: 95% paired bootstrap, 10,000 resamples, 547 test images.",
              notes="~1.5 min. The pipeline: the model gives a mean probability map p-bar; pixel uncertainty is turned "
                    "into one score per image; images are sorted by score; the lowest scores are accepted and the rest "
                    "go to a human. The reference mask enters only in the evaluation. Loss per image is one minus "
                    "Dice. Retained risk at k accepted images is the mean loss of those k images. AURC is the mean "
                    "retained risk over all coverage levels, lower is better, and it is the primary outcome. "
                    "Secondary: risk at 80 and 90 percent coverage and the number of accepted bad masks, that is "
                    "IoU below 0.65. Random order and oracle order bound the score. All intervals are paired "
                    "bootstrap over the 547 test images.")
steps = [("Image", "256 × 256"), ("Model", "U-Net; MC T; ensemble M"), ("Mean probability", "p̄; mask = p̄ > 0.5"),
         ("Pixel uncertainty", "entropy or variance"), ("Image score", "one number per image"),
         ("Accept or defer", "lowest scores accepted; rest to review")]
for i, (h, b) in enumerate(steps):
    x = 0.5 + i * 1.53
    boxtext(s, x, 1.25, 1.3, 1.05, [{"runs": h, "bold": True, "size": 11, "color": ORANGE, "space_after": 1},
                                    {"runs": b, "size": 10}], size=10, pad=0.07)
    if i < 5:
        arrow(s, x + 1.31, 1.77, x + 1.52, 1.77, color=DARK)
boxtext(s, 0.5, 2.5, 4.6, 2.6, [{"runs": "Loss, risk and AURC", "bold": True, "color": ORANGE, "size": 12}],
        size=12, pad=0.12)
equation(s, 0.6, 2.85, 4.4, 0.5, eq_loss, size=14, fallback="ℓi = 1 − Dicei", name="Equation loss")
equation(s, 0.6, 3.4, 4.4, 0.7, eq_risk, size=14, fallback="Rk = (1/k) Σ ℓ(i)", name="Equation risk")
equation(s, 0.6, 4.15, 4.4, 0.7, eq_aurc, size=14, fallback="AURC = (1/N) Σ Rk", name="Equation AURC")
boxtext(s, 5.3, 2.5, 4.3, 2.6, [
    {"runs": "Metrics", "bold": True, "color": ORANGE, "size": 12},
    {"runs": [("Primary: ", {"bold": True}), ("AURC, lower is better", {})], "bullet": True},
    {"runs": [("Also: ", {"bold": True}), ("risk at 80% and 90% coverage; accepted bad masks (IoU < 0.65)", {})], "bullet": True},
    {"runs": [("References: ", {"bold": True}), ("random order and oracle order", {})], "bullet": True},
    {"runs": [("Probabilities: ", {"bold": True}), ("NLL and ECE (15 bins)", {})], "bullet": True},
    {"runs": [("Statistics: ", {"bold": True}), ("95% paired bootstrap, 10,000 resamples", {})], "bullet": True},
    {"runs": [("Cost: ", {"bold": True}), ("ms per image, training hours, checkpoint MB", {})], "bullet": True},
], size=11, pad=0.12, space_after=2)

# ---------------------------------------------------------------- 9: corruptions
s = new_slide("Stress test: four corruptions, five severities", 2,
              cite="Hendrycks & Dietterich (2019), §4 (five severities; noise, blur, contrast). The lighting ramp is a project choice. Kutlu & Çolak (2026), pp. 16–17, tested one noise level. Design S5.",
              notes="~1 min. Robustness is tested with four corruptions at five severities each, applied to the "
                    "547 test images only; masks are unchanged. Noise, blur and contrast follow ImageNet-C. Dermoscopic "
                    "lighting is uneven, so we use an illumination gradient instead of a uniform brightness shift. "
                    "Training used geometric augmentation only, so none of the four corruptions was seen in training: "
                    "this is a true shift. 21 conditions in total: clean plus 4 times 5. Each model keeps its clean "
                    "validation threshold, so we can see how coverage drifts.")
crs = [("Gaussian noise", "σ = 0.08 → 0.38"), ("Gaussian blur", "σ = 1 → 6 px"),
       ("Contrast loss", "c = 0.4 → 0.05"), ("Illumination gradient", "ramp a = 0.1 → 0.5")]
for i, (h, rngtxt) in enumerate(crs):
    x = 0.5 + i * 2.29
    b = box(s, x, 1.3, 2.14, 2.15, fill=WHITE)
    for k in range(5):
        lv = int(0xE6 - k * 0x22)
        box(s, x + 0.17 + k * 0.37, 1.48, 0.3, 0.3,
            fill=RGBColor(0xF3, max(0x40, 0x70 + (4 - k) * 0x1C), max(0x21, lv - 0x60)), radius=0.15)
    text(s, x + 0.15, 1.95, 1.9, 0.4, [h], size=14, bold=True, margin=0)
    text(s, x + 0.15, 2.38, 1.9, 0.35, [rngtxt], size=14, color=MUTED, margin=0)
    text(s, x + 0.15, 2.85, 1.9, 0.4, ["severity 1 → 5"], size=12, color=MUTED, margin=0)
for i, (big, small) in enumerate([("21", "test conditions (clean + 4 × 5)"), ("547", "test images in each; masks unchanged"),
                                  ("0", "of the four corruptions seen in training (geometric augmentation only)")]):
    x = 0.5 + i * 3.05
    boxtext(s, x, 3.65, 2.9, 1.4, [{"runs": big, "size": 36, "bold": True,
                                    "color": ORANGE if i == 2 else DARK, "space_after": 0},
                                   {"runs": small, "size": 13, "color": MUTED}], fill=TINT if i == 2 else WHITE,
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
    ["06", "Corruption robustness", "Risk rises with severity; the ensemble's AURC advantage over the baseline grows with it"],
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
table(s, 0.5, 1.2, 9.0, 3.6, [
    ["#", "Hypothesis", "Decision", "Key number (95% CI)", "Short reading"],
    ["01", "Baseline entropy ranks bad masks better than random order", "Supported",
     "AURC(random) − AURC(entropy) = 0.0461 [0.0389, 0.0536]",
     "Foreground entropy closes 80% of the random-to-oracle gap"],
    ["02", "MC dropout's AURC is not lower than the baseline's", "Not refuted (hypothesis holds)",
     "ΔAURC (MC entropy − baseline) = +0.00085 [−0.00089, +0.00262]",
     "No selection gain; MC variance is worse"],
    ["03", "5-member ensemble beats MC dropout on Dice, NLL and AURC", "Refuted on AURC",
     "ΔAURC (ensemble − MC) = −0.00047 [−0.00309, +0.00216]",
     "Ensemble wins Dice and NLL; AURC depends on the score family"],
    ["04", "Temperature scaling lowers NLL and ECE; AURC change stays inside its interval", "Refuted",
     "Baseline seed 1 ΔAURC = +0.00065 [+0.00002, +0.00128]",
     "NLL and ECE fall for every model; AURC slightly worse"],
    ["05", "MC dropout costs about T×, the ensemble about M×", "Supported",
     "MC (T = 5) 4.43×, ensemble (M = 5) 5.22× at batch 1; 5.55× training",
     "Cost scales with passes and members"],
    ["06", "Ensemble's AURC advantage over the baseline grows with severity", "Refuted",
     "Gap grows at severity 5 for 1 of 4 types (illumination)",
     "Under noise and low contrast the ensemble ranks worse"],
], col_w=[0.4, 2.4, 1.2, 2.6, 2.4], size=10, name="Decision table")
text(s, 0.5, 4.85, 9.0, 0.35, ["Decisions follow the rules fixed before each run. 03: the entropy-versus-entropy comparison is a post-hoc sensitivity result, not the decision."],
     size=10, color=MUTED, margin=0)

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

# ---------------------------------------------------------------- future work
s = new_slide("Future work", 4,
              cite="Future work section of the night-1 results report (PDF); suspect results S1, S2 and S4 in results-report.md.",
              notes="~1 min. Left: three fixes that matter most for the conclusions. The empty-mask score: at severity 5 "
                    "the foreground score reads confident on empty masks, so rerun experiment 06 after a fix and report "
                    "severities 2 and 3 as the main corruption result. A pre-registered entropy-versus-entropy test for "
                    "H03, because the decision now depends on the score family. And the ensemble entropy after "
                    "temperature scaling, so the H04 ranking claim covers all three methods. Right: more evidence. "
                    "More seeds and more ensembles, more ensemble diversity, larger dropout rates, appearance "
                    "augmentation as a separate arm, GPU timings and data with several annotations per image.")
boxtext(s, 0.5, 1.25, 4.4, 3.3, [
    {"runs": "Fix the score and the tests", "bold": True, "color": ORANGE, "size": 14, "space_after": 6},
    {"runs": [("Empty-mask score  ", {"bold": True}), ("give an empty prediction an explicit score, rerun experiment 06, and report severities 2–3 as the main corruption result", {})], "bullet": True},
    {"runs": [("H03  ", {"bold": True}), ("a pre-registered entropy-versus-entropy test, so the primary score family is fixed before the run", {})], "bullet": True},
    {"runs": [("H04  ", {"bold": True}), ("evaluate the ensemble entropy score after temperature scaling, so the ranking arm covers all three methods", {})], "bullet": True},
], size=12, pad=0.15, space_after=6)
boxtext(s, 5.1, 1.25, 4.4, 3.3, [
    {"runs": "Collect more evidence", "bold": True, "color": ORANGE, "size": 14, "space_after": 6},
    {"runs": [("Seeds  ", {"bold": True}), ("more training seeds for MC dropout, and more ensembles; score each member under corruption", {})], "bullet": True},
    {"runs": [("Diversity  ", {"bold": True}), ("members that do not share a pretrained encoder; larger dropout rates and pass counts; lr 1e-5 for MC dropout", {})], "bullet": True},
    {"runs": [("Augmentation  ", {"bold": True}), ("appearance augmentation as a separate arm", {})], "bullet": True},
    {"runs": [("Cost  ", {"bold": True}), ("timings on a CUDA GPU; memory per model", {})], "bullet": True},
    {"runs": [("Labels  ", {"bold": True}), ("several annotations per image, to compare uncertainty with observer disagreement", {})], "bullet": True},
], size=12, pad=0.15, space_after=5)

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
# ---------------------------------------------------------------- slide numbers (not on the title slide)
for idx, sl in enumerate(prs.slides):
    if idx == 0:
        continue
    tb = sl.shapes.add_textbox(Inches(9.15), Inches(5.24), Inches(0.55), Inches(0.3))
    tb.name = "Slide number"
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = etree.SubElement(p._p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rPr = etree.SubElement(fld, qn("a:rPr"))
    rPr.set("lang", "en-US")
    rPr.set("sz", "1100")
    rPr.set("b", "1")
    sf = etree.SubElement(rPr, qn("a:solidFill"))
    clr = etree.SubElement(sf, qn("a:srgbClr"))
    clr.set("val", "595959")
    etree.SubElement(rPr, qn("a:latin")).set("typeface", FONT)
    etree.SubElement(fld, qn("a:t")).text = str(idx + 1)

prs.save(OUT)

# ---------------------------------------------------------------- Calibri everywhere
# Rewrite every typeface in theme, masters, layouts and slides (Aldrich, Figtree, Arial, ...) to Calibri.
TYPEFACE = re.compile(rb'typeface="(?!\+m[nj]-)(?!Calibri")[^"]+"')
tmp = OUT + ".tmp"
with zipfile.ZipFile(OUT) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("ppt/") and item.filename.endswith(".xml"):
            data = re.sub(rb'(<a:(?:latin|ea|cs|sym|buFont)\b[^>]*?)typeface="(?!Cambria Math)[^"]*"',
                          lambda m: m.group(1) + b'typeface="Calibri"', data)
            data = re.sub(rb'<a:font script="[^"]+" typeface="[^"]*"/>', b"", data)
        zout.writestr(item, data)
import os
os.replace(tmp, OUT)
print("wrote", OUT)
