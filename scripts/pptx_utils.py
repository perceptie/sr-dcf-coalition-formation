"""Shared native PPTX drawing primitives with zero drop-shadow XML hygiene
and exact LibreOffice-verified Arial text spacing for GA, Fig. 1, and Fig. 2.
"""
import subprocess
from pathlib import Path
from pptx import Presentation
from pptx.util import Mm, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml import parse_xml
from PIL import Image

def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

C_INDIGO = rgb("#332288")
C_INDIGO_LT = rgb("#ECEAF7")
C_GREEN = rgb("#117733")
C_GREEN_LT = rgb("#E7F4EC")
C_CORAL = rgb("#CC6677")
C_CORAL_LT = rgb("#FBECEE")
C_GOLD = rgb("#DDCC77")
C_GOLD_LT = rgb("#FCF8E6")
C_PLUM = rgb("#AA4499")
C_PLUM_LT = rgb("#F7EBF5")
C_BLUE = rgb("#4477AA")
C_BLUE_LT = rgb("#EAF1F8")
C_CYAN = rgb("#88CCEE")
C_INK = rgb("#202124")
C_SUB = rgb("#4A4F55")
C_MUTED = rgb("#7C8794")
C_WALL = rgb("#C6CFD9")
C_BG = rgb("#F7F9FB")
C_BORDER = rgb("#CFD6DE")
C_WHITE = rgb("#FFFFFF")

def strip_shadow(shape):
    """Remove PowerPoint/LibreOffice theme shadow completely for crisp flat publication look."""
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for tag in ("effectLst", "effectDag"):
        for el in spPr.findall(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{tag}"):
            spPr.remove(el)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
    # Remove <p:style> theme effectRef if present
    style = shape._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
    if style is not None:
        eff = style.find("{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef")
        if eff is not None:
            eff.set("idx", "0")

def make_prs(w_mm, h_mm):
    prs = Presentation()
    prs.slide_width = Mm(w_mm)
    prs.slide_height = Mm(h_mm)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_WHITE
    return prs, slide

def add_rect(slide, x, y, w, h, fill_c=None, line_c=None, lw=0.7, rounded=False, dash=None, radius=0.06):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Mm(x), Mm(y), Mm(w), Mm(h))
    if rounded:
        sh.adjustments[0] = radius
    if fill_c is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_c
    else:
        sh.fill.background()
    if line_c is not None:
        sh.line.color.rgb = line_c
        sh.line.width = Pt(lw)
        if dash is not None:
            sh.line.dash_style = dash
    else:
        sh.line.fill.background()
    strip_shadow(sh)
    return sh

def add_oval(slide, x, y, w, h, fill_c=None, line_c=None, lw=0.7, dash=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Mm(x), Mm(y), Mm(w), Mm(h))
    if fill_c is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_c
    else:
        sh.fill.background()
    if line_c is not None:
        sh.line.color.rgb = line_c
        sh.line.width = Pt(lw)
        if dash is not None:
            sh.line.dash_style = dash
    else:
        sh.line.fill.background()
    strip_shadow(sh)
    return sh

def add_text(slide, x, y, w, h, text, size=7.8, bold=False, color=C_INK,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, italic=False, line_spacing=1.05):
    tb = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Mm(0.3)
    tf.margin_right = Mm(0.3)
    tf.margin_top = Mm(0.1)
    tf.margin_bottom = Mm(0.1)
    tf.vertical_anchor = valign
    lines = text.split("\n")
    for idx, ln in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ln
        r.font.name = "Arial"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb

def add_line(slide, x1, y1, x2, y2, color=C_INK, lw=1.1, dash=None, arrow_end=False, arrow_start=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(lw)
    if dash is not None:
        conn.line.dash_style = dash
    ln = conn._element.spPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ln")
    if ln is not None:
        if arrow_end:
            ln.append(parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
        if arrow_start:
            ln.append(parse_xml('<a:headEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    strip_shadow(conn)
    return conn

def add_block_arrow(slide, x, y, w, h, direction="right", fill_c=C_INDIGO):
    m = {"right": MSO_SHAPE.RIGHT_ARROW, "down": MSO_SHAPE.DOWN_ARROW, "left": MSO_SHAPE.LEFT_ARROW}
    sh = slide.shapes.add_shape(m[direction], Mm(x), Mm(y), Mm(w), Mm(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_c
    sh.line.fill.background()
    strip_shadow(sh)
    return sh

def export_pptx(prs, pptx_path: Path, make_gray=True, png_dpi=300):
    pptx_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(pptx_path)
    subprocess.run(
        ["/opt/homebrew/bin/soffice", "--headless", "--convert-to", "pdf", "--outdir", str(pptx_path.parent), str(pptx_path)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    pdf_path = pptx_path.with_suffix(".pdf")
    tmp = pptx_path.with_name(pptx_path.stem + "_ppm")
    subprocess.run(["pdftoppm", "-png", "-r", str(png_dpi), "-singlefile", str(pdf_path), str(tmp)], check=True)
    prev_png = pptx_path.with_name(pptx_path.stem + "_preview.png")
    tmp.with_suffix(".png").replace(prev_png)
    if make_gray:
        Image.open(prev_png).convert("L").save(pptx_path.with_name(pptx_path.stem + "_gray.png"))
    return pdf_path, prev_png
