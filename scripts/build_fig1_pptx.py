"""Build Fig. 1 (180 x 96 mm): Obstructed-Arena Triple Preconditioner Overview (Option A).
Left 48%: Blender 3D isometric open-top Seed-211 aisles arena + crisp editable PPTX callouts.
Right top (b): Starvation vs Thrashing vs Soft Staging aligned timelines.
Right bottom (c): Three preconditioning consequences cards.
"""
from pathlib import Path
from pptx.util import Mm
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx_utils import (
    make_prs, add_rect, add_oval, add_text, add_line, add_block_arrow, export_pptx,
    C_INDIGO, C_INDIGO_LT, C_GREEN, C_GREEN_LT, C_CORAL, C_CORAL_LT, C_PLUM, C_PLUM_LT,
    C_GOLD_LT, C_INK, C_SUB, C_MUTED, C_BG, C_BORDER, C_WHITE,
)

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "outputs/figures/diagrams"
BLENDER_IMG = DIAG / "fig1a_blender_arena.png"

prs, slide = make_prs(180, 96)

# ================= PANEL (a): Left Blender 3D Isometric Arena =================
ax, ay, aw, ah = 2.0, 2.0, 86.5, 92.0
add_rect(slide, ax, ay, aw, ah, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.025)
add_text(slide, ax + 2.0, ay + 1.2, 8.0, 4.8, "(a)", size=9.5, bold=True, color=C_INK)
add_text(slide, ax + 8.5, ay + 1.4, 76.5, 4.6, "Seed-211 Obstructed Arena (16×16 m aisles)", size=7.8, bold=True, color=C_INK)

# Place Blender transparent PNG (aspect 2400x2000 = 1.2 -> 84.5 x 70.4 mm)
img_x, img_y, img_w, img_h = ax + 1.0, ay + 6.8, 84.5, 70.4
slide.shapes.add_picture(str(BLENDER_IMG), Mm(img_x), Mm(img_y), width=Mm(img_w), height=Mm(img_h))

# Helper to place callout pill on top of Blender render using fractional coords
def pill(fx, fy, w, h, text, fill_c, line_c, text_c, size=6.4, bold=True):
    px = img_x + fx * img_w
    py = img_y + fy * img_h
    add_rect(slide, px, py, w, h, fill_c=fill_c, line_c=line_c, lw=0.65, rounded=True, radius=0.3)
    add_text(slide, px, py, w, h, text, size=size, bold=bold, color=text_c, align=PP_ALIGN.CENTER)

# Exact callouts mapped from verified fig1a_blender_arena.png coordinates
pill(0.71, 0.19, 17.5, 4.6, "R0 (Skill 1)", C_INDIGO_LT, C_INDIGO, C_INDIGO, size=6.3)
add_line(slide, img_x + 0.79*img_w, img_y + 0.255*img_h, img_x + 0.77*img_w, img_y + 0.335*img_h, C_INDIGO, lw=0.8)

pill(0.03, 0.18, 17.5, 4.6, "R7 (Skill 2)", C_GREEN_LT, C_GREEN, C_GREEN, size=6.3)
add_line(slide, img_x + 0.16*img_w, img_y + 0.245*img_h, img_x + 0.215*img_w, img_y + 0.28*img_h, C_GREEN, lw=0.8)

pill(0.02, 0.73, 21.0, 4.6, "T1 (0.75 m disk)", C_GREEN_LT, C_GREEN, C_GREEN, size=6.1)
add_line(slide, img_x + 0.125*img_w, img_y + 0.73*img_h, img_x + 0.13*img_w, img_y + 0.65*img_h, C_GREEN, lw=0.8)

pill(0.41, 0.76, 16.5, 4.4, "8 m radio arc", C_WHITE, C_INDIGO, C_INDIGO, size=6.0, bold=False)
pill(0.24, 0.05, 29.0, 4.4, "Geodesic staging detour", C_WHITE, C_INDIGO, C_INDIGO, size=6.1, bold=True)
add_line(slide, img_x + 0.45*img_w, img_y + 0.115*img_h, img_x + 0.48*img_w, img_y + 0.25*img_h, C_INDIGO, lw=0.75)
pill(0.44, 0.46, 21.5, 4.4, "Blocked chord", C_WHITE, C_CORAL, C_CORAL, size=6.1, bold=True)

# Bottom compact legend bar inside Panel (a)
ly = ay + 78.2
add_rect(slide, ax + 2.0, ly, aw - 4.0, 12.2, fill_c=C_BG, line_c=C_BORDER, lw=0.55, rounded=True, radius=0.1)
# Row 1
add_line(slide, ax + 4.0, ly + 3.4, ax + 11.0, ly + 3.4, C_CORAL, lw=1.35, dash=MSO_LINE.DASH)
add_text(slide, ax + 12.0, ly + 1.4, 33.5, 4.0, "Wall-blocked Euclidean chord", size=6.0, color=C_INK)
add_line(slide, ax + 46.5, ly + 3.4, ax + 53.5, ly + 3.4, C_INDIGO, lw=1.5)
add_text(slide, ax + 54.5, ly + 1.4, 30.0, 4.0, "Revisable staging path", size=6.0, color=C_INK)
# Row 2
add_oval(slide, ax + 5.8, ly + 7.2, 3.2, 3.2, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.9)
add_text(slide, ax + 12.0, ly + 6.7, 33.5, 4.0, "Task disk & staged partner", size=6.0, color=C_INK)
add_line(slide, ax + 46.5, ly + 8.8, ax + 53.5, ly + 8.8, C_INDIGO, lw=1.0, dash=MSO_LINE.DASH)
add_text(slide, ax + 54.5, ly + 6.7, 30.0, 4.0, "8 m radio commit range", size=6.0, color=C_INK)

# ================= PANEL (b): Right Top Aligned Timelines =================
bx, by, bw, bh = 90.5, 2.0, 87.5, 50.0
add_rect(slide, bx, by, bw, bh, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.03)
add_text(slide, bx + 2.0, by + 1.2, 8.0, 4.8, "(b)", size=9.5, bold=True, color=C_INK)
add_text(slide, bx + 8.5, by + 1.4, 77.5, 4.6, "Binding Timing Determines Starvation vs. Thrashing", size=7.6, bold=True, color=C_INK)

# Time axis coordinates
tx0, tx1 = bx + 26.5, bx + bw - 3.5
tw = tx1 - tx0
t_commit = tx0 + 0.50 * tw
t_dead = tx0 + 0.80 * tw

# Vertical reference guides for Phase 2 commit & deadline W
add_line(slide, t_commit, by + 8.0, t_commit, by + 44.5, C_BORDER, lw=0.7, dash=MSO_LINE.DASH)
add_line(slide, t_dead, by + 8.0, t_dead, by + 44.5, C_BORDER, lw=0.7, dash=MSO_LINE.DASH)

# Row 1: Eager Screening (Starvation)
r1y = by + 9.2
add_text(slide, bx + 2.2, r1y, 23.5, 9.6, "Eager Gate\n(Starvation)", size=6.6, bold=True, color=C_PLUM)
add_rect(slide, tx0, r1y + 1.6, tw, 6.2, fill_c=C_PLUM_LT, line_c=C_PLUM, lw=0.7, dash=MSO_LINE.DASH, rounded=True, radius=0.18)
add_text(slide, tx0 + 1.0, r1y + 1.6, tw - 2.0, 6.2, "Remote ETA > W  →  Gate blocks award (4/12)", size=6.0, bold=True, color=C_PLUM, align=PP_ALIGN.CENTER)

# Row 2: Unscreened Binding (Thrashing)
r2y = by + 21.0
add_text(slide, bx + 2.2, r2y, 23.5, 9.6, "Unscreened\n(Thrashing)", size=6.6, bold=True, color=C_CORAL)
seg_w = (t_dead - tx0) * 0.44
for sidx in range(2):
    sx = tx0 + sidx * (seg_w + 3.6)
    add_rect(slide, sx, r2y + 1.6, seg_w, 6.2, fill_c=C_CORAL_LT, line_c=C_CORAL, lw=0.8, rounded=True, radius=0.18)
    add_text(slide, sx, r2y + 1.6, seg_w, 6.2, "Bind → Timeout", size=5.8, bold=True, color=C_CORAL, align=PP_ALIGN.CENTER)
    add_oval(slide, sx + seg_w - 1.8, r2y + 0.5, 3.6, 3.6, fill_c=C_CORAL)
    add_text(slide, sx + seg_w - 1.8, r2y + 0.5, 3.6, 3.6, "×", size=6.6, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
add_text(slide, t_dead - 1.5, r2y + 1.6, tx1 - t_dead + 2.0, 6.2, "28 awards", size=6.0, bold=True, color=C_CORAL, align=PP_ALIGN.CENTER)

# Row 3: SR-DCF Two-Phase Soft Staging
r3y = by + 32.8
add_text(slide, bx + 2.2, r3y, 23.5, 9.6, "SR-DCF\n(Soft Staging)", size=6.6, bold=True, color=C_INDIGO)
# Phase 1 bar
add_rect(slide, tx0, r3y + 1.6, t_commit - tx0 - 0.6, 6.2, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.85, dash=MSO_LINE.ROUND_DOT, rounded=True, radius=0.18)
add_text(slide, tx0, r3y + 1.6, t_commit - tx0 - 0.6, 6.2, "Phase 1: Soft Stage (0 lock)", size=5.9, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)
# Phase 2 committed service bar
add_rect(slide, t_commit + 0.6, r3y + 1.6, t_dead - t_commit - 1.2, 6.2, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.9, rounded=True, radius=0.18)
add_text(slide, t_commit + 0.6, r3y + 1.6, t_dead - t_commit - 1.2, 6.2, "Gate + QF-CAS ≤ W", size=5.7, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
# Completion check pill
add_rect(slide, t_dead + 1.0, r3y + 1.6, tx1 - t_dead - 1.0, 6.2, fill_c=C_GREEN, rounded=True, radius=0.22)
add_text(slide, t_dead + 1.0, r3y + 1.6, tx1 - t_dead - 1.0, 6.2, "12/12", size=6.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

# Timeline bottom axis arrow & labels
add_line(slide, tx0, by + 44.6, tx1, by + 44.6, C_INK, lw=0.8, arrow_end=True)
add_text(slide, tx0 - 2.0, by + 45.2, 10.0, 3.8, "t = 0", size=6.0, color=C_SUB)
add_text(slide, t_commit - 10.5, by + 45.2, 21.0, 3.8, "t_b (gate commit)", size=5.9, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
add_text(slide, t_dead - 8.5, by + 45.2, 17.0, 3.8, "t_b + W", size=6.0, color=C_SUB, align=PP_ALIGN.CENTER)

# ================= PANEL (c): Right Bottom 3 Preconditioning Pillars =================
cx, cy, cw, ch = 90.5, 54.0, 87.5, 40.0
add_rect(slide, cx, cy, cw, ch, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.03)
add_text(slide, cx + 2.0, cy + 1.1, 8.0, 4.6, "(c)", size=9.5, bold=True, color=C_INK)
add_text(slide, cx + 8.5, cy + 1.3, 77.5, 4.4, "Three Downstream Preconditioning Consequences", size=7.6, bold=True, color=C_INK)

cards = [
    ("1. Radio Co-Location", C_GREEN, C_GREEN_LT,
     "Peers enter R_c before\n16-B QF-CAS commit",
     "0/0 splits (720 NLOS)\n−94.9% zombie lock"),
    ("2. Phase-1 Speed ID", C_INDIGO, C_INDIGO_LT,
     "Free Phase 1 travel\nreveals speed faults",
     "41.7% pre-contract ID\n(97.2% total · 28/28 ≤ α*)"),
    ("3. DAG Cascade Shield", C_PLUM, C_PLUM_LT,
     "Low root timeouts keep\nparent chains unlocking",
     "0.2–1.5% locked across\nseen & OOD DAGs"),
]
card_w = (cw - 8.0) / 3.0
for idx, (ctitle, cc, clt, cdesc, cstat) in enumerate(cards):
    kx = cx + 2.0 + idx * (card_w + 2.0)
    ky = cy + 6.8
    kh = 31.2
    add_rect(slide, kx, ky, card_w, kh, fill_c=C_BG, line_c=cc, lw=0.75, rounded=True, radius=0.07)
    add_rect(slide, kx, ky, card_w, 6.2, fill_c=clt, line_c=cc, lw=0.65, rounded=True, radius=0.12)
    add_text(slide, kx + 0.5, ky + 0.2, card_w - 1.0, 5.8, ctitle, size=6.2, bold=True, color=cc, align=PP_ALIGN.CENTER)
    add_text(slide, kx + 1.0, ky + 7.2, card_w - 2.0, 10.6, cdesc, size=5.9, color=C_INK, align=PP_ALIGN.CENTER)
    add_rect(slide, kx + 1.3, ky + 19.0, card_w - 2.6, 10.6, fill_c=C_WHITE, line_c=C_BORDER, lw=0.5, rounded=True, radius=0.12)
    add_text(slide, kx + 1.5, ky + 19.2, card_w - 3.0, 10.2, cstat, size=5.9, bold=True, color=cc, align=PP_ALIGN.CENTER)

out_pptx = DIAG / "fig1_triple_preconditioner_overview.pptx"
pdf_p, prev_p = export_pptx(prs, out_pptx, make_gray=True, png_dpi=300)
print("Built Fig. 1:", out_pptx, pdf_p, prev_p)
