"""Build polished native editable PPTX Graphical Abstract (180 x 72 mm) — Option A."""
import json
from pathlib import Path
from pptx.enum.text import PP_ALIGN
from pptx.enum.dml import MSO_LINE
from PIL import Image
from pptx_utils import (
    make_prs, add_rect, add_oval, add_text, add_line, add_block_arrow, export_pptx,
    C_INDIGO, C_INDIGO_LT, C_GREEN, C_GREEN_LT, C_CORAL, C_INK, C_SUB, C_MUTED,
    C_WALL, C_BG, C_BORDER, C_WHITE,
)

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "data/tiers_6_7/seed211_replay.json"
OUT_DIR = ROOT / "outputs/figures/diagrams"

prs, slide = make_prs(180, 72)

# Clean single-line title + badge (no wrapping!)
add_text(slide, 3.0, 1.2, 126.0, 5.4, "SR-DCF: Stage Before Binding for Resilient Coalition Formation", size=9.6, bold=True, color=C_INDIGO)
add_rect(slide, 130.5, 1.5, 46.5, 4.8, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.65, rounded=True, radius=0.25)
add_text(slide, 130.5, 1.5, 46.5, 4.8, "Triple Spatiotemporal Preconditioner", size=7.0, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

# 3 balanced panels (55.5, 57.5, 53.0 mm)
p1_x, p1_w = 3.0, 55.0
p2_x, p2_w = 62.5, 57.0
p3_x, p3_w = 124.0, 53.0
py, ph = 7.6, 55.4

for px, pw, num, title, badge, badge_c in [
    (p1_x, p1_w, "1", "Phase 1: Soft Staging", "Seed 211 geometry", C_INDIGO),
    (p2_x, p2_w, "2", "Phase 2: Gate & QF-CAS", "Mechanism", C_GREEN),
    (p3_x, p3_w, "3", "Workflow & Coupled Audit", "DAG + Tier 7c", C_INK),
]:
    add_rect(slide, px, py, pw, ph, fill_c=C_BG, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.04)
    add_oval(slide, px + 2.0, py + 1.6, 4.4, 4.4, fill_c=badge_c)
    add_text(slide, px + 2.0, py + 1.6, 4.4, 4.4, num, size=7.3, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_text(slide, px + 7.2, py + 1.5, pw - 8.5, 4.6, title, size=8.0, bold=True, color=C_INK)
    add_text(slide, px + 2.0, py + ph - 4.4, pw - 3.6, 3.8, badge, size=6.2, italic=True, color=C_MUTED, align=PP_ALIGN.RIGHT)

add_block_arrow(slide, 58.6, py + 24.5, 3.3, 4.8, "right", C_INDIGO)
add_block_arrow(slide, 120.1, py + 24.5, 3.3, 4.8, "right", C_GREEN)

# ---- Panel 1: Real Seed-211 map (interior walls only so border stays crisp!) ----
data = json.loads(REPLAY.read_text())
walls = data["arena"]["wall_boxes_cx_cy_hx_hy"][:3]
tasks = data["arena"]["tasks"]
f0 = data["policies"]["sr_dcf"]["frames"][0]["robots"]

mx, my, mw, mh = p1_x + 3.0, py + 7.4, 37.5, 37.5
add_rect(slide, mx, my, mw, mh, fill_c=C_WHITE, line_c=C_MUTED, lw=0.75)

def map_xy(wx, wy):
    return mx + (wx / 16.0) * mw, my + (1.0 - wy / 16.0) * mh

for cx, cy, hx, hy in walls:
    x0, y1 = map_xy(cx - hx, cy - hy)
    x1, y0 = map_xy(cx + hx, cy + hy)
    add_rect(slide, x0, y0, x1 - x0, y1 - y0, fill_c=C_WALL, line_c=C_MUTED, lw=0.45)

t1x, t1y = map_xy(tasks[1]["position"][0], tasks[1]["position"][1])
r_disk = (0.75 / 16.0) * mw
add_oval(slide, t1x - r_disk, t1y - r_disk, 2*r_disk, 2*r_disk, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=1.0)
add_text(slide, t1x - 1.8, t1y + 1.8, 7.0, 3.4, "T1", size=6.8, bold=True, color=C_GREEN)

r0x, r0y = map_xy(f0[0]["x"], f0[0]["y"])
r7x, r7y = map_xy(f0[7]["x"], f0[7]["y"])
add_line(slide, r0x, r0y, t1x, t1y, color=C_CORAL, lw=1.1, dash=MSO_LINE.DASH)

pts_raw = [(fr["robots"][0]["x"], fr["robots"][0]["y"]) for fr in data["policies"]["sr_dcf"]["frames"][:26:3]]
pts_raw.append((tasks[1]["position"][0], tasks[1]["position"][1]))
for (ax, ay), (bx, by) in zip(pts_raw[:-1], pts_raw[1:]):
    x1, y1 = map_xy(ax, ay)
    x2, y2 = map_xy(bx, by)
    add_line(slide, x1, y1, x2, y2, color=C_INDIGO, lw=1.45, dash=MSO_LINE.ROUND_DOT)

add_oval(slide, r0x - 1.7, r0y - 1.7, 3.4, 3.4, fill_c=C_INDIGO, line_c=C_WHITE, lw=0.6)
add_text(slide, r0x - 11.5, r0y - 4.4, 15.0, 3.6, "R0 (S1)", size=6.6, bold=True, color=C_INDIGO, align=PP_ALIGN.RIGHT)
add_oval(slide, r7x - 1.7, r7y - 1.7, 3.4, 3.4, fill_c=C_GREEN, line_c=C_WHITE, lw=0.6)
add_text(slide, r7x - 2.2, r7y - 5.2, 14.5, 3.4, "R7 (S2)", size=6.6, bold=True, color=C_GREEN)

# Right legend inside Panel 1
lx = mx + mw + 1.6
add_line(slide, lx, py + 15.0, lx + 6.5, py + 15.0, C_CORAL, lw=1.2, dash=MSO_LINE.DASH)
add_text(slide, lx - 0.3, py + 16.0, 12.2, 7.5, "Blocked\nchord", size=6.2, color=C_CORAL)
add_line(slide, lx, py + 29.0, lx + 6.5, py + 29.0, C_INDIGO, lw=1.45, dash=MSO_LINE.ROUND_DOT)
add_text(slide, lx - 0.3, py + 30.0, 12.2, 9.5, "Revisable\nstaging\nroute", size=6.2, color=C_INDIGO)

add_text(slide, p1_x + 2.0, py + 45.8, p1_w - 4.0, 4.4, "No lock  ·  Free speed ID  ·  Revisable", size=6.6, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)

# ---- Panel 2: Risk Gate + QF-CAS ----
add_rect(slide, p2_x + 2.6, py + 7.4, p2_w - 5.2, 16.4, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.85, rounded=True, radius=0.08)
add_text(slide, p2_x + 3.8, py + 8.0, p2_w - 7.6, 4.2, "Decoupled-TeamCens Risk Gate", size=7.4, bold=True, color=C_INDIGO)
add_text(slide, p2_x + 3.8, py + 12.4, p2_w - 7.6, 4.4, "Nominal ETA → Actor (Separation Principle)", size=6.4, color=C_INK)
add_text(slide, p2_x + 3.8, py + 17.2, p2_w - 7.6, 5.4, "1 Hz EMA speed ID + 32-contract ACI\n→ Team admission gate ≤ W", size=6.3, bold=True, color=C_SUB)

add_block_arrow(slide, p2_x + p2_w/2 - 2.0, py + 24.4, 4.0, 3.2, "down", C_GREEN)

add_rect(slide, p2_x + 2.6, py + 28.4, p2_w - 5.2, 21.8, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.85, rounded=True, radius=0.07)
add_text(slide, p2_x + 3.8, py + 29.0, p2_w - 7.6, 4.4, "QF-CAS: Quorum-First 16-B Commit", size=7.3, bold=True, color=C_GREEN)

st_w = (p2_w - 10.6) / 3.0
for idx, (st_t, st_b) in enumerate([
    ("1. Quorum", "100% ACK\n0 site lock"),
    ("2. 16-B CAS", "≤2-try CAS\nSite fence"),
    ("3. Commit", "Fenced bind\n+2Δ guard"),
]):
    sx = p2_x + 3.7 + idx * (st_w + 1.6)
    add_rect(slide, sx, py + 34.0, st_w, 14.8, fill_c=C_WHITE, line_c=C_GREEN, lw=0.6, rounded=True, radius=0.10)
    add_text(slide, sx, py + 34.4, st_w, 4.4, st_t, size=6.8, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    add_text(slide, sx, py + 39.0, st_w, 9.2, st_b, size=6.8, bold=True, color=C_INK, align=PP_ALIGN.CENTER)

# ---- Panel 3: DAG Unlock + Coupled Audit ----
add_rect(slide, p3_x + 2.5, py + 7.4, p3_w - 5.0, 26.8, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.07)
add_text(slide, p3_x + 3.3, py + 8.0, p3_w - 6.6, 4.2, "Precedence-Safe Unlock (Schematic)", size=6.9, bold=True, color=C_INK, align=PP_ALIGN.CENTER)

rx, ry = p3_x + 10.2, py + 20.6
c1x, c1y = p3_x + 26.5, py + 15.8
c2x, c2y = p3_x + 26.5, py + 25.4
jx, jy = p3_x + 42.8, py + 20.6
add_line(slide, rx + 3.8, ry - 1.1, c1x - 3.8, c1y, C_GREEN, lw=1.3, arrow_end=True)
add_line(slide, rx + 3.8, ry + 1.1, c2x - 3.8, c2y, C_GREEN, lw=1.3, arrow_end=True)
add_line(slide, c1x + 3.8, c1y + 0.6, jx - 3.8, jy - 1.0, C_INDIGO, lw=1.1, dash=MSO_LINE.DASH, arrow_end=True)
add_line(slide, c2x + 3.8, c2y - 0.6, jx - 3.8, jy + 1.0, C_INDIGO, lw=1.1, dash=MSO_LINE.DASH, arrow_end=True)

add_oval(slide, rx - 4.1, ry - 3.7, 8.2, 7.4, fill_c=C_GREEN, line_c=C_WHITE, lw=0.7)
add_text(slide, rx - 4.1, ry - 3.7, 8.2, 7.4, "u0\nOK", size=6.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
for cx, cy, lbl in [(c1x, c1y, "u1\nOpen"), (c2x, c2y, "u2\nOpen")]:
    add_oval(slide, cx - 4.3, cy - 3.6, 8.6, 7.2, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.95)
    add_text(slide, cx - 4.3, cy - 3.6, 8.6, 7.2, lbl, size=5.9, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)
add_oval(slide, jx - 4.1, jy - 3.6, 8.2, 7.2, fill_c=C_BG, line_c=C_MUTED, lw=0.85)
add_text(slide, jx - 4.1, jy - 3.6, 8.2, 7.2, "u3\nJoin", size=5.9, bold=True, color=C_SUB, align=PP_ALIGN.CENTER)

add_text(slide, p3_x + 3.0, py + 29.8, p3_w - 6.0, 3.8, "All parents complete → join unlocks", size=6.1, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

# Coupled Physics Verified Audit Card (clean legible 3 rows at 500x200!)
add_rect(slide, p3_x + 2.5, py + 35.4, p3_w - 5.0, 15.0, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.85, rounded=True, radius=0.09)
add_text(slide, p3_x + 2.8, py + 35.8, p3_w - 5.6, 4.2, "FullStack · 60 Hz PyBullet (Tier 7c)", size=7.1, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
add_text(slide, p3_x + 2.8, py + 40.1, p3_w - 5.6, 4.6, "0 Double-Bookings · 0 Splits", size=7.4, bold=True, color=C_INK, align=PP_ALIGN.CENTER)
add_text(slide, p3_x + 2.8, py + 45.0, p3_w - 5.6, 4.8, "120 runs · 50% fault · 20% loss", size=6.8, bold=True, color=C_SUB, align=PP_ALIGN.CENTER)

# Bottom single-line banner
add_rect(slide, 3.0, 64.2, 174.0, 5.8, fill_c=C_INDIGO, rounded=True, radius=0.22)
add_text(slide, 4.5, 64.2, 171.0, 5.8, "Staging before binding co-locates peers for wireless commit, exposes speed faults pre-contract, and suppresses DAG lockouts.", size=7.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

pptx_path = OUT_DIR / "GA_graphical_abstract.pptx"
pdf_path, prev_png = export_pptx(prs, pptx_path, make_gray=False, png_dpi=353)
im = Image.open(prev_png).convert("RGB").resize((2500, 1000), Image.Resampling.LANCZOS)
im.save(OUT_DIR / "GA_graphical_abstract.png", dpi=(353, 353))
im.resize((500, 200), Image.Resampling.LANCZOS).save(OUT_DIR / "GA_graphical_abstract_500x200.png")
print("Rebuilt clean GA:", pptx_path, pdf_path)
