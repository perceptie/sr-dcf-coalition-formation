"""Build Fig. 2 (180 x 122 mm): Unified SR-DCF Architecture, Planning–Risk Separation, and QF-CAS Protocol (Option A).
Top left (a): Ego heterogeneous graph (15/26/14) -> Edge-Biased GAT (110,222 params) -> Phase 1 soft intention + CTDE critic.
Top right (b): Planning–Risk Separation (Nominal ETA -> Actor vs 1 Hz EMA + 32-contract ACI -> Decoupled-TeamCens Gate).
Bottom full-width (c): 3-swimlane QF-CAS sequence diagram (Coordinator, Peers, 16-B Task Site, F_site = F_robot + 2Δ_clk).
"""
from pathlib import Path
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx_utils import (
    make_prs, add_rect, add_oval, add_text, add_line, add_block_arrow, export_pptx,
    C_INDIGO, C_INDIGO_LT, C_GREEN, C_GREEN_LT, C_CORAL, C_CORAL_LT, C_PLUM, C_PLUM_LT,
    C_BLUE, C_BLUE_LT, C_GOLD_LT, C_INK, C_SUB, C_MUTED, C_BG, C_BORDER, C_WHITE,
)

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "outputs/figures/diagrams"

prs, slide = make_prs(180, 122)

# ================= PANEL (a): Top Left Ego-Graph Actor + CTDE Critic =================
ax, ay, aw, ah = 2.0, 2.0, 110.0, 59.5
add_rect(slide, ax, ay, aw, ah, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.025)
add_text(slide, ax + 2.0, ay + 1.1, 8.0, 4.6, "(a)", size=9.5, bold=True, color=C_INK)
add_text(slide, ax + 8.5, ay + 1.3, 99.5, 4.4, "Decentralized Ego-Graph Actor (110,222 Params) & Training-Only CTDE Critic", size=7.5, bold=True, color=C_INK)

# 4 horizontal pipeline modules inside Panel (a)
my = ay + 7.6
mh = 32.0

# Box 1: Local Ego Graph
b1x, b1w = ax + 2.4, 24.5
add_rect(slide, b1x, my, b1w, mh, fill_c=C_BG, line_c=C_BLUE, lw=0.8, rounded=True, radius=0.07)
add_rect(slide, b1x, my, b1w, 5.8, fill_c=C_BLUE_LT, line_c=C_BLUE, lw=0.65, rounded=True, radius=0.10)
add_text(slide, b1x, my, b1w, 5.8, "Local Ego Graph", size=6.4, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
add_text(slide, b1x + 1.1, my + 6.6, b1w - 2.2, 24.4,
         "• Robots: F_R = 15\n"
         "  pose, skill, stage\n"
         "• Tasks: F_T = 26\n"
         "  demand, DAG crit.\n"
         "• Edges: F_E = 14\n"
         "  geodesic η, skill, cap.",
         size=5.6, color=C_INK, valign=MSO_ANCHOR.MIDDLE)

# Arrow 1 -> 2
add_block_arrow(slide, b1x + b1w + 0.7, my + 13.8, 2.8, 4.2, "right", C_BLUE)

# Box 2: Edge-Biased GAT
b2x, b2w = b1x + b1w + 4.2, 25.0
add_rect(slide, b2x, my, b2w, mh, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.9, rounded=True, radius=0.07)
add_rect(slide, b2x, my, b2w, 5.8, fill_c=C_INDIGO, rounded=True, radius=0.10)
add_text(slide, b2x, my, b2w, 5.8, "Edge-Biased GAT", size=6.4, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
add_text(slide, b2x + 1.0, my + 6.6, b2w - 2.0, 24.4,
         "2 Layers · d = 64 · 4 Heads\n\n"
         "α_ij ∝ exp(Attn(h_i, h_j)\n"
         "       + EdgeBias(e_ij))\n\n"
         "Fused NumPy actor\n"
         "4.4–33.1 ms / robot",
         size=5.6, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

# Arrow 2 -> 3
add_block_arrow(slide, b2x + b2w + 0.7, my + 13.8, 2.8, 4.2, "right", C_INDIGO)

# Box 3: Phase 1 Soft Intention
b3x, b3w = b2x + b2w + 4.2, 23.0
add_rect(slide, b3x, my, b3w, mh, fill_c=C_BG, line_c=C_INDIGO, lw=0.8, rounded=True, radius=0.07)
add_rect(slide, b3x, my, b3w, 5.8, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.65, rounded=True, radius=0.10)
add_text(slide, b3x, my, b3w, 5.8, "Phase 1: Soft Intent", size=6.3, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)
add_text(slide, b3x + 1.0, my + 6.6, b3w - 2.0, 24.4,
         "Masked Task Logits\n↓\nRevisable Target g_i\n\n• 0 site lock\n• Pre-stages near T_j\n• Free 1 Hz speed ID",
         size=5.6, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

# Arrow 3 -> 4
add_block_arrow(slide, b3x + b3w + 0.7, my + 13.8, 2.8, 4.2, "right", C_GREEN)

# Box 4: Phase 2 Hand-off
b4x, b4w = b3x + b3w + 4.2, 22.7
add_rect(slide, b4x, my, b4w, mh, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.85, rounded=True, radius=0.07)
add_rect(slide, b4x, my, b4w, 5.8, fill_c=C_GREEN, rounded=True, radius=0.10)
add_text(slide, b4x, my, b4w, 5.8, "Phase 2 Trigger", size=6.3, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
add_text(slide, b4x + 1.0, my + 6.6, b4w - 2.0, 24.4,
         "Staged Coalition\nEnters Envelope\n\n→ Pass to Risk Gate\n   in Panel (b)\n→ Trigger QF-CAS\n   in Panel (c)",
         size=5.6, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

# Bottom Dashed CTDE Training-Only Strip
ct_y = ay + 43.4
add_rect(slide, ax + 2.4, ct_y, aw - 4.8, 13.8, fill_c=C_BG, line_c=C_MUTED, lw=0.75, dash=MSO_LINE.DASH, rounded=True, radius=0.09)
add_text(slide, ax + 4.2, ct_y + 0.8, aw - 8.4, 4.0, "Training Only (Discarded at Decentralized Execution)", size=6.0, bold=True, color=C_SUB)
add_text(slide, ax + 4.2, ct_y + 5.0, aw - 8.4, 8.0,
         "CTDE MAPPO Centralized Critic V(s) · 3 independent seeds (180 updates, disjoint streams)\n"
         "Unified curriculum: 65% flat/dynamic + 35% DAG on open/rooms/aisles (2 maps held out)",
         size=5.6, color=C_INK)
# Dashed upward gradient arrow from CTDE strip to GAT
add_line(slide, b2x + b2w/2, ct_y, b2x + b2w/2, my + mh, C_MUTED, lw=0.9, dash=MSO_LINE.DASH, arrow_end=True)
add_text(slide, b2x + b2w/2 + 1.2, ct_y - 3.6, 17.5, 3.4, "PPO gradient", size=5.5, italic=True, color=C_MUTED)

# ================= PANEL (b): Top Right Planning–Risk Separation =================
bx, by, bw, bh = 114.0, 2.0, 64.0, 59.5
add_rect(slide, bx, by, bw, bh, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.025)
add_text(slide, bx + 2.0, by + 1.1, 8.0, 4.6, "(b)", size=9.5, bold=True, color=C_INK)
add_text(slide, bx + 8.5, by + 1.3, 54.0, 4.4, "Planning–Risk Separation", size=7.5, bold=True, color=C_INK)

# Upper branch: Planning (Frozen Nominal ETA)
add_rect(slide, bx + 2.5, by + 7.6, bw - 5.0, 13.8, fill_c=C_INDIGO_LT, line_c=C_INDIGO, lw=0.8, rounded=True, radius=0.09)
add_text(slide, bx + 4.0, by + 8.2, bw - 8.0, 4.4, "Branch 1: Planning Actor (Decoupled)", size=6.5, bold=True, color=C_INDIGO)
add_text(slide, bx + 4.0, by + 12.8, bw - 8.0, 7.8,
         "Receives nominal geodesic ETA η_nom ONLY.\nPreserves stationary training distribution; no\nclosed-loop drift under speed faults.",
         size=5.7, color=C_INK)

# Separation divider badge
add_line(slide, bx + 3.0, by + 23.4, bx + bw - 3.0, by + 23.4, C_CORAL, lw=0.85, dash=MSO_LINE.DASH)
add_rect(slide, bx + 15.0, by + 21.4, 34.0, 4.0, fill_c=C_CORAL_LT, line_c=C_CORAL, lw=0.6, rounded=True, radius=0.35)
add_text(slide, bx + 15.0, by + 21.4, 34.0, 4.0, "Strict Information Barrier", size=5.9, bold=True, color=C_CORAL, align=PP_ALIGN.CENTER)

# Lower branch: Online Diagnostic Risk Gate (Decoupled-TeamCens)
add_rect(slide, bx + 2.5, by + 26.8, bw - 5.0, 23.8, fill_c=C_GREEN_LT, line_c=C_GREEN, lw=0.85, rounded=True, radius=0.08)
add_text(slide, bx + 4.0, by + 27.4, bw - 8.0, 4.4, "Branch 2: Decoupled-TeamCens Gate", size=6.5, bold=True, color=C_GREEN)
add_text(slide, bx + 4.0, by + 32.0, bw - 8.0, 11.4,
         "1. 1 Hz EMA ρ̂_i → b_i = η_i / clip(ρ̂_i, 0.25, 1)\n"
         "2. Fleet-shared 32-contract censored residuals\n"
         "3. Clipped ACI q_t (Add: D=1; Mult: D=max(0.5, b_i))",
         size=5.4, color=C_INK)
add_rect(slide, bx + 3.6, by + 44.0, bw - 7.2, 5.4, fill_c=C_WHITE, line_c=C_GREEN, lw=0.65, rounded=True, radius=0.20)
add_text(slide, bx + 3.6, by + 44.0, bw - 7.2, 5.4, "Admit iff  max_i [b_i + q_t·D(b_i)] ≤ W  (Eqs. 16–17)", size=5.6, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

# Bottom result badge inside Panel (b)
add_rect(slide, bx + 2.5, by + 51.8, bw - 5.0, 5.6, fill_c=C_INDIGO, rounded=True, radius=0.22)
add_text(slide, bx + 3.0, by + 51.8, bw - 6.0, 5.6, "Beats Closed-Loop 7/7 regimes (incl. FaultAware-CL)", size=5.9, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

# ================= PANEL (c): Bottom Full-Width 3-Swimlane QF-CAS Protocol =================
cx, cy, cw, ch = 2.0, 63.5, 176.0, 56.5
add_rect(slide, cx, cy, cw, ch, fill_c=C_WHITE, line_c=C_BORDER, lw=0.65, rounded=True, radius=0.025)
add_text(slide, cx + 2.0, cy + 1.1, 8.0, 4.6, "(c)", size=9.5, bold=True, color=C_INK)
add_text(slide, cx + 8.5, cy + 1.3, 165.0, 4.4, "Quorum-First 16-Byte Fenced Compare-And-Swap Protocol (QF-CAS) — Bounded k + 13 Frames/Proposal", size=7.5, bold=True, color=C_INK)

# 3 horizontal phase background bands (behind lifelines)
s_left = cx + 31.0
s_w = cw - 33.5
b1_x, b1_w = s_left, s_w * 0.33
b2_x, b2_w = b1_x + b1_w + 1.5, s_w * 0.34
b3_x, b3_w = b2_x + b2_w + 1.5, s_w - b1_w - b2_w - 3.0
band_y, band_h = cy + 7.2, 47.0

for bxx, bww, btitle, bfill, bcol in [
    (b1_x, b1_w, "Stage 1: Peer Quorum (0 Site Lock)", C_INDIGO_LT, C_INDIGO),
    (b2_x, b2_w, "Stage 2: 16-B CAS Acquire (≤ 2 Tries)", C_BLUE_LT, C_BLUE),
    (b3_x, b3_w, "Stage 3: Fenced Delivery & Hard Release", C_GREEN_LT, C_GREEN),
]:
    add_rect(slide, bxx, band_y, bww, band_h, fill_c=bfill, line_c=bcol, lw=0.55, rounded=True, radius=0.04)
    add_rect(slide, bxx, band_y, bww, 5.4, fill_c=bcol, rounded=True, radius=0.08)
    add_text(slide, bxx, band_y, bww, 5.4, btitle, size=6.2, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

# 3 horizontal swimlanes (Lifelines)
lane_ys = [cy + 20.5, cy + 34.5, cy + 48.0]
lanes = [
    ("Coordinator\nRobot", C_INDIGO, C_INDIGO_LT),
    ("Coalition\nPeers (k − 1)", C_BLUE, C_BLUE_LT),
    ("16-B Task Site\nRegister", C_GREEN, C_GREEN_LT),
]
for ly, (lname, lcol, llt) in zip(lane_ys, lanes):
    add_rect(slide, cx + 2.4, ly - 4.6, 26.5, 9.2, fill_c=llt, line_c=lcol, lw=0.8, rounded=True, radius=0.14)
    add_text(slide, cx + 2.6, ly - 4.6, 26.1, 9.2, lname, size=6.1, bold=True, color=lcol, align=PP_ALIGN.CENTER)
    add_line(slide, s_left, ly, cx + cw - 2.5, ly, lcol, lw=1.0, dash=MSO_LINE.DASH)

# Stage 1 arrows: Coordinator <-> Peers
x_p1 = b1_x + 5.2
x_p2 = b1_x + 26.8
add_line(slide, x_p1, lane_ys[0], x_p1, lane_ys[1], C_INDIGO, lw=1.25, arrow_end=True)
add_rect(slide, x_p1 + 1.2, lane_ys[0] + 2.8, 19.0, 8.2, fill_c=C_WHITE, line_c=C_INDIGO, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_p1 + 1.4, lane_ys[0] + 2.8, 18.6, 8.2, "PROPOSE\n(u, term, F_robot)", size=5.3, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)

add_line(slide, x_p2, lane_ys[1], x_p2, lane_ys[0], C_INDIGO, lw=1.25, arrow_end=True)
add_rect(slide, x_p2 + 1.2, lane_ys[0] + 2.8, 17.5, 8.2, fill_c=C_WHITE, line_c=C_INDIGO, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_p2 + 1.4, lane_ys[0] + 2.8, 17.1, 8.2, "ACK (100% quorum)\n[silent reject]", size=5.1, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)

# Abort box on Site lane in Stage 1 (showing ZERO site writes!)
add_rect(slide, b1_x + 3.0, lane_ys[2] - 3.6, b1_w - 6.0, 7.2, fill_c=C_WHITE, line_c=C_INDIGO, lw=0.65, rounded=True, radius=0.18)
add_text(slide, b1_x + 3.5, lane_ys[2] - 3.6, b1_w - 7.0, 7.2, "If quorum fails → local abort\n0 site writes · 0 zombie lockout", size=5.7, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER)

# Stage 2 arrows: Coordinator <-> 16-B Task Site
x_c1 = b2_x + 7.5
x_c2 = b2_x + 26.8
add_line(slide, x_c1, lane_ys[0], x_c1, lane_ys[2], C_BLUE, lw=1.3, arrow_end=True)
add_rect(slide, x_c1 + 1.2, lane_ys[1] - 4.2, 16.5, 8.4, fill_c=C_WHITE, line_c=C_BLUE, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_c1 + 1.4, lane_ys[1] - 4.2, 16.1, 8.4, "CAS_ACQUIRE\n(term, F_site)", size=5.4, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

add_line(slide, x_c2, lane_ys[2], x_c2, lane_ys[0], C_BLUE, lw=1.3, arrow_end=True)
add_rect(slide, x_c2 + 1.2, lane_ys[1] - 4.2, 17.5, 8.4, fill_c=C_WHITE, line_c=C_BLUE, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_c2 + 1.4, lane_ys[1] - 4.2, 17.1, 8.4, "CAS_OK (16-B)\n[silent deny]", size=5.2, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

# Skew Guard pill on Stage 2 top (single-line!)
add_rect(slide, b2_x + 2.0, lane_ys[0] - 5.4, b2_w - 4.0, 4.4, fill_c=C_GOLD_LT, line_c=C_INK, lw=0.55, rounded=True, radius=0.25)
add_text(slide, b2_x + 2.0, lane_ys[0] - 5.4, b2_w - 4.0, 4.4, "Skew Guard: F_site = F_robot + 2Δ_clk", size=5.5, bold=True, color=C_INK, align=PP_ALIGN.CENTER)

# Stage 3 arrows: Coordinator -> Peers (COMMIT) and Coordinator -> Site (CAS_COMMIT)
x_m1 = b3_x + 5.8
x_m2 = b3_x + 25.5
add_line(slide, x_m1, lane_ys[0], x_m1, lane_ys[1], C_GREEN, lw=1.3, arrow_end=True)
add_rect(slide, x_m1 + 1.2, lane_ys[0] + 2.8, 17.2, 8.2, fill_c=C_WHITE, line_c=C_GREEN, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_m1 + 1.4, lane_ys[0] + 2.8, 16.8, 8.2, "COMMIT\n(c_i(t) < F_robot)", size=5.2, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

add_line(slide, x_m2, lane_ys[0], x_m2, lane_ys[2], C_GREEN, lw=1.3, arrow_end=True)
add_rect(slide, x_m2 + 1.2, lane_ys[1] - 4.2, 15.6, 8.4, fill_c=C_WHITE, line_c=C_GREEN, lw=0.55, rounded=True, radius=0.16)
add_text(slide, x_m2 + 1.4, lane_ys[1] - 4.2, 15.2, 8.4, "CAS_COMMIT\n(exec ≤ W)", size=5.4, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

# Hard Fence invariant pill at Stage 3 bottom
add_rect(slide, b3_x + 2.2, lane_ys[2] - 3.6, 22.0, 7.2, fill_c=C_GREEN, rounded=True, radius=0.18)
add_text(slide, b3_x + 2.5, lane_ys[2] - 3.6, 21.4, 7.2, "Auto-release @ F_site\n0 double-book · 0 split", size=5.4, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

out_pptx = DIAG / "fig2_srdcf_architecture_qfcas.pptx"
pdf_p, prev_p = export_pptx(prs, out_pptx, make_gray=True, png_dpi=300)
print("Built Fig. 2:", out_pptx, pdf_p, prev_p)
