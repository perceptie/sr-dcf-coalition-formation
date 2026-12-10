"""Build Fig. 6 (180 x 110 mm): Precedence-DAG Cascading Collapse & Zero-Shot Unseen Depth/Diamond Generalization (Option A)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
sf = pd.read_csv(EV_ROOT / "tiers_1_5/summary.csv")
t4 = sf[sf["tier"] == 4]

topos = [
    ("chain3", "Chain-3\n(M=18)", 18),
    ("forkjoin", "Fork-Join\n(M=18)", 18),
    ("chain4", "Chain-4\n(M=16)", 16),
    ("chain5", "Chain-5\n(M=20)", 20),
    ("diamond", "Diamond\n(M=16)", 16),
]
methods = [
    ("RollingMILP", "RollingMILP", PALETTE["milp"]),
    ("sr_dcf", "SR-DCF", PALETTE["sr_dcf"]),
    ("IntentionGreedyStaged", "IntentionGreedy", PALETTE["intention"]),
    ("PCFARev", "PCFARev", PALETTE["pcfarev"]),
    ("hetero_mrta", "HeteroMRTA", "#B8A23C"),
]

fig = plt.figure(figsize=(180 * MM_TO_IN, 110 * MM_TO_IN))
gs_a = GridSpec(1, 5, figure=fig, left=0.145, right=0.985, top=0.845, bottom=0.580, wspace=0.14)
gs_b = GridSpec(1, 1, figure=fig, left=0.145, right=0.935, top=0.390, bottom=0.085)

# ================= (a) 5-Topology Horizontal Soft -> Strict Dumbbell Small Multiples =================
ys = np.arange(len(methods))[::-1]

for col_i, (tkey, tlbl, M_tot) in enumerate(topos):
    ax = fig.add_subplot(gs_a[0, col_i])
    if col_i == 0:
        panel_label(ax, "(a)", x=-0.65, y=1.18)
    if col_i >= 2:
        ax.set_facecolor("#FAF9FC")
    ax.set_title(tlbl, fontsize=7.6, fontweight="bold",
                 color=PALETTE["ink"] if col_i < 2 else PALETTE["sr_dcf"], pad=4)

    for y_i, (mkey, mlbl, mcol) in zip(ys, methods):
        r_soft = t4[(t4["subset"] == f"{tkey} soft") & (t4["method"] == mkey)].iloc[0]
        r_str = t4[(t4["subset"] == f"{tkey} strict") & (t4["method"] == mkey)].iloc[0]
        v_soft, v_str = r_soft["rate"] * 100.0, r_str["rate"] * 100.0

        ax.plot([v_str, v_soft], [y_i, y_i], color=mcol, lw=1.6, alpha=0.88, zorder=2)
        ax.scatter(v_soft, y_i, s=26, facecolors="white", edgecolors=mcol, lw=1.15, zorder=3)
        ax.scatter(v_str, y_i, s=28, facecolors=mcol, edgecolors="white", lw=0.4, zorder=4)

        if mkey == "PCFARev" and (v_soft - v_str) > 40:
            ax.text((v_soft + v_str) / 2.0, y_i + 0.30, f"−{v_soft - v_str:.0f} pp", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=PALETTE["pcfarev"])

    ax.set_xlim(-5, 108)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, len(methods) - 0.35)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in methods] if col_i == 0 else [], fontsize=7.5, fontweight="bold")
    ax.set_xlabel("Rate (%)", fontsize=7.3)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.35)

# Clean non-overlapping top headers above subplot titles!
fig.text(0.31, 0.962, "Training-Seen DAG Topologies", ha="center", va="center", fontsize=7.6, fontweight="bold",
         color=PALETTE["subink"], bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["soft_fill"], ec=PALETTE["grid"], lw=0.5))
fig.text(0.735, 0.962, "Zero-Shot Unseen OOD DAG Topologies", ha="center", va="center", fontsize=7.6, fontweight="bold",
         color=PALETTE["sr_dcf"], bbox=dict(boxstyle="round,pad=0.22", fc="#F2F0FA", ec=PALETTE["sr_dcf"], lw=0.5))
fig.add_artist(plt.Line2D([0.483, 0.483], [0.545, 0.985], color=PALETTE["sr_dcf"], lw=0.95, ls="--", transform=fig.transFigure))

# Clean centered legend strictly in the open corridor between (a) and (b)!
leg_ax = fig.add_axes([0.145, 0.455, 0.82, 0.036])
leg_ax.axis("off")
leg_ax.scatter([0.16], [0.5], s=28, facecolors="white", edgecolors=PALETTE["ink"], lw=1.15)
leg_ax.text(0.18, 0.5, "Soft (re-award on timeout)", va="center", fontsize=7.3, color=PALETTE["ink"])
leg_ax.scatter([0.52], [0.5], s=30, facecolors=PALETTE["ink"], edgecolors="white", lw=0.4)
leg_ax.text(0.54, 0.5, "Strict (single-attempt precedence lock)", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["ink"])
leg_ax.set_xlim(0, 1); leg_ax.set_ylim(0, 1)

# ================= (b) Aligned 5x5 Strict Permanently Locked Descendant Fraction Matrix =================
ax_b = fig.add_subplot(gs_b[0, 0])
panel_label(ax_b, "(b)", x=-0.14, y=1.08)
ax_b.set_title("Strict Single-Attempt Permanently Locked Descendant Share (|Locked| / M, %)", loc="left", pad=5, fontsize=8.4)

mat = np.zeros((len(methods), len(topos)))
for i, (mkey, _, _) in enumerate(methods):
    for j, (tkey, _, M_tot) in enumerate(topos):
        r = t4[(t4["subset"] == f"{tkey} strict") & (t4["method"] == mkey)].iloc[0]
        mat[i, j] = 100.0 * r["locked_desc"] / M_tot

cmap = LinearSegmentedColormap.from_list("lock_coral", ["#F7FBF8", "#FCECE6", "#E5989B", "#B5384B"])
im = ax_b.imshow(mat, cmap=cmap, vmin=0.0, vmax=80.0, aspect="auto")

for i in range(len(methods)):
    for j in range(len(topos)):
        v = mat[i, j]
        txt_col = "white" if v >= 45.0 else PALETTE["ink"]
        ax_b.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.3,
                  fontweight="bold" if (v >= 25.0 or i == 1) else "normal", color=txt_col)

ax_b.axvline(1.5, color=PALETTE["sr_dcf"], lw=1.2, ls="--")
ax_b.set_xticks(np.arange(len(topos)))
ax_b.set_xticklabels([f"{t[1].splitlines()[0]} ({'Seen' if idx<2 else 'OOD'})" for idx, t in enumerate(topos)], fontsize=7.3)
ax_b.set_yticks(np.arange(len(methods)))
ax_b.set_yticklabels([lbl for _, lbl, _ in methods], fontsize=7.5, fontweight="bold")
ax_b.set_xticks(np.arange(-0.5, len(topos), 1), minor=True)
ax_b.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
ax_b.grid(which="minor", color="white", lw=1.1)
ax_b.tick_params(which="minor", bottom=False, left=False)
for edge in ("top", "bottom", "left", "right"):
    ax_b.spines[edge].set_visible(True)
    ax_b.spines[edge].set_color(PALETTE["muted"])
    ax_b.spines[edge].set_linewidth(0.6)

cbar = fig.colorbar(im, ax=ax_b, pad=0.015, fraction=0.024)
cbar.set_label("Locked (%)", fontsize=7.0)
cbar.ax.tick_params(labelsize=6.6)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig6_tier4_dag_cascades")
print("Saved Fig. 6:", pdf_p, png_p)
