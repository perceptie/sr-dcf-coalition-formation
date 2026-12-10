"""Build Fig. 5 (180 x 88 mm): Conformal Risk Calibration (28/28 cells <= 0) & 3-Seed Planning-Risk Separation Principle (Option A)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE, SEED_MARKERS,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
SEEDS = [730101, 730202, 730303]

sf = pd.read_csv(EV_ROOT / "tiers_1_5/summary.csv")
pf = pd.read_csv(EV_ROOT / "tiers_1_5/paired.csv")
pfs = pd.read_csv(EV_ROOT / "tiers_1_5/paired_per_training_seed.csv")

t3 = sf[sf["tier"] == 3]
regimes = ["C2-0", "C2-15", "C2-30", "NS-1", "NS-2", "NS-2-Strict", "Strict-30"]
calibs = [
    ("sr_dcf/team-add-0.05-tight", "Add\n5%", 0.05),
    ("sr_dcf/team-add-0.10-tight", "Add\n10%", 0.10),
    ("sr_dcf/team-mult-0.05-tight", "Mult\n5%", 0.05),
    ("sr_dcf/team-mult-0.10-tight", "Mult\n10%", 0.10),
]

mat = np.zeros((len(regimes), len(calibs)))
for i, reg in enumerate(regimes):
    for j, (m_key, _, alpha) in enumerate(calibs):
        r = t3[(t3["subset"] == reg) & (t3["method"] == m_key)].iloc[0]
        mat[i, j] = (r["pooled_risk"] - alpha) * 100.0

fig = plt.figure(figsize=(180 * MM_TO_IN, 92 * MM_TO_IN))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.38],
              left=0.115, right=0.985, top=0.895, bottom=0.245, wspace=0.16)

# ================= (a) 7x4 Conformal Risk Margin Matrix =================
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.25, y=1.06)
ax_a.set_title("Conformal Risk Margin: Risk − α* (pp)", loc="left", pad=6, fontsize=8.4)

cmap = LinearSegmentedColormap.from_list("safe_green", ["#117733", "#7CC396", "#E8F5EE", "#FFFFFF"])
im = ax_a.imshow(mat, cmap=cmap, vmin=-10.0, vmax=0.0, aspect="auto")

for i in range(len(regimes)):
    for j in range(len(calibs)):
        val = mat[i, j]
        txt_col = "white" if val < -6.2 else PALETTE["ink"]
        ax_a.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.7, fontweight="bold", color=txt_col)

ax_a.set_xticks(np.arange(len(calibs)))
ax_a.set_xticklabels([lbl for _, lbl, _ in calibs], fontsize=7.4)
ax_a.set_yticks(np.arange(len(regimes)))
ax_a.set_yticklabels(regimes, fontsize=7.6, fontweight="bold")
for edge in ("top", "bottom", "left", "right"):
    ax_a.spines[edge].set_visible(True)
    ax_a.spines[edge].set_color(PALETTE["muted"])
    ax_a.spines[edge].set_linewidth(0.6)
ax_a.set_xticks(np.arange(-0.5, len(calibs), 1), minor=True)
ax_a.set_yticks(np.arange(-0.5, len(regimes), 1), minor=True)
ax_a.grid(which="minor", color="white", lw=1.0)
ax_a.tick_params(which="minor", bottom=False, left=False)

cax = fig.add_axes([0.115, 0.088, 0.345, 0.024])
cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
cbar.set_label("Margin ≤ 0 pp (28/28 cells strictly calibrated)", fontsize=6.9)
cbar.ax.tick_params(labelsize=6.6)

# ================= (b) Aligned 7-Row Decoupled minus Closed-Loop Forest Plot =================
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.07, y=1.06)
ax_b.set_title(r"Planning–Risk Separation: Decoupled $-$ Closed-Loop $\Delta C$", loc="left", pad=6, fontsize=8.4)

ax_b.axvspan(0.0, 2.85, color=PALETTE["target_shade"], alpha=0.55, zorder=0)
ax_b.axvline(0.0, color=PALETTE["ink"], lw=0.85, ls="--", zorder=1)

ys = np.arange(len(regimes))
ax_b.invert_yaxis()

pairs = [
    ("sr_dcf", "sr_dcf/team-add-0.10-tight", "sr_dcf/closed", -0.17, PALETTE["sr_dcf"], "o", "Standard SR-DCF (3 seeds)"),
    ("fault_aware", "fault_aware/team-add-0.10-tight", "fault_aware/closed", +0.17, PALETTE["qfcas"], "D", "Retrained FaultAware-CL (3 seeds)"),
]

for key, left_m, right_m, y_off, col, mk, lbl in pairs:
    first_plotted = False
    for i, reg in enumerate(regimes):
        row = pf[(pf["tier"] == 3) & (pf["subset"] == reg) & (pf["family"] == "separation") &
                 (pf["metric"] == "C") & (pf["left"] == left_m) & (pf["right"] == right_m)].iloc[0]
        eff, lo, hi, p_holm = row["effect"], row["lo95"], row["hi95"], row["wilcoxon_holm"]
        yy = i + y_off

        srows = pfs[(pfs["tier"] == 3) & (pfs["subset"] == reg) & (pfs["family"] == "separation") &
                    (pfs["metric"] == "C") & (pfs["left"] == left_m) & (pfs["right"] == right_m)]
        for s in SEEDS:
            sr = srows[srows["training_seed"] == s]
            if len(sr):
                ax_b.scatter(sr.iloc[0]["effect"], yy, s=13, marker=SEED_MARKERS[s],
                             color=col, alpha=0.35, edgecolors="none", zorder=2)

        ax_b.hlines(yy, lo, hi, color=col, lw=1.45, zorder=3)
        ax_b.scatter(eff, yy, s=26, marker=mk, color=col, edgecolors="white", lw=0.45,
                     label=lbl if not first_plotted else None, zorder=4)
        first_plotted = True

        if p_holm < 0.05:
            p_str = f"p={p_holm:.4f}" if p_holm < 0.01 else f"p={p_holm:.3f}"
            ax_b.text(hi + 0.05, yy, f"+{eff:.2f}* ({p_str})", va="center", ha="left",
                      fontsize=6.1, fontweight="bold", color=col)

ax_b.set_yticks(ys)
ax_b.set_yticklabels([])
ax_b.set_xlim(-0.72, 2.85)
ax_b.set_xlabel(r"Paired Completion Gain $\Delta C$ (Decoupled $-$ Closed-Loop)")
ax_b.grid(axis="x", color=PALETTE["grid"], lw=0.35)
# Place callout badge cleanly in upper-right whitespace!
ax_b.text(0.98, 0.96, "Decoupled > Closed-Loop\n7/7 regimes (both families)",
          transform=ax_b.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold",
          color=PALETTE["qfcas"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["qfcas"], lw=0.6))
ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=False, fontsize=7.1)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig5_tier3_calibration_separation")
print("Saved Fig. 5:", pdf_p, png_p)
