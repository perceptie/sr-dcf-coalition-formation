"""Build Fig. 3 (180 x 108 mm): Training Convergence, Task-Fate Partition, and 3-Seed Component Ablations (Option B)."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE, SEED_MARKERS,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
SEEDS = [730101, 730202, 730303]

def load_val(family):
    curves = {}
    for s in SEEDS:
        rows = [json.loads(ln) for ln in (ROOT / "models" / family / str(s) / "validation.jsonl").read_text().splitlines() if ln.strip()]
        curves[s] = pd.DataFrame([(r["update"], r["rate"] * 100.0) for r in rows], columns=["update", "rate"])
    return curves

val_sr = load_val("sr_dcf")
val_ht = load_val("hetero_mrta")

sf = pd.read_csv(EV_ROOT / "tiers_1_5/summary.csv")
pf = pd.read_csv(EV_ROOT / "tiers_1_5/paired.csv")
pfs = pd.read_csv(EV_ROOT / "tiers_1_5/paired_per_training_seed.csv")

fig = plt.figure(figsize=(180 * MM_TO_IN, 108 * MM_TO_IN))
# Top row GridSpec (generous left for y-label; clean vertical separation from bottom)
gs_top = GridSpec(1, 2, figure=fig, width_ratios=[0.95, 1.25],
                  left=0.075, right=0.985, top=0.925, bottom=0.555, wspace=0.25)
# Bottom row GridSpec (wider left margin for full ablation labels!)
gs_bot = GridSpec(1, 3, figure=fig,
                  left=0.148, right=0.985, top=0.405, bottom=0.095, wspace=0.13)

# ================= (a) 3-Seed Validation Learning Curves =================
ax_a = fig.add_subplot(gs_top[0, 0])
panel_label(ax_a, "(a)", x=-0.16, y=1.06)
ax_a.set_title("3-Seed Validation Convergence (180 Updates)", loc="left", pad=5, fontsize=8.4)

for fam, curves, color, lbl, ls in [
    ("sr_dcf", val_sr, PALETTE["sr_dcf"], "SR-DCF (3 seeds)", "-"),
    ("hetero_mrta", val_ht, PALETTE["hetero"], "HeteroMRTA (3 seeds)", "-."),
]:
    xs = curves[SEEDS[0]]["update"].values
    ys = np.vstack([curves[s]["rate"].values for s in SEEDS])
    mean_y = ys.mean(axis=0)
    lo_y, hi_y = ys.min(axis=0), ys.max(axis=0)
    ax_a.fill_between(xs, lo_y, hi_y, color=color, alpha=0.18, lw=0)
    for idx, s in enumerate(SEEDS):
        ax_a.plot(xs, ys[idx], color=color if fam == "sr_dcf" else "#9E8D38", lw=0.65, alpha=0.55, ls=ls)
    edge_c = "#FFFFFF" if fam == "sr_dcf" else PALETTE["ink"]
    ax_a.plot(xs, mean_y, color=color if fam == "sr_dcf" else "#B8A23C", lw=1.6, ls=ls,
              marker="o" if fam == "sr_dcf" else "^", ms=3.8, mec=edge_c, mew=0.45, label=lbl, zorder=4)

ax_a.set_xlabel("MAPPO Policy Update", fontsize=8.0)
ax_a.set_ylabel("Validation Rate (%)", fontsize=8.0)
ax_a.set_xlim(0, 184)
ax_a.set_xticks([0, 45, 90, 135, 180])
ax_a.set_ylim(35, 98)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.4)
ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.95, fontsize=7.1)

# ================= (b) 100% Task-Fate Partition Across Suites A, B, C1 =================
ax_b = fig.add_subplot(gs_top[0, 1])
panel_label(ax_b, "(b)", x=-0.10, y=1.06)
ax_b.set_title("100% Task-Fate Partition Across Suites A, B, and C1", loc="left", pad=5, fontsize=8.4)

suites_b = [("A", "Suite A (640)"), ("B", "Suite B (60 dyn.)"), ("C1", "Suite C1 (120, 8 m)")]
methods_b = [("sr_dcf", "SR"), ("ScreenedAStar", "SA*"), ("PCFARev", "PC"), ("hetero_mrta", "HT")]
x_pos, x_labels, c_vals, n0_vals, nf_vals, group_centers = [], [], [], [], [], []

cur_x = 0.0
for s_idx, (sub, slbl) in enumerate(suites_b):
    g_start = cur_x
    for m_key, m_short in methods_b:
        row = sf[(sf["tier"] == 1) & (sf["subset"] == sub) & (sf["method"] == m_key)].iloc[0]
        tot = row["C"] + row["N0"] + row["Nf"]
        c_vals.append(100.0 * row["C"] / tot)
        n0_vals.append(100.0 * row["N0"] / tot)
        nf_vals.append(100.0 * row["Nf"] / tot)
        x_pos.append(cur_x)
        x_labels.append(m_short)
        cur_x += 1.0
    group_centers.append((g_start + cur_x - 1.0) / 2.0)
    if s_idx < len(suites_b) - 1:
        ax_b.axvline(cur_x - 0.15, color=PALETTE["grid"], lw=0.75, ls="--")
    cur_x += 0.7

x_pos = np.array(x_pos)
c_vals, n0_vals, nf_vals = np.array(c_vals), np.array(n0_vals), np.array(nf_vals)
w_bar = 0.74

ax_b.bar(x_pos, c_vals, width=w_bar, color=PALETTE["qfcas"], edgecolor="white", lw=0.4, label=r"Completed ($C/M$)")
ax_b.bar(x_pos, n0_vals, bottom=c_vals, width=w_bar, color=PALETTE["screened_astar"], edgecolor="white", lw=0.4, label=r"Never awarded ($N_0/M$)")
ax_b.bar(x_pos, nf_vals, bottom=c_vals + n0_vals, width=w_bar, color=PALETTE["pcfarev"], edgecolor="white", lw=0.4, label=r"Post-award fail ($N_f/M$)")

# Crisp vertical percentage labels inside SR-DCF bars (zero clipping!)
for i in range(0, len(x_pos), 4):
    ax_b.text(x_pos[i], c_vals[i] / 2.0, f"{c_vals[i]:.1f}%", ha="center", va="center",
              rotation=90, fontsize=6.4, fontweight="bold", color="white")

ax_b.set_xticks(x_pos)
ax_b.set_xticklabels(x_labels, fontsize=6.8)
ax_b.set_ylim(0, 114)
ax_b.set_ylabel("Task-Fate Share (%)", fontsize=8.0)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.35)

for gc, (_, slbl) in zip(group_centers, suites_b):
    ax_b.text(gc, 103.0, slbl, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["ink"])

ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.0,
            handlelength=1.1, columnspacing=0.9, frameon=False)

# ================= (c) Full-Width 3-Column Paired 3-Seed Ablation Forest Plot =================
ablations = [
    ("no_staging", "w/o Soft Staging"),
    ("no_gate", "w/o Risk Gate"),
    ("no_revision", "w/o Soft Revision"),
    ("no_intention", "w/o Intention Chan."),
    ("no_edge", "w/o Geodesic Edge"),
]
suite_specs = [
    ("A", "Suite A (640 missions)", (-4.4, 0.55)),
    ("B", "Suite B (60 dynamic)", (-11.6, 0.9)),
    ("C1", "Suite C1-Oracle (120, 8 m)", (-8.2, 0.85)),
]

for col_i, (sub, stitle, xlims) in enumerate(suite_specs):
    ax = fig.add_subplot(gs_bot[0, col_i])
    if col_i == 0:
        panel_label(ax, "(c)", x=-0.46, y=1.08)
    ax.set_title(stitle, fontsize=8.0, fontweight="bold", pad=4)
    ax.axvline(0.0, color=PALETTE["ink"], lw=0.75, ls="--", zorder=1)

    ys = np.arange(len(ablations))[::-1]
    for y_i, (ab_key, ab_lbl) in zip(ys, ablations):
        prow = pf[(pf["tier"] == 1) & (pf["subset"] == sub) & (pf["metric"] == "C") &
                  (pf["left"] == "sr_dcf") & (pf["right"] == ab_key)].iloc[0]
        delta, lo, hi, pval = -prow["effect"], -prow["hi95"], -prow["lo95"], prow["wilcoxon_holm"]

        srows = pfs[(pfs["tier"] == 1) & (pfs["subset"] == sub) & (pfs["metric"] == "C") &
                    (pfs["left"] == "sr_dcf") & (pfs["right"] == ab_key)]
        for s_idx, s in enumerate(SEEDS):
            sr = srows[srows["training_seed"] == s]
            if len(sr):
                ax.scatter(-sr.iloc[0]["effect"], y_i + (s_idx - 1) * 0.14, s=16, marker=SEED_MARKERS[s],
                           color=PALETTE["accent_blue"], alpha=0.65, edgecolors="white", lw=0.3, zorder=3)

        col_pt = PALETTE["pcfarev"] if pval < 0.05 else PALETTE["subink"]
        ax.hlines(y_i, lo, hi, color=col_pt, lw=1.6, zorder=4)
        ax.scatter(delta, y_i, s=26, color=col_pt, edgecolors="white", lw=0.45, zorder=5)

        star = "*" if pval < 0.05 else ""
        span = xlims[1] - xlims[0]
        txt_x = hi + span * 0.025
        if txt_x > xlims[1] - span * 0.24:
            txt_x = lo - span * 0.025
            ha = "right"
        else:
            ha = "left"
        txt_y = y_i + (0.26 if (sub == "A" and ab_key in ("no_gate", "no_intention")) else 0.0)
        va = "bottom" if (sub == "A" and ab_key in ("no_gate", "no_intention")) else "center"
        ax.text(txt_x, txt_y, f"{delta:+.2f}{star}", va=va, ha=ha, fontsize=6.6,
                fontweight="bold" if pval < 0.05 else "normal", color=col_pt,
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85), zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl in ablations] if col_i == 0 else [], fontsize=7.5)
    ax.set_xlim(*xlims)
    ax.set_ylim(-0.6, len(ablations) - 0.4)
    ax.set_xlabel(r"Paired $\Delta C$ (Ablation $-$ SR-DCF)", fontsize=7.6)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.35)

    if col_i == 1:
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["accent_blue"], ms=3.8, label="Seed Δ"),
            Line2D([0], [0], marker="o", color=PALETTE["pcfarev"], lw=1.4, ms=4.2, label="Pooled 95% CI"),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, facecolor="white",
                  edgecolor=PALETTE["grid"], fontsize=5.8, handlelength=1.1, borderpad=0.3)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig3_tier1_convergence_ablations")
print("Saved Fig. 3:", pdf_p, png_p)
