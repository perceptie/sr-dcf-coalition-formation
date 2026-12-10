"""Build Fig. 10 (180 x 110 mm): End-to-End Coupled Full-Stack Stress Testing (Tiers 7a, 7b, 7c, Option B)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE, METHOD_STYLE,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
s67 = pd.read_csv(EV_ROOT / "tiers_6_7/summary.csv")
m67 = pd.read_csv(EV_ROOT / "tiers_6_7/missions.csv")

fig = plt.figure(figsize=(180 * MM_TO_IN, 118 * MM_TO_IN))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.08, 1.0],
              left=0.075, right=0.985, top=0.94, bottom=0.08, hspace=0.56, wspace=0.25)

# ================= (a) Tier 7a Coupled Kinematic Loss Sweep =================
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.16, y=1.06)
ax_a.set_title("Tier 7a: Coupled Fault + MAC + Loss Sweep", loc="left", pad=5, fontsize=8.3)

s7a = s67[s67["tier"] == "7a"]
losses = ["loss=0.0", "loss=0.2", "loss=0.4"]
xp = [0, 20, 40]
arms_7a = ["FullStack", "P2P", "Static05", "Eager", "Intention", "PCFARev", "Hetero"]
lbl_7a_map = {
    "FullStack": "FullStack", "P2P": "Pure P2P", "Static05": "Static05", "Eager": "Eager-CAS",
    "Intention": "Intention+Stack", "PCFARev": "PCFARev+S05", "Hetero": "Hetero+S05",
}

for arm in arms_7a:
    st = METHOD_STYLE[arm].copy()
    st["label"] = lbl_7a_map[arm]
    ys = [s7a[(s7a["regime"] == lg) & (s7a["arm"] == arm)].iloc[0]["C"] for lg in losses]
    # Average checkpoints within each independent scenario before computing ±1.96*SE (n = 30 scenarios)
    ses = []
    for lg_val in [0.0, 0.2, 0.4]:
        sub_m = m67[(m67["tier"] == "7a") & (m67["loss"] == lg_val) & (m67["arm"] == arm)]
        scen_means = sub_m.groupby(["layout", "seed"])["C"].mean()
        ses.append(1.96 * scen_means.std(ddof=1) / np.sqrt(len(scen_means)))
    ys, ses = np.array(ys), np.array(ses)
    ax_a.fill_between(xp, ys - ses, ys + ses, color=st["color"], alpha=0.10, lw=0)
    ax_a.plot(xp, ys, **st)

ax_a.annotate("P2P: 15 splits across sweep\n(14 at 40%); Static05: 11.5–14.7% risk", xy=(40, 9.6), xytext=(21.0, 16.5),
              ha="center", fontsize=5.7, fontweight="bold", color=PALETTE["subink"],
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["grid"], lw=0.55),
              arrowprops=dict(arrowstyle="->", color=PALETTE["subink"], lw=0.75))

ax_a.set_xticks(xp)
ax_a.set_xticklabels(["0%", "20%", "40%"])
ax_a.set_xlabel("Base Packet Loss (+ 15% MAC + 50 ms Skew + NS-2)", fontsize=7.3)
ax_a.set_ylabel("Completed Tasks / 18", fontsize=7.9)
ax_a.set_ylim(1.5, 19.0)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_a.legend(loc="upper center", bbox_to_anchor=(1.02, -0.25), ncol=7, frameon=True, facecolor="white",
            edgecolor=PALETTE["grid"], fontsize=5.6, handlelength=1.15, columnspacing=0.65, handletextpad=0.32, borderpad=0.3)

# ================= (b) Tier 7b Coupled Strict DAG (Chains & Fork-Join) =================
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.16, y=1.06)
ax_b.set_title("Tier 7b: Coupled Strict DAG (20% Loss + Fault)", loc="left", pad=5, fontsize=8.3)

s7b = s67[s67["tier"] == "7b"]
arms_7b = ["FullStack", "P2P", "Static05", "Eager", "Intention", "PCFARev", "Hetero"]
lbls_7b = ["Full\nStack", "Pure\nP2P", "Static\n0.5s", "Eager\nCAS", "Intent.\n+Stack", "PCFA\n+S05", "Hetero\n+S05"]
xb = np.arange(len(arms_7b))
wb = 0.36

ch_vals = [s7b[(s7b["regime"] == "chain") & (s7b["arm"] == a)].iloc[0]["C"] for a in arms_7b]
jn_vals = [s7b[(s7b["regime"] == "join") & (s7b["arm"] == a)].iloc[0]["C"] for a in arms_7b]

ax_b.bar(xb - wb/2, ch_vals, width=wb, color=PALETTE["sr_dcf"], edgecolor="white", lw=0.4, label="Strict Chains (/18)")
ax_b.bar(xb + wb/2, jn_vals, width=wb, color=PALETTE["qfcas"], edgecolor="white", lw=0.4, label="Strict Fork-Join (/18)")

# Annotate key safety/risk flags above bars
ax_b.text(0, max(ch_vals[0], jn_vals[0]) + 0.55, "0.5% risk\n0 splits", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=PALETTE["qfcas"])
ax_b.text(1, max(ch_vals[1], jn_vals[1]) + 0.55, "7 splits\n33 root P.", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["pcfarev"])
ax_b.text(2, max(ch_vals[2], jn_vals[2]) + 0.55, "9% risk\n17× TO", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["subink"])

ax_b.set_xticks(xb)
ax_b.set_xticklabels(lbls_7b, fontsize=6.4)
ax_b.set_ylabel("Completed Tasks / 18", fontsize=7.9)
ax_b.set_ylim(0, 16.5)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.2)

# ================= (c) Full-Width Tier 7c 60 Hz PyBullet Risk-Completion Trade-off Scatter =================
ax_c = fig.add_subplot(gs[1, :])
panel_label(ax_c, "(c)", x=-0.075, y=1.08)
ax_c.set_title("Tier 7c: 60 Hz PyBullet Coupled Full-Stack Audit (50% Speed Fault + 20% Loss + 15% MAC + 50 ms Skew)", loc="left", pad=5, fontsize=8.3)

s7c = s67[(s67["tier"] == "7c") & (s67["regime"] == "all")]
ax_c.axvspan(0.0, 10.0, color=PALETTE["target_shade"], alpha=0.65, zorder=0)
ax_c.axvline(10.0, color=PALETTE["qfcas"], lw=1.0, ls="--", zorder=1)
ax_c.text(9.6, 3.6, "Target risk ≤ 10%", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["qfcas"])

label_offsets = {
    "FullStack": (0.8, +1.35, "left"),
    "Intention": (-4.5, -1.05, "left"),
    "Eager": (1.2, -0.15, "left"),
    "P2P": (2.1, +0.45, "left"),
    "Static15": (-0.9, -1.25, "right"),
    "Static05": (1.1, +0.20, "left"),
    "Hetero": (-0.6, +2.35, "right"),
}
arm_names = {
    "FullStack": "FullStack (10.88, 4.51% risk, 0/0 splits)",
    "Intention": "IntentionGreedy (10.50, 5.33%)",
    "Eager": "Eager-CAS (8.03, 7.02%)",
    "P2P": "Pure P2P (10.73, 8.52%, 8 splits!)",
    "Static15": "Static 1.5 s (11.08, 19.1%)",
    "Static05": "Static 0.5 s (11.12, 21.7%)",
    "Hetero": "Hetero+Static05 (4.23, 31.7%)",
}

for arm in ["FullStack", "P2P", "Intention", "Eager", "Static15", "Static05", "Hetero"]:
    r = s7c[s7c["arm"] == arm].iloc[0]
    rx, cy = r["risk_pct"], r["C"]
    # Average checkpoints within each independent scenario (n = 40 scenarios)
    sub_c = m67[(m67["tier"] == "7c") & (m67["arm"] == arm)]
    scen_c = sub_c.groupby(["layout", "seed"])["C"].mean()
    c_ci = 1.96 * scen_c.std(ddof=1) / np.sqrt(len(scen_c))

    st = METHOD_STYLE[arm]
    ms = 7.8 if arm == "FullStack" else 6.2
    ec = PALETTE["ink"] if arm in ("P2P", "Hetero", "Static15") else "white"
    ax_c.errorbar(rx, cy, yerr=c_ci, fmt="none", ecolor=PALETTE["subink"], elinewidth=0.9, capsize=2.2, zorder=3)
    ax_c.scatter(rx, cy, s=ms**2 * 1.45, color=st["color"], marker=st["marker"], edgecolors=ec, lw=0.75, zorder=5)

    dx, dy, ha = label_offsets[arm]
    fw = "bold" if arm in ("FullStack", "P2P") else "normal"
    tcol = PALETTE["qfcas"] if arm == "FullStack" else (PALETTE["pcfarev"] if arm == "P2P" else PALETTE["ink"])
    ax_c.annotate(arm_names[arm], xy=(rx, cy), xytext=(rx + dx, cy + dy),
                  ha=ha, va="center", fontsize=6.5, fontweight=fw, color=tcol,
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=1.0),
                  arrowprops=dict(arrowstyle="-", color=PALETTE["muted"], lw=0.6), zorder=7)

# Safety callout box strictly in open center-bottom space (risk 12-26%, C 3.5-6.5)
ax_c.text(0.51, 0.11,
          "Cross-Tier 7 Dual-Zero Safety Audit\n"
          "70,690 QF-CAS proposals across 7a / 7b / 7c:\n"
          "0 double-bookings · 0 split-brains · 0 duplicate services",
          transform=ax_c.transAxes, ha="center", va="bottom", fontsize=6.4, fontweight="bold",
          color=PALETTE["qfcas"], bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["qfcas"], lw=0.7))

ax_c.set_xlabel("Pooled Contract Timeout Risk (%)  [Lower is Safer]", fontsize=8.0)
ax_c.set_ylabel("Completed Tasks / 12", fontsize=8.0)
ax_c.set_xlim(0.0, 34.5)
ax_c.set_ylim(2.9, 13.1)
ax_c.grid(True, color=PALETTE["grid"], lw=0.35)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig10_tier7_coupled_fullstack")
print("Saved Fig. 10:", pdf_p, png_p)
