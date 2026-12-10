"""Build Fig. 4 (180 x 114 mm): Decentralized Wireless QF-CAS, Causal Reordering, MAC/Wall-NLOS, and 240k Handshake Law (Option A)."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE, METHOD_STYLE,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()

sf = pd.read_csv(EV_ROOT / "tiers_1_5/summary.csv")
sci = pd.read_csv(EV_ROOT / "tiers_1_5/summary_ci.csv")
wc = json.loads((EV_ROOT / "tiers_1_5/wireless_controls.json").read_text())

t2 = sf[sf["tier"] == 2]
t2ci = sci[sci["tier"] == 2]

def get_ci(subset, method, metric):
    r = t2ci[(t2ci["subset"] == subset) & (t2ci["method"] == method) & (t2ci["metric"] == metric)].iloc[0]
    return r["mean"], r["lo95"], r["hi95"]

fig = plt.figure(figsize=(180 * MM_TO_IN, 114 * MM_TO_IN))
gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.925, top=0.935, bottom=0.135, hspace=0.40, wspace=0.30)

# ================= (a) 8 m Packet-Loss Sweep (0–60%) =================
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.16, y=1.06)
ax_a.set_title("8 m Decentralized Loss Sweep (0–60%)", loc="left", pad=5)

ps = [0.0, 0.2, 0.4, 0.6]
p_pct = [0, 20, 40, 60]
series_a = [
    ("sr_dcf/oracle", "oracle", "Oracle (ideal)"),
    ("sr_dcf/qf", "qf", "QF-CAS (ours)"),
    ("sr_dcf/p2p", "p2p", "Pure P2P"),
    ("sr_dcf/eager-base", "eager", "Eager-base"),
]
for m_key, st_key, lbl in series_a:
    st = METHOD_STYLE[st_key].copy()
    st["label"] = lbl
    ys, los, his = [], [], []
    for p in ps:
        m, lo, hi = get_ci(f"C1-extended R=8 p={p:.1f}", m_key, "C")
        ys.append(m); los.append(lo); his.append(hi)
    ys, los, his = np.array(ys), np.array(los), np.array(his)
    ax_a.fill_between(p_pct, los, his, color=st["color"], alpha=0.14, lw=0)
    ax_a.plot(p_pct, ys, **st)

ax_a.set_xlabel("Independent Link Packet Loss p (%)")
ax_a.set_ylabel("Completed Tasks / 20")
ax_a.set_xticks(p_pct)
ax_a.set_ylim(0, 21.5)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.4)
ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.9)

# ================= (b) 1:1 Matched-Retry Causal Reordering Control =================
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.20, y=1.09)
ax_b.set_title("1:1 Matched-Retry Causal Reordering", loc="left", pad=5)

x = np.arange(len(ps))
w = 0.34
qf_z, eg_z, qf_c, eg_c = [], [], [], []
for p in ps:
    sub = f"matched R=8 p={p:.1f}"
    qf_z.append(t2[(t2["subset"] == sub) & (t2["method"] == "sr_dcf/qf")].iloc[0]["zombie_s"])
    eg_z.append(t2[(t2["subset"] == sub) & (t2["method"] == "sr_dcf/eager")].iloc[0]["zombie_s"])
    qf_c.append(t2[(t2["subset"] == sub) & (t2["method"] == "sr_dcf/qf")].iloc[0]["C"])
    eg_c.append(t2[(t2["subset"] == sub) & (t2["method"] == "sr_dcf/eager")].iloc[0]["C"])

ax_b.bar(x - w/2, eg_z, width=w, color=PALETTE["eager"], alpha=0.82, edgecolor="white", lw=0.4, label="Eager-CAS zombie")
ax_b.bar(x + w/2, qf_z, width=w, color=PALETTE["qfcas"], alpha=0.92, edgecolor="white", lw=0.4, label="QF-CAS zombie")
ax_b.set_xticks(x)
ax_b.set_xticklabels([f"{int(p*100)}%" for p in ps])
ax_b.set_xlabel("Packet Loss p (Identical 2-Try Budget)")
ax_b.set_ylabel("Zombie Lockout (site·s / mission)")
ax_b.set_ylim(0, 325)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.4)

# Clean non-overlapping callout pill in empty left-middle zone
ax_b.annotate("−94.9% zombie\n(224.8 → 11.4)", xy=(2 + w/2, qf_z[2] + 5), xytext=(0.48, 174),
              ha="center", fontsize=6.2, fontweight="bold", color=PALETTE["qfcas"],
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["qfcas"], lw=0.6),
              arrowprops=dict(arrowstyle="->", color=PALETTE["qfcas"], lw=0.9, connectionstyle="arc3,rad=-0.10"))

ax_b2 = ax_b.twinx()
ax_b2.spines["top"].set_visible(False)
ax_b2.spines["right"].set_color(PALETTE["sr_dcf"])
ax_b2.spines["right"].set_linewidth(0.75)
delta_c = np.array(qf_c) - np.array(eg_c)
ax_b2.plot(x, delta_c, color=PALETTE["sr_dcf"], lw=1.55, marker="o", ms=4.5, mec="white", mew=0.4, label=r"$\Delta C$ (QF $-$ Eager)")
for xi, dc, yoff in [(1, delta_c[1], 0.55), (2, delta_c[2], 0.55), (3, delta_c[3], 0.55)]:
    ax_b2.text(xi, dc + yoff, f"+{dc:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold",
               color=PALETTE["sr_dcf"], bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
ax_b2.set_ylabel(r"Paired Gain $\Delta C$ (Tasks)", color=PALETTE["sr_dcf"])
ax_b2.tick_params(axis="y", colors=PALETTE["sr_dcf"])
ax_b2.set_ylim(-0.6, 11.5)

h1, l1 = ax_b.get_legend_handles_labels()
h2, l2 = ax_b2.get_legend_handles_labels()
ax_b.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.3)

# ================= (c) MAC Collisions & Wall-Attenuated NLOS (at p = 40%) =================
ax_c = fig.add_subplot(gs[1, 0])
panel_label(ax_c, "(c)", x=-0.16, y=1.06)
ax_c.set_title("MAC Collisions & Wall-NLOS (p = 40% Base Loss)", loc="left", pad=5)

conds = [
    ("MAC R=8 p=0.4 coll=0.15", "MAC\n15%"),
    ("MAC R=8 p=0.4 coll=0.30", "MAC\n30%"),
    ("NLOS R=8 p=0.4 wall=0.25", "Wall\n25%"),
    ("NLOS R=8 p=0.4 wall=0.50", "Wall\n50%"),
]
xc = np.arange(len(conds))
wc_bar = 0.25
bars_m = [
    ("sr_dcf/qf", PALETTE["qfcas"], "QF-CAS (0 splits)"),
    ("sr_dcf/p2p", PALETTE["p2p"], "Pure P2P (splits)"),
    ("sr_dcf/eager", PALETTE["eager"], "Eager-CAS"),
]
for off_i, (m_key, col, lbl) in enumerate(bars_m):
    means, errs_lo, errs_hi, splits = [], [], [], []
    for sub, _ in conds:
        m, lo, hi = get_ci(sub, m_key, "C")
        means.append(m); errs_lo.append(m - lo); errs_hi.append(hi - m)
        splits.append(int(t2[(t2["subset"] == sub) & (t2["method"] == m_key)].iloc[0]["total_task_splits"]))
    pos = xc + (off_i - 1) * wc_bar
    ec = PALETTE["ink"] if m_key == "sr_dcf/p2p" else "white"
    ax_c.bar(pos, means, width=wc_bar, color=col, edgecolor=ec, lw=0.5, label=lbl)
    ax_c.errorbar(pos, means, yerr=[errs_lo, errs_hi], fmt="none", ecolor=PALETTE["ink"], elinewidth=0.75, capsize=1.6, capthick=0.65)
    if m_key == "sr_dcf/p2p":
        for px_i, mv, ehi, sp in zip(pos, means, errs_hi, splits):
            ax_c.text(px_i, mv + ehi + 0.55, f"{sp} sp.", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PALETTE["pcfarev"])

ax_c.axvline(1.5, color=PALETTE["grid"], lw=0.8, ls="--")
ax_c.set_xticks(xc)
ax_c.set_xticklabels([lbl for _, lbl in conds], fontsize=7.4)
ax_c.set_ylabel("Completed Tasks / 20")
ax_c.set_ylim(0, 26.8)
ax_c.set_yticks([0, 5, 10, 15, 20])
ax_c.grid(axis="y", color=PALETTE["grid"], lw=0.4)
ax_c.text(0.5, 24.5, "QF-CAS: 0 DB, 0 splits (480 shown; 1,440 across all 12 cells)",
          transform=ax_c.get_yaxis_transform(), ha="center", va="center", fontsize=6.0, fontweight="bold",
          color=PALETTE["qfcas"], bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["target_shade"], ec=PALETTE["qfcas"], lw=0.6))
ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.8)

# ================= (d) 240,000 Controlled Handshakes Parity Square =================
ax_d = fig.add_subplot(gs[1, 1])
panel_label(ax_d, "(d)", x=-0.20, y=1.09)
ax_d.set_title("Analytical vs. Empirical Law (240k Handshakes)", loc="left", pad=5)

cells = pd.DataFrame(wc["cells"])
cells["emp_full"] = cells["full"] / cells["trials"]
tol = cells["tolerance"].max()

xs_line = np.linspace(0, 1, 100)
ax_d.fill_between(xs_line, np.clip(xs_line - tol, 0, 1), np.clip(xs_line + tol, 0, 1),
                  color=PALETTE["soft_fill"], edgecolor="none", label=f"Hoeffding (±{tol:.3f})")
ax_d.plot([0, 1], [0, 1], color=PALETTE["ink"], lw=0.9, ls="--", label="Parity (y = x)")

for k_val, (col, mk, lbl) in {2: (PALETTE["sr_dcf"], "o", "k = 2"), 3: (PALETTE["qfcas"], "D", "k = 3"), 4: (PALETTE["pcfarev"], "s", "k = 4")}.items():
    sub_c = cells[cells["k"] == k_val]
    ax_d.scatter(sub_c["full_theory"], sub_c["emp_full"], s=20, color=col, marker=mk,
                 edgecolors="white", lw=0.35, alpha=0.9, label=lbl, zorder=4)

ax_d.text(0.97, 0.06, f"72 cells (3,333–3,334 trials) = {int(wc['total']):,}\nmax |err| = {wc['max_abs_full']:.4f} (216/216 PASS)",
          transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.2, fontweight="bold",
          color=PALETTE["ink"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["grid"], lw=0.6))

ax_d.set_xlabel("Analytical Full-Commit Probability (Theorem 3(a), Eq. (7))")
ax_d.set_ylabel("Empirical Full-Commit Frequency")
ax_d.set_xlim(-0.02, 1.02)
ax_d.set_ylim(-0.02, 1.02)
ax_d.grid(True, color=PALETTE["grid"], lw=0.35)
ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.2, ncol=2)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig4_tier2_wireless_qfcas")
print("Saved Fig. 4:", pdf_p, png_p)
