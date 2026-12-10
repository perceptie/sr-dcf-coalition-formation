"""Build Fig. 7 (180 x 66 mm): Zero-Shot Large-Fleet Scalability and Wall-Clock Decision Latency (1x3 Horizontal, Option A)."""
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
sci = pd.read_csv(EV_ROOT / "tiers_1_5/summary_ci.csv")
t5 = sci[sci["tier"] == 5]
lat = json.loads((EV_ROOT / "tiers_1_5/latency.json").read_text())

def get_rate_ci(sub, method):
    r = t5[(t5["subset"] == sub) & (t5["method"] == method) & (t5["metric"] == "rate")].iloc[0]
    return r["mean"] * 100.0, r["lo95"] * 100.0, r["hi95"] * 100.0

fig = plt.figure(figsize=(180 * MM_TO_IN, 68 * MM_TO_IN))
gs = GridSpec(1, 3, figure=fig, left=0.068, right=0.988, top=0.84, bottom=0.22, wspace=0.29)

# ================= (a) BT S1-S5 Scaling (N = 8 -> 128, M = 12 -> 200) =================
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.20, y=1.08)
ax_a.set_title("Non-Scarce Scaling (S1–S5)", loc="left", pad=5, fontsize=8.3)

s_keys = ["S1 soft", "S2 soft", "S3 soft", "S4 soft", "S5 soft"]
x_a = np.arange(len(s_keys))
x_lbls_a = ["S1\n8/12", "S2\n16/24", "S3\n32/50", "S4\n64/100", "S5\n128/200"]

for m_key, st_key in [
    ("sr_dcf", "sr_dcf"),
    ("IntentionGreedyStaged", "IntentionGreedyStaged"),
    ("RollingMILP", "RollingMILP"),
    ("hetero_mrta", "hetero_mrta"),
]:
    st = METHOD_STYLE[st_key].copy()
    ys, los, his = [], [], []
    for sk in s_keys:
        m, lo, hi = get_rate_ci(sk, m_key)
        ys.append(m); los.append(lo); his.append(hi)
    ax_a.fill_between(x_a, los, his, color=st["color"], alpha=0.14, lw=0)
    ax_a.plot(x_a, ys, **st)

ax_a.annotate("SR-DCF 99.8%\nvs MILP 67.5%", xy=(3.95, 67.5), xytext=(3.15, 76.5),
              ha="center", fontsize=5.9, fontweight="bold", color=PALETTE["milp"],
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["grid"], lw=0.5),
              arrowprops=dict(arrowstyle="->", color=PALETTE["milp"], lw=0.8))

ax_a.set_xticks(x_a)
ax_a.set_xticklabels(x_lbls_a, fontsize=6.8)
ax_a.set_ylabel("Completion Rate (%)", fontsize=8.0)
ax_a.set_ylim(58, 104)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.0, handlelength=1.4)

# ================= (b) Scarce-AT S2-S4 Strict Scaling =================
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.18, y=1.08)
ax_b.set_title("Hard Scarce-AT Strict (S2–S4)", loc="left", pad=5, fontsize=8.3)

at_keys = ["S2-AT strict", "S3-AT strict", "S4-AT strict"]
x_b = np.arange(len(at_keys))
x_lbls_b = ["S2-AT\n16/32", "S3-AT\n32/64", "S4-AT\n64/128"]

for m_key, st_key in [
    ("sr_dcf", "sr_dcf"),
    ("IntentionGreedyStaged", "IntentionGreedyStaged"),
    ("PCFARev", "PCFARev"),
    ("hetero_mrta", "hetero_mrta"),
]:
    st = METHOD_STYLE[st_key].copy()
    ys, los, his = [], [], []
    for sk in at_keys:
        m, lo, hi = get_rate_ci(sk, m_key)
        ys.append(m); los.append(lo); his.append(hi)
    ax_b.fill_between(x_b, los, his, color=st["color"], alpha=0.14, lw=0)
    ax_b.plot(x_b, ys, **st)

ax_b.annotate("34.5× vs Hetero\n2.8× vs PCFARev", xy=(2, 83.6), xytext=(1.05, 86.0),
              ha="center", fontsize=6.0, fontweight="bold", color=PALETTE["sr_dcf"],
              bbox=dict(boxstyle="round,pad=0.2", fc="#F2F0FA", ec=PALETTE["sr_dcf"], lw=0.55),
              arrowprops=dict(arrowstyle="->", color=PALETTE["sr_dcf"], lw=0.8))

ax_b.set_xticks(x_b)
ax_b.set_xticklabels(x_lbls_b, fontsize=7.0)
ax_b.set_ylabel("Strict Completion Rate (%)", fontsize=8.0)
ax_b.set_ylim(-2, 102)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=5.9, handlelength=1.35)

# ================= (c) Frozen-Graph Wall-Clock Latency (Log ms) =================
ax_c = fig.add_subplot(gs[0, 2])
panel_label(ax_c, "(c)", x=-0.20, y=1.08)
ax_c.set_title("Decision Latency (Median–P95)", loc="left", pad=5, fontsize=8.3)

graphs = lat["graphs"]
xc = np.arange(len(graphs))
xlbls_c = [f"{g['n']}×{g['m']}" for g in graphs]

act_med = [g["stats"]["actor_ms"]["median"] for g in graphs]
act_p95 = [g["stats"]["actor_ms"]["p95"] for g in graphs]
milp_med = [g["stats"]["milp_ms"]["median"] for g in graphs]
milp_p95 = [g["stats"]["milp_ms"]["p95"] for g in graphs]

ax_c.axhline(300.0, color=PALETTE["pcfarev"], lw=0.75, ls=":", zorder=1)
ax_c.text(3.08, 435.0, "MILP 300 ms cap", ha="right", fontsize=5.9, color=PALETTE["pcfarev"], fontweight="bold")

ax_c.fill_between(xc, milp_med, milp_p95, color=PALETTE["milp"], alpha=0.16, lw=0)
ax_c.plot(xc, milp_med, **METHOD_STYLE["RollingMILP"])

ax_c.fill_between(xc, act_med, act_p95, color=PALETTE["sr_dcf"], alpha=0.18, lw=0)
st_act = METHOD_STYLE["sr_dcf"].copy()
st_act["label"] = "SR-DCF actor (1 robot)"
ax_c.plot(xc, act_med, **st_act)

for xi, vm in zip(xc, act_med):
    ax_c.text(xi, vm * 0.72, f"{vm:.1f}", ha="center", va="top", fontsize=6.1, fontweight="bold", color=PALETTE["sr_dcf"])

ax_c.set_yscale("log")
ax_c.set_xticks(xc)
ax_c.set_xticklabels(xlbls_c, fontsize=7.0)
ax_c.set_xlabel("Frozen Graph Scale (N × M)", fontsize=7.6)
ax_c.set_ylabel("Wall-Clock Latency (ms)", fontsize=8.0)
ax_c.set_ylim(2.0, 950.0)
ax_c.grid(axis="y", which="major", color=PALETTE["grid"], lw=0.35)
ax_c.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=5.9, handlelength=1.4)

fig.text(0.20, 0.03, "Fleet Scale (Robots / Tasks)", ha="center", fontsize=7.6)
fig.text(0.52, 0.03, "Scarce-AT Scale (Robots / Tasks)", ha="center", fontsize=7.6)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig7_tier5_scalability_latency")
print("Saved Fig. 7:", pdf_p, png_p)
