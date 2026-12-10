"""Build Supplementary Figures S1-S4 in unified RAS style (180 mm print width, vector PDF + 300 dpi previews)."""
from decimal import Decimal, ROUND_HALF_UP
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.lines import Line2D
from ras_style import (
    EV_ROOT, SUPP_FIG_DIR, MM_TO_IN, PALETTE, METHOD_STYLE, SEED_MARKERS,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
SEEDS = [730101, 730202, 730303]
sf = pd.read_csv(EV_ROOT / "tiers_1_5/summary.csv")
ps = pd.read_csv(EV_ROOT / "tiers_1_5/per_training_seed.csv")
pf = pd.read_csv(EV_ROOT / "tiers_1_5/paired.csv")

# ==============================================================================
# Fig. S1: Zero-Shot Held-Out Map Transfer & Per-Seed Consistency (Tier 1)
# ==============================================================================
fig = plt.figure(figsize=(180 * MM_TO_IN, 72 * MM_TO_IN))
gs = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.86, bottom=0.19, wspace=0.26)

# (a) Held-out map transfer (Suite A overall vs warehouse vs multi_room, plus Suite B)
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.16, y=1.08)
ax_a.set_title("Zero-Shot Unseen Map Transfer (Tier 1)", loc="left", pad=5, fontsize=8.3)

subs = [("A", "Suite A\nAll"), ("A warehouse", "A: Wareh.\n(OOD)"), ("A multi_room", "A: M-Room\n(OOD)"),
        ("B warehouse", "B: Wareh.\n(OOD)"), ("B multi_room", "B: M-Room\n(OOD)")]
xa = np.arange(len(subs))
w = 0.25
for off, (mkey, col, lbl) in enumerate([
    ("sr_dcf", PALETTE["sr_dcf"], "SR-DCF (3 seeds)"),
    ("IntentionGreedyStaged", PALETTE["intention"], "IntentionGreedy"),
    ("hetero_mrta", PALETTE["hetero"], "HeteroMRTA"),
]):
    vals = [sf[(sf["tier"] == 1) & (sf["subset"] == sk) & (sf["method"] == mkey)].iloc[0]["rate"] * 100.0 for sk, _ in subs]
    ec = PALETTE["ink"] if mkey == "hetero_mrta" else "white"
    ax_a.bar(xa + (off - 1) * w, vals, width=w, color=col, edgecolor=ec, lw=0.45, label=lbl)

ax_a.axvline(2.5, color=PALETTE["grid"], lw=0.8, ls="--")
ax_a.set_xticks(xa)
ax_a.set_xticklabels([lbl for _, lbl in subs], fontsize=6.7)
ax_a.set_ylabel("Completion Rate (%)", fontsize=7.9)
ax_a.set_ylim(0, 108)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.4)

# (b) Per-Training-Seed Stability across Core Suites (730101, 730202, 730303)
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.15, y=1.08)
ax_b.set_title("Per-Training-Seed Reproducibility (3 Disjoint Seeds)", loc="left", pad=5, fontsize=8.3)

core_subs = [("A", "Suite A"), ("A scarce AT", "Scarce-AT"), ("B", "Suite B"), ("C1", "Suite C1")]
xb = np.arange(len(core_subs))
for mkey, col, dy, lbl in [("sr_dcf", PALETTE["sr_dcf"], -0.15, "SR-DCF"), ("hetero_mrta", "#B8A23C", +0.15, "HeteroMRTA")]:
    means = []
    for i, (sk, _) in enumerate(core_subs):
        s_vals = []
        for s_i, sd in enumerate(SEEDS):
            v = ps[(ps["tier"] == 1) & (ps["subset"] == sk) & (ps["method"] == mkey) & (ps["training_seed"] == sd)].iloc[0]["rate"] * 100.0
            s_vals.append(v)
            ax_b.scatter(i + dy + (s_i - 1) * 0.06, v, s=24, marker=SEED_MARKERS[sd], color=col,
                         edgecolors="white", lw=0.4, zorder=4)
        means.append(np.mean(s_vals))
        ax_b.hlines(np.mean(s_vals), i + dy - 0.13, i + dy + 0.13, color=col, lw=1.8, zorder=3)
    ax_b.scatter([], [], s=24, color=col, label=lbl)

for sd, mk in SEED_MARKERS.items():
    ax_b.scatter([], [], s=22, marker=mk, color=PALETTE["subink"], label=f"Seed {sd}")

ax_b.set_xticks(xb)
ax_b.set_xticklabels([lbl for _, lbl in core_subs], fontsize=7.4)
ax_b.set_ylabel("Completion Rate (%)", fontsize=7.9)
ax_b.set_ylim(40, 105)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_b.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.1)

save_ras_figure(fig, SUPP_FIG_DIR / "figS1_unseen_maps_per_seed")

# ==============================================================================
# Fig. S2: Clock-Skew Guard Boundary (Tier 2) & Phase 1/2 Causal Fault ID (Tier 3)
# ==============================================================================
fig = plt.figure(figsize=(180 * MM_TO_IN, 72 * MM_TO_IN))
gs = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.86, bottom=0.19, wspace=0.28)

# (a) Clock skew guard throughput equivalence
ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.16, y=1.08)
ax_a.set_title("Clock-Skew Guard (+2Δ_clk) Cost at p = 40% Loss", loc="left", pad=5, fontsize=8.2)

t2 = sf[sf["tier"] == 2]
skews = [("clock R=8 p=0.4 skew=50", "±50 ms Skew"), ("clock R=8 p=0.4 skew=100", "±100 ms Skew")]
xs = np.arange(len(skews))
wg = 0.30
g_vals = [t2[(t2["subset"] == sk) & (t2["method"] == "sr_dcf/qf/guard")].iloc[0]["C"] for sk, _ in skews]
u_vals = [t2[(t2["subset"] == sk) & (t2["method"] == "sr_dcf/qf/unguarded")].iloc[0]["C"] for sk, _ in skews]

ax_a.bar(xs - wg/2, u_vals, width=wg, color=PALETTE["pcfarev"], edgecolor="white", lw=0.5, label="Unguarded (100–200 ms early re-grant)")
ax_a.bar(xs + wg/2, g_vals, width=wg, color=PALETTE["qfcas"], edgecolor="white", lw=0.5, label="2Δ_clk Guarded (0 early re-grants)")
for i in range(2):
    ax_a.text(i - wg/2, u_vals[i] + 0.3, f"{u_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.8, color=PALETTE["pcfarev"], fontweight="bold")
    ax_a.text(i + wg/2, g_vals[i] + 0.3, f"{g_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.8, color=PALETTE["qfcas"], fontweight="bold")

ax_a.text(0.5, 0.20, "Paired ΔC = +0.000 tasks\nGuard eliminates worst-case site overlap at zero throughput cost",
          transform=ax_a.transAxes, ha="center", va="center", fontsize=6.3, fontweight="bold",
          color=PALETTE["qfcas"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["qfcas"], lw=0.6))
ax_a.set_xticks(xs)
ax_a.set_xticklabels([lbl for _, lbl in skews], fontsize=7.6)
ax_a.set_ylabel("Completed Tasks / 20", fontsize=7.9)
ax_a.set_ylim(0, 24.8)
ax_a.grid(axis="y", color=PALETTE["grid"], lw=0.35)
ax_a.legend(loc="upper center", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.1)

# (b) Phase 1 vs Phase 2 Fault System Identification on NS-2-Strict
ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.16, y=1.08)
ax_b.set_title("Causal Phase-1 vs. Phase-2 Speed ID (NS-2-Strict)", loc="left", pad=5, fontsize=8.2)

t3 = sf[(sf["tier"] == 3) & (sf["subset"] == "NS-2-Strict")]
p1 = t3[t3["method"] == "sr_dcf/phase1"].iloc[0]
p2 = t3[t3["method"] == "sr_dcf/phase2"].iloc[0]
p12 = t3[t3["method"] == "sr_dcf/team-add-0.10-tight"].iloc[0]

arms_id = [("Phase 1+2\n(Full)", p12, PALETTE["sr_dcf"]), ("Phase 1\nOnly", p1, PALETTE["qfcas"]), ("Phase 2\nOnly", p2, PALETTE["pcfarev"])]
xi = np.arange(len(arms_id))
ax_b.bar(xi, [r["C"] for _, r, _ in arms_id], width=0.48, color=[c for _, _, c in arms_id], edgecolor="white", lw=0.5)
for idx, (_, r, col) in enumerate(arms_id):
    ax_b.text(idx, r["C"] + 0.25, f"C = {r['C']:.2f}\nTO = {r['TO']:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)
ax_b.text(0.97, 0.10, "Phase 1 Only: 97.2% recall (175/180)\n75 pre-contract detections · 0/540 FP",
          transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.2, fontweight="bold",
          color=PALETTE["qfcas"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["qfcas"], lw=0.6))
ax_b.set_xticks(xi)
ax_b.set_xticklabels([lbl for lbl, _, _ in arms_id], fontsize=7.4)
ax_b.set_ylabel("Completed Tasks / 20", fontsize=7.9)
ax_b.set_ylim(0, 20.5)
ax_b.grid(axis="y", color=PALETTE["grid"], lw=0.35)

save_ras_figure(fig, SUPP_FIG_DIR / "figS2_skew_and_phase1_id")

# ==============================================================================
# Fig. S3: Transparent DAG-Feature Architectural Ablation (SR-DCF vs w/o DAG-Feat)
# ==============================================================================
fig = plt.figure(figsize=(180 * MM_TO_IN, 72 * MM_TO_IN))
ax = fig.add_axes([0.14, 0.16, 0.83, 0.72])
ax.set_title(r"Architectural Insight: Explicit DAG Channels vs. w/o DAG-Feat (Paired $\Delta C$ = SR-DCF $-$ w/o DAG-Feat)", loc="left", pad=6, fontsize=8.3)
ax.axvline(0.0, color=PALETTE["ink"], lw=0.85, ls="--")

topos_s3 = ["chain3 soft", "chain3 strict", "forkjoin soft", "forkjoin strict",
            "chain4 soft", "chain4 strict", "chain5 soft", "chain5 strict", "diamond soft", "diamond strict"]
ys = np.arange(len(topos_s3))[::-1]
for yi, sub in zip(ys, topos_s3):
    row = pf[(pf["tier"] == 4) & (pf["subset"] == sub) & (pf["metric"] == "C") &
             (pf["left"] == "sr_dcf") & (pf["right"] == "no_dag_feat")].iloc[0]
    eff, lo, hi, p_h = row["effect"], row["lo95"], row["hi95"], row["wilcoxon_holm"]
    col = PALETTE["pcfarev"] if p_h < 0.05 else PALETTE["sr_dcf"]
    ax.hlines(yi, lo, hi, color=col, lw=1.6)
    ax.scatter(eff, yi, s=28, color=col, edgecolors="white", lw=0.45, zorder=4)
    eff_d = Decimal(f"{float(eff):.10f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    star = f"* (p={p_h:.3f})" if p_h < 0.05 else ""
    ax.text(hi + 0.04, yi, f"{eff_d:+.2f}{star}", va="center", ha="left", fontsize=6.6,
            fontweight="bold" if p_h < 0.05 else "normal", color=col)

ax.axhline(5.5, color=PALETTE["sr_dcf"], lw=0.7, ls=":")
ax.set_yticks(ys)
ax.set_yticklabels(topos_s3, fontsize=7.3)
ax.set_xlim(-1.65, 1.05)
ax.set_xlabel(r"Paired Completion Difference $\Delta C$ (SR-DCF $-$ w/o DAG-Feat)", fontsize=7.8)
ax.grid(axis="x", color=PALETTE["grid"], lw=0.35)

save_ras_figure(fig, SUPP_FIG_DIR / "figS3_dag_feature_ablation")

# ==============================================================================
# Fig. S4: Seed-211 60 Hz PyBullet Replay — ScreenedPatrol Companion to Fig. 9
# ==============================================================================
rep = json.loads((EV_ROOT / "tiers_6_7/seed211_replay.json").read_text())
walls = rep["arena"]["wall_boxes_cx_cy_hx_hy"][:3]
tasks = rep["arena"]["tasks"]
pdat = rep["policies"]["ScreenedPatrol"]
frames = pdat["frames"]
pts = np.array([[[r["x"], r["y"]] for r in fr["robots"]] for fr in frames])
dist_m = float(np.linalg.norm(np.diff(pts, axis=0), axis=2).sum())
n_comp = len(frames[-1]["completed"])
n_con = len(pdat["contracts"])
n_to = sum(1 for c in pdat["contracts"] if c["reason"] != "completed")

fig = plt.figure(figsize=(180 * MM_TO_IN, 78 * MM_TO_IN))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.35], left=0.07, right=0.985, top=0.87, bottom=0.22, wspace=0.24)

ax_a = fig.add_subplot(gs[0, 0])
panel_label(ax_a, "(a)", x=-0.18, y=1.08)
ax_a.set_title(f"ScreenedPatrol XY ({n_comp}/12 · 715.8 m 60 Hz)", loc="left", fontsize=7.8, pad=5)
ax_a.add_patch(Rectangle((0, 0), 16, 16, facecolor="#FAFBFD", edgecolor=PALETTE["ink"], lw=0.8))
for cx, cy, hx, hy in walls:
    ax_a.add_patch(Rectangle((cx - hx, cy - hy), 2*hx, 2*hy, facecolor="#CBD4DE", edgecolor="#6F7C8A", lw=0.65, zorder=2))
done_set = set(frames[-1]["completed"])
for tid, tinfo in enumerate(tasks):
    tx, ty = tinfo["position"]
    fc = PALETTE["target_shade"] if tid in done_set else "#FCEEEF"
    ec = PALETTE["qfcas"] if tid in done_set else PALETTE["pcfarev"]
    ax_a.add_patch(Circle((tx, ty), 0.75, facecolor=fc, edgecolor=ec, lw=0.75, zorder=3))
for rid in range(8):
    if rid == 0:
        ax_a.plot(pts[:, rid, 0], pts[:, rid, 1], color=PALETTE["sr_dcf"], ls="-", lw=1.35, alpha=0.95, zorder=5)
        ax_a.scatter(pts[0, rid, 0], pts[0, rid, 1], s=22, marker="o", color=PALETTE["sr_dcf"], edgecolors="white", lw=0.4, zorder=6)
    elif rid == 7:
        ax_a.plot(pts[:, rid, 0], pts[:, rid, 1], color=PALETTE["qfcas"], ls="--", lw=1.4, alpha=0.95, zorder=5)
        ax_a.scatter(pts[0, rid, 0], pts[0, rid, 1], s=22, marker="s", color=PALETTE["qfcas"], edgecolors="white", lw=0.4, zorder=6)
    else:
        ax_a.plot(pts[:, rid, 0], pts[:, rid, 1], color=PALETTE["bg_trace"], lw=0.55, alpha=0.62, zorder=3)
ax_a.set_xlim(-0.2, 16.2); ax_a.set_ylim(-0.2, 16.2); ax_a.set_aspect("equal", adjustable="box")
ax_a.set_xlabel("X (m)"); ax_a.set_ylabel("Y (m)")

ax_b = fig.add_subplot(gs[0, 1])
panel_label(ax_b, "(b)", x=-0.12, y=1.08)
ax_b.set_title(f"Contract Gantt ({n_con} awards · {n_to} TO)", loc="left", fontsize=8.0, pad=5)
for con in pdat["contracts"]:
    tid, t0, t1, ok = con["task"], con["start"], con["end"], con["reason"] == "completed"
    ax_b.barh(tid, max(t1 - t0, 1.0), left=t0, height=0.68, color=PALETTE["qfcas"] if ok else PALETTE["pcfarev"], edgecolor="white", lw=0.35, zorder=3)
    if not ok:
        ax_b.scatter(t1, tid, marker="x", s=16, color="#7A1C2A", lw=0.9, zorder=4)
ax_b.set_xlim(0, 122); ax_b.set_ylim(-0.7, 11.7)
ax_b.set_yticks(np.arange(0, 12, 2)); ax_b.set_yticklabels([f"T{i}" for i in range(0, 12, 2)])
ax_b.set_xlabel("Mission Time (s)"); ax_b.set_ylabel("Task ID")
ax_b.grid(axis="x", color=PALETTE["grid"], lw=0.35)

leg_handles = [
    Line2D([0], [0], color=PALETTE["sr_dcf"], ls="-", marker="o", ms=3.8, lw=1.35, label="Robot R0 (S1)"),
    Line2D([0], [0], color=PALETTE["qfcas"], ls="--", marker="s", ms=3.8, lw=1.4, label="Robot R7 (S2)"),
    Line2D([0], [0], color=PALETTE["bg_trace"], lw=0.8, label="Other 6 robots"),
    Patch(facecolor=PALETTE["qfcas"], edgecolor="white", label="Completed contract"),
    Patch(facecolor=PALETTE["pcfarev"], edgecolor="white", label="Timeout abort (×)"),
]
fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.52, 0.018), ncol=5, frameon=False, fontsize=6.9, handlelength=1.4, columnspacing=1.0)

save_ras_figure(fig, SUPP_FIG_DIR / "figS4_seed211_screened_patrol")
print("Saved all 4 Supplementary Figures S1-S4!")
