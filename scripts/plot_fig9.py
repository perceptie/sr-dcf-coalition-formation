"""Build Fig. 9 (180 x 114 mm): Matched 60 Hz PyBullet Physical Replay Triad (Seed 211, Aisles, W=8 s, Option A).
3 columns: NativeAuction (thrashing) | ScreenedAStar (starvation) | SR-DCF (staged rendezvous).
Top row: equal-aspect XY physical trajectories highlighting coalition robots R0 & R7 + exact wall polygons.
Bottom row: synchronized 0-120 s 12-task contract Gantt timelines.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.lines import Line2D
from ras_style import (
    EV_ROOT, DATA_FIG_DIR, MM_TO_IN, PALETTE,
    apply_ras_style, panel_label, save_ras_figure,
)

apply_ras_style()
rep = json.loads((EV_ROOT / "tiers_6_7/seed211_replay.json").read_text())
arena = rep["arena"]
walls = arena["wall_boxes_cx_cy_hx_hy"][:3]  # interior aisle walls
tasks = arena["tasks"]

cols = [
    ("NativeAuction", "NativeAuction (Thrashing)", "28 contracts · heavy TO"),
    ("ScreenedAStar", "ScreenedA* (Starvation)", "4/12 completed · blocked"),
    ("sr_dcf", "SR-DCF (Soft Staging)", "12/12 completed · 184.7 m"),
]

fig = plt.figure(figsize=(180 * MM_TO_IN, 114 * MM_TO_IN))
gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.92],
              left=0.068, right=0.985, top=0.92, bottom=0.155, hspace=0.31, wspace=0.17)

# ================= TOP ROW: Equal-Aspect Physical Arena Trajectories =================
for c_i, (pkey, ptitle, psub) in enumerate(cols):
    ax = fig.add_subplot(gs[0, c_i])
    if c_i == 0:
        panel_label(ax, "(a)", x=-0.18, y=1.10)
    pdat = rep["policies"][pkey]
    frames = pdat["frames"]
    n_comp = len(frames[-1]["completed"])
    n_con = len(pdat["contracts"])
    n_to = sum(1 for c in pdat["contracts"] if c["reason"] != "completed")
    # Compute total distance from frames
    pts_all = np.array([[[r["x"], r["y"]] for r in fr["robots"]] for fr in frames])  # (T, 8, 2)
    dist_m = float(np.linalg.norm(np.diff(pts_all, axis=0), axis=2).sum())

    ax.set_title(f"{ptitle}\n({n_comp}/12 done · {n_con} awards · {n_to} TO)",
                 fontsize=7.6, fontweight="bold",
                 color=PALETTE["sr_dcf"] if pkey == "sr_dcf" else PALETTE["ink"], pad=4)

    # Arena border & interior aisle walls
    ax.add_patch(Rectangle((0, 0), 16, 16, facecolor="#FAFBFD", edgecolor=PALETTE["ink"], lw=0.8, zorder=0))
    for cx, cy, hx, hy in walls:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy,
                               facecolor="#CBD4DE", edgecolor="#6F7C8A", lw=0.65, zorder=2))

    # Task service disks (solid border = completed, dashed border = unfinished for pure grayscale legibility)
    done_set = set(frames[-1]["completed"])
    for tid, tinfo in enumerate(tasks):
        tx, ty = tinfo["position"]
        is_done = tid in done_set
        fc = PALETTE["target_shade"] if is_done else "#FCEEEF"
        ec = PALETTE["qfcas"] if is_done else PALETTE["pcfarev"]
        ls_disk = "-" if is_done else "--"
        lw_disk = 0.75 if is_done else 1.05
        ax.add_patch(Circle((tx, ty), 0.75, facecolor=fc, edgecolor=ec, linestyle=ls_disk, lw=lw_disk, zorder=3))
        if tid == 1:
            ax.text(tx + 0.1, ty - 1.25, "T1", ha="center", va="top", fontsize=6.0, fontweight="bold", color=ec, zorder=6)

    # Plot 6 muted peer trajectories + highlighted R0 (solid indigo + circle) & R7 (dashed green + square) for grayscale clarity
    for rid in range(8):
        xs, ys = pts_all[:, rid, 0], pts_all[:, rid, 1]
        if rid == 0:
            ax.plot(xs, ys, color=PALETTE["sr_dcf"], ls="-", lw=1.4, alpha=0.95, zorder=5)
            ax.scatter(xs[0], ys[0], s=24, marker="o", color=PALETTE["sr_dcf"], edgecolors="white", lw=0.45, zorder=6)
        elif rid == 7:
            ax.plot(xs, ys, color=PALETTE["qfcas"], ls="--", lw=1.45, alpha=0.95, zorder=5)
            ax.scatter(xs[0], ys[0], s=24, marker="s", color=PALETTE["qfcas"], edgecolors="white", lw=0.45, zorder=6)
        else:
            ax.plot(xs, ys, color=PALETTE["bg_trace"], lw=0.55, alpha=0.62, zorder=3)

    ax.set_xlim(-0.2, 16.2)
    ax.set_ylim(-0.2, 16.2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel("X (m)", fontsize=7.4)
    if c_i == 0:
        ax.set_ylabel("Y (m)", fontsize=7.4)
    else:
        ax.set_yticklabels([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# ================= BOTTOM ROW: Synchronized 0-120 s 12-Task Contract Gantts =================
for c_i, (pkey, _, _) in enumerate(cols):
    ax = fig.add_subplot(gs[1, c_i])
    if c_i == 0:
        panel_label(ax, "(b)", x=-0.18, y=1.08)
    contracts = rep["policies"][pkey]["contracts"]

    for con in contracts:
        tid = con["task"]
        t0, t1 = con["start"], con["end"]
        ok = (con["reason"] == "completed")
        col = PALETTE["qfcas"] if ok else PALETTE["pcfarev"]
        dur = max(t1 - t0, 1.0)
        ax.barh(tid, dur, left=t0, height=0.68, color=col, alpha=0.88 if ok else 0.78,
                edgecolor="white", lw=0.35, zorder=3)
        if not ok:
            ax.scatter(t1, tid, marker="x", s=14, color="#7A1C2A", lw=0.8, zorder=4)

    ax.set_xlim(0, 122)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.set_ylim(-0.7, 11.7)
    ax.set_yticks(np.arange(0, 12, 2))
    ax.set_yticklabels([f"T{i}" for i in range(0, 12, 2)] if c_i == 0 else [], fontsize=7.0)
    ax.set_xlabel("Mission Time (s)", fontsize=7.6)
    if c_i == 0:
        ax.set_ylabel("Task ID", fontsize=7.8)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.35)
    ax.grid(axis="y", color="#EFEFEF", lw=0.3)

# Unified bottom legend
leg_handles = [
    Line2D([0], [0], color=PALETTE["sr_dcf"], ls="-", marker="o", ms=3.8, lw=1.4, label="Robot R0 (S1)"),
    Line2D([0], [0], color=PALETTE["qfcas"], ls="--", marker="s", ms=3.8, lw=1.45, label="Robot R7 (S2)"),
    Line2D([0], [0], color=PALETTE["bg_trace"], lw=0.8, label="Other 6 robots"),
    Patch(facecolor=PALETTE["qfcas"], edgecolor="white", label="Completed contract"),
    Patch(facecolor=PALETTE["pcfarev"], edgecolor="white", label="Timeout abort (×)"),
]
fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.52, 0.012),
           ncol=5, frameon=False, fontsize=7.0, handlelength=1.4, columnspacing=1.0)

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig9_tier6_seed211_replay")
print("Saved Fig. 9:", pdf_p, png_p)
