"""Build Fig. 8 (180 x 104 mm): 60 Hz PyBullet Buffer Audit, Approach-Clearance Slowdown, and Persistent Risk Streams (Option B)."""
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
E67 = EV_ROOT / "tiers_6_7"
s67 = pd.read_csv(E67 / "summary.csv")
slow = pd.read_csv(E67 / "slowdown_contracts.csv")
sp = pd.read_csv(E67 / "spearman.csv")
miss = pd.read_csv(E67 / "missions.csv")

fig = plt.figure(figsize=(180 * MM_TO_IN, 104 * MM_TO_IN))
gs_top = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0],
                  left=0.075, right=0.935, top=0.925, bottom=0.52, wspace=0.28)
gs_bot = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.395, bottom=0.095, wspace=0.22)

# ================= (a) Dual 2x8 Static Buffer Sweep Heatmaps (Strict Env Viol % & Timeout %) =================
gs_a = gs_top[0, 0].subgridspec(2, 1, hspace=0.34)
sw = s67[s67["tier"] == "sweep"]
deltas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
ws = ["W=8", "W=16"]

mat_env = np.zeros((2, 8))
mat_to = np.zeros((2, 8))
for i, wreg in enumerate(ws):
    for j, d in enumerate(deltas):
        arm_name = f"d={d:.1f}"
        r = sw[(sw["regime"] == wreg) & (sw["arm"] == arm_name)].iloc[0]
        mat_env[i, j] = r["strict_envelope_pct"]
        mat_to[i, j] = r["risk_pct"]

cmap_env = LinearSegmentedColormap.from_list("env_map", ["#EDF6F0", "#F7E2C6", "#DC7F7B", "#9A2B3D"])
cmap_to = LinearSegmentedColormap.from_list("to_map", ["#EDF6F0", "#E4DFF2", "#7869B2", "#332288"])

for idx_m, (mat, cmap, vmax, ttl, show_x) in enumerate([
    (mat_env, cmap_env, 65.0, "Strict Envelope Violation (%)", False),
    (mat_to, cmap_to, 18.0, "Contract Timeout Risk (%)", True),
]):
    ax = fig.add_subplot(gs_a[idx_m, 0])
    if idx_m == 0:
        panel_label(ax, "(a)", x=-0.16, y=1.18)
    ax.set_title(ttl, loc="left", fontsize=7.8, fontweight="bold", pad=3)
    ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    for r_i in range(2):
        for c_i in range(8):
            v = mat[r_i, c_i]
            tc = "white" if v > vmax * 0.56 else PALETTE["ink"]
            ax.text(c_i, r_i, f"{v:.1f}", ha="center", va="center", fontsize=6.2, fontweight="bold", color=tc)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["W=8s", "W=16s"], fontsize=7.0, fontweight="bold")
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels([f"{d:.1f}" for d in deltas] if show_x else [], fontsize=7.0)
    if show_x:
        ax.set_xlabel(r"Static Safety Buffer $\delta$ (s)", fontsize=7.6)
    ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    for e in ("top", "bottom", "left", "right"):
        ax.spines[e].set_visible(True); ax.spines[e].set_color(PALETTE["muted"]); ax.spines[e].set_linewidth(0.55)

# ================= (b) Approach Clearance vs Realized Slowdown Fraction Hexbin =================
ax_b = fig.add_subplot(gs_top[0, 1])
panel_label(ax_b, "(b)", x=-0.17, y=1.07)
ax_b.set_title("Approach Clearance vs. Slowdown Fraction", loc="left", fontsize=8.2, pad=5)

sub_sl = slow[(slow["clearance"] >= 0.0) & (slow["clearance"] <= 0.88) & (slow["epsilon"] >= -0.10) & (slow["epsilon"] <= 0.35)]
hb = ax_b.hexbin(sub_sl["clearance"], sub_sl["epsilon"], gridsize=32, cmap="viridis_r", mincnt=1, bins="log", linewidths=0.1)

# Binned median & 75th percentile overlay
bins = np.linspace(0.01, 0.82, 16)
bx, bmed, bq75 = [], [], []
for b0, b1 in zip(bins[:-1], bins[1:]):
    seg = sub_sl[(sub_sl["clearance"] >= b0) & (sub_sl["clearance"] < b1)]["epsilon"]
    if len(seg) >= 30:
        bx.append((b0 + b1) / 2.0); bmed.append(seg.median()); bq75.append(seg.quantile(0.75))
ax_b.axhline(0.0, color=PALETTE["muted"], lw=0.7, ls=":", zorder=2)
ax_b.plot(bx, bmed, color=PALETTE["pcfarev"], lw=1.65, label="Binned median", zorder=4)
ax_b.plot(bx, bq75, color=PALETTE["pcfarev"], lw=1.05, ls="--", label="75th percentile", zorder=4)

rho_row = sp[(sp["W"] == "pooled") & (sp["covariate"] == "clearance")].iloc[0]
ax_b.text(0.97, 0.95,
          f"n = {int(rho_row['n']):,} contracts\n"
          f"Spearman ρ = {rho_row['rho']:.3f}\n"
          f"95% CI [{rho_row['ci_low']:.3f}, {rho_row['ci_high']:.3f}]",
          transform=ax_b.transAxes, ha="right", va="top", fontsize=6.3, fontweight="bold",
          color=PALETTE["ink"], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["grid"], lw=0.6))

cbar = fig.colorbar(hb, ax=ax_b, pad=0.02, fraction=0.045)
cbar.set_label("Log count", fontsize=6.5)
cbar.ax.tick_params(labelsize=6.2)

ax_b.set_xlabel("Min Approach Clearance (m)", fontsize=7.8)
ax_b.set_ylabel(r"Slowdown $\epsilon = 1 - \eta/\tau_{\mathrm{act}}$", fontsize=7.8)
ax_b.set_xlim(0.0, 0.88)
ax_b.set_ylim(-0.10, 0.34)
ax_b.grid(True, color=PALETTE["grid"], lw=0.35)
ax_b.legend(loc="upper right", bbox_to_anchor=(0.98, 0.65), frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.1)

# ================= (c) Dual-Window 10-Mission Persistent Cumulative Risk Streams (target alpha* = 0.05) =================
mr = miss[(miss["tier"] == "risk") & (miss["mode"] == "persist") & (np.isclose(miss["target"], 0.05))].copy()
for w_idx, W_val in enumerate([8, 16]):
    ax = fig.add_subplot(gs_bot[0, w_idx])
    if w_idx == 0:
        panel_label(ax, "(c)", x=-0.16, y=1.10)
    ax.set_title(f"10-Mission Persistent Streams (W = {W_val} s, α* = 5%)", loc="left", fontsize=8.1, pad=5)
    ax.axhspan(0.0, 5.0, color=PALETTE["target_shade"], alpha=0.65, zorder=0)
    ax.axhline(5.0, color=PALETTE["qfcas"], lw=1.0, ls="--", zorder=2, label="5% Target (α*)")

    for calib, col, ls, lbl in [
        ("legacy", PALETTE["sr_dcf"], "-", "legacy (0.02 / 0.50)"),
        ("tight", PALETTE["pcfarev"], "--", "tight (0.05 / 0.30)"),
    ]:
        sub_c = mr[(mr["W"] == W_val) & (mr["calibration"] == calib)].reset_index(drop=True)
        n_streams = len(sub_c) // 10
        tot_to_by_m = np.zeros(10)
        tot_ct_by_m = np.zeros(10)
        for st_i in range(n_streams):
            blk = sub_c.iloc[st_i * 10:(st_i + 1) * 10]
            cto = blk["TO"].values.cumsum()
            cct = blk["contracts"].values.cumsum()
            tot_to_by_m += blk["TO"].values
            tot_ct_by_m += blk["contracts"].values
            ax.plot(np.arange(1, 11), 100.0 * cto / np.maximum(cct, 1), color=col, lw=0.6, alpha=0.26, zorder=1)
        pooled_cum = 100.0 * tot_to_by_m.cumsum() / np.maximum(tot_ct_by_m.cumsum(), 1)
        ax.plot(np.arange(1, 11), pooled_cum, color=col, lw=1.7, ls=ls,
                marker="o" if calib == "legacy" else "s", ms=3.8, mec="white", mew=0.4, label=lbl, zorder=4)
        end_val = pooled_cum[-1]
        y_off = -0.45 if calib == "legacy" else +0.55
        ax.text(10.15, end_val + y_off, f"{end_val:.2f}%", va="center", ha="left",
                fontsize=6.5, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95), zorder=6)

    ax.set_xlabel("Sequential Mission Index in Persistent Stream", fontsize=7.6)
    if w_idx == 0:
        ax.set_ylabel("Cumulative Timeout Risk (%)", fontsize=7.8)
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlim(0.7, 11.45)
    ax.set_ylim(0, 10.5)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.35)
    if w_idx == 0:
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=6.4)
    else:
        ax.text(0.98, 0.94, "Warm (t > 32): legacy 5.25%, tight 6.07%",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.2, style="italic",
                color=PALETTE["subink"], bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["grid"], lw=0.5))

pdf_p, png_p = save_ras_figure(fig, DATA_FIG_DIR / "fig8_tier6_pybullet_audit")
print("Saved Fig. 8:", pdf_p, png_p)
