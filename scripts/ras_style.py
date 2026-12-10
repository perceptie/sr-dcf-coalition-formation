"""Unified visual style engine for SR-DCF Elsevier RAS manuscript figures.
Exact Paul Tol Muted + Neutral Ink cross-medium palette, Arial typography,
180 mm double-column print width, TrueType font embedding (pdf.fonttype=42).
"""
from pathlib import Path
import subprocess
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EV_ROOT = ROOT / "data"
FIG_ROOT = ROOT / "outputs/figures"
DATA_FIG_DIR = FIG_ROOT / "data"
DIAG_FIG_DIR = FIG_ROOT / "diagrams"
SUPP_FIG_DIR = FIG_ROOT / "supp"
for _d in (DATA_FIG_DIR, DIAG_FIG_DIR, SUPP_FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_MM = 180.0
SINGLE_COL_MM = 88.0

# Exact Paul Tol Muted + Neutral Ink cross-medium palette
PALETTE = {
    "sr_dcf": "#332288",          # Indigo (primary)
    "qfcas": "#117733",           # Deep Green (QF-CAS / FullStack / Completed)
    "pcfarev": "#CC6677",         # Coral (PCFARev / Unscreened / Timeout)
    "hetero": "#DDCC77",          # Sand Gold (HeteroMRTAAdapt — pair with dark edge!)
    "screened_astar": "#AA4499",  # Plum Purple (ScreenedAStar / N0)
    "milp": "#383838",            # Charcoal (RollingMILP)
    "intention": "#999933",       # Olive (IntentionGreedyStaged)
    "p2p": "#88CCEE",             # Sky Cyan (Pure P2P — pair with dark edge!)
    "eager": "#882255",           # Wine Burgundy (Eager-CAS)
    "static": "#686868",          # Mid Gray (Static05 / Static15)
    "oracle": "#202124",          # Ink Black (Oracle)
    "ink": "#202124",
    "subink": "#4A4F55",
    "muted": "#8A94A0",
    "grid": "#D7DADD",
    "wall": "#DDE0E2",
    "bg_trace": "#B8BDC1",
    "soft_fill": "#F3F5F8",
    "target_shade": "#EDF4F0",
    "accent_blue": "#4477AA",
}

METHOD_STYLE = {
    "sr_dcf": dict(color=PALETTE["sr_dcf"], ls="-", marker="o", ms=4.3, lw=1.45, mec="#FFFFFF", mew=0.4, label="SR-DCF"),
    "FullStack": dict(color=PALETTE["qfcas"], ls="-", marker="D", ms=4.5, lw=1.5, mec="#FFFFFF", mew=0.4, label="FullStack"),
    "qf": dict(color=PALETTE["qfcas"], ls="-", marker="D", ms=4.4, lw=1.45, mec="#FFFFFF", mew=0.4, label="QF-CAS"),
    "PCFARev": dict(color=PALETTE["pcfarev"], ls="--", marker="s", ms=4.0, lw=1.15, mec="#FFFFFF", mew=0.35, label="PCFARev"),
    "hetero_mrta": dict(color=PALETTE["hetero"], ls="-.", marker="^", ms=4.4, lw=1.15, mec=PALETTE["ink"], mew=0.55, label="HeteroMRTA"),
    "Hetero": dict(color=PALETTE["hetero"], ls="-.", marker="^", ms=4.4, lw=1.15, mec=PALETTE["ink"], mew=0.55, label="HeteroMRTA"),
    "ScreenedAStar": dict(color=PALETTE["screened_astar"], ls=":", marker="v", ms=4.2, lw=1.1, mec="#FFFFFF", mew=0.35, label="ScreenedA*"),
    "RollingMILP": dict(color=PALETTE["milp"], ls=(0, (5, 2.2)), marker="s", ms=4.1, lw=1.2, mfc="white", mec=PALETTE["milp"], mew=0.9, label="RollingMILP"),
    "IntentionGreedyStaged": dict(color=PALETTE["intention"], ls=(0, (4, 1.5, 1.2, 1.5)), marker="p", ms=4.4, lw=1.15, mec=PALETTE["ink"], mew=0.45, label="IntentionGreedy"),
    "Intention": dict(color=PALETTE["intention"], ls=(0, (4, 1.5, 1.2, 1.5)), marker="p", ms=4.4, lw=1.15, mec=PALETTE["ink"], mew=0.45, label="IntentionGreedy"),
    "p2p": dict(color=PALETTE["p2p"], ls=":", marker="h", ms=4.4, lw=1.2, mec=PALETTE["ink"], mew=0.55, label="Pure P2P"),
    "P2P": dict(color=PALETTE["p2p"], ls=":", marker="h", ms=4.4, lw=1.2, mec=PALETTE["ink"], mew=0.55, label="Pure P2P"),
    "eager": dict(color=PALETTE["eager"], ls="-.", marker="X", ms=4.5, lw=1.2, mec="#FFFFFF", mew=0.35, label="Eager-CAS"),
    "Eager": dict(color=PALETTE["eager"], ls="-.", marker="X", ms=4.5, lw=1.2, mec="#FFFFFF", mew=0.35, label="Eager-CAS"),
    "Static05": dict(color=PALETTE["static"], ls="--", marker="s", ms=4.0, lw=1.1, mec="#FFFFFF", mew=0.35, label="Static 0.5 s"),
    "Static15": dict(color="#9A9FA6", ls=":", marker="D", ms=4.0, lw=1.1, mec=PALETTE["ink"], mew=0.5, label="Static 1.5 s"),
    "oracle": dict(color=PALETTE["oracle"], ls=(0, (1.5, 1.5)), marker="+", ms=5.0, lw=1.1, mew=1.1, label="Oracle"),
    "NativeAuction": dict(color="#7A5230", ls=":", marker="o", ms=3.8, lw=1.0, label="NativeAuction"),
    "no_dag_feat": dict(color=PALETTE["accent_blue"], ls="--", marker="o", ms=4.0, lw=1.1, mfc="white", mec=PALETTE["accent_blue"], mew=0.9, label="w/o DAG-Feat"),
}

SEED_MARKERS = {730101: "o", 730202: "^", 730303: "s"}

def apply_ras_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": PALETTE["ink"],
        "axes.linewidth": 0.65,
        "axes.labelcolor": PALETTE["ink"],
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 0.9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })

def panel_label(ax, text, x=-0.10, y=1.06):
    ax.text(
        x, y, text, transform=ax.transAxes,
        fontsize=10.0, fontweight="bold", color=PALETTE["ink"],
        va="bottom", ha="left", clip_on=False,
    )

def save_ras_figure(fig, out_stem: Path, width_mm=DOUBLE_COL_MM, make_gray=True):
    """Save exact-width vector PDF + 300 dpi RGB PNG + optional grayscale preview."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_name(out_stem.name + "_preview.png")
    fig.savefig(pdf_path, format="pdf")
    # Render 300 dpi preview directly from PDF via pdftoppm so we audit the exact print PDF!
    tmp_prefix = out_stem.with_name(out_stem.name + "_ppm")
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(tmp_prefix)],
        check=True,
    )
    (tmp_prefix.with_suffix(".png")).replace(png_path)
    if make_gray:
        gray_path = out_stem.with_name(out_stem.name + "_gray.png")
        Image.open(png_path).convert("L").save(gray_path)
    plt.close(fig)
    return pdf_path, png_path
