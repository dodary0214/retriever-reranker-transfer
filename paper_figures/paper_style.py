"""Shared figure style for the manuscript figures (Figs. 2-4; Fig. 1 is TikZ with the same palette and font).

Usage in a plotting script:
    import paper_style as ps
    ps.setup()
    fig, axes = ps.figure(width="full", height_mm=60, ncols=2, width_ratios=[1, 1.6])
    ...
    ps.panel_label(axes[0], "a")
    ps.save(fig, "figures/Fig2.pdf")

All sizes are final print sizes; figures are included in LaTeX without scaling
(width=\\textwidth for "full", width=0.7\\textwidth for "single").
"""
from __future__ import annotations

import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# --------------------------------------------------------------------------- sizes
PT_PER_IN = 72.27                      # TeX points
TEXTWIDTH_PT = 372.0                   # sn-jnl \textwidth
WIDTH_IN = {"full": TEXTWIDTH_PT / PT_PER_IN, "single": 0.7 * TEXTWIDTH_PT / PT_PER_IN}
MM = 1 / 25.4

# --------------------------------------------------------------------------- palette
# Semantic colours used in every figure (Fig. 1 uses the same hex values).
POINTWISE = "#0072B2"     # pointwise rerankers; also k = 0 (pointwise-only set)
LISTWISE = "#D55E00"      # listwise rerankers (Fig. 1)
K_COLORS = {0: "#0072B2",  # k = number of listwise models in a four-model set
            1: "#8E5BA6",  # midway between pointwise blue and listwise vermillion
            2: "#D55E00"}
K_MARKERS = {0: "o", 1: "s", 2: "D"}
MODEL_COLORS = {"RankZephyr-7B": "#D55E00", "FIRST-7B": "#E69F00"}
MODEL_MARKERS = {"RankZephyr-7B": "s", "FIRST-7B": "D"}
INK = "#1F1F1F"           # text, axes
MID = "#6B6B6B"           # secondary text, reference lines
LIGHT = "#BDBDBD"         # individual-set points, minor elements
GRID = "#E6E6E6"
JACCARD = "#9E9E9E"       # Fig. 2(a) Jaccard marker
RELSET = "#1F1F1F"        # Fig. 2(a) relevant-set-identical marker

# --------------------------------------------------------------------------- fonts
# Final print sizes (figures are included without scaling). Minimum 8 pt.
FONT_SIZE = 8.0           # tick labels, value labels, notes; minimum size anywhere in a figure
TICK_SIZE = 8.0
LABEL_SIZE = 8.5          # axis titles
LEGEND_SIZE = 8.5
PANEL_SIZE = 9.0          # panel labels "(a)" and the short panel titles next to them


def _register_font() -> str:
    """Register the bundled Liberation Sans TTFs (fonts/ next to this file; SIL OFL).

    TrueType is used because matplotlib embeds it cleanly as Type 42; Fig. 1 (TikZ) uses the same files.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, "fonts", "LiberationSans-*.ttf")))
    for f in files:
        font_manager.fontManager.addfont(f)
    if files:
        return "Liberation Sans"
    raise FileNotFoundError("fonts/LiberationSans-*.ttf not found next to paper_style.py")


def setup() -> str:
    family = _register_font()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": family, "mathtext.sf": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.0,
        "errorbar.capsize": 2.0,
        "legend.frameon": False,
        "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600,
    })
    return family


def figure(width: str = "full", height_mm: float = 60, ncols: int = 1, nrows: int = 1,
           width_ratios=None, wspace: float = 0.35):
    w = WIDTH_IN[width]
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, height_mm * MM),
                             gridspec_kw={"width_ratios": width_ratios, "wspace": wspace}
                             if ncols > 1 else None)
    return fig, axes


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.04, title: str | None = None):
    """'(a)' in bold at the top-left of the axes; optional short panel title after it."""
    txt = f"({letter})"
    ax.text(x, y, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=PANEL_SIZE, fontweight="bold", color=INK)
    if title:
        ax.text(x + 0.015, y, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=PANEL_SIZE, color=INK)


def errorbar(ax, x, y, lo, hi, color, marker="o", filled=True, ms=4.2, zorder=3, **kw):
    """Point estimate with an asymmetric 95% CI given as interval bounds (not offsets)."""
    import numpy as np
    x, y, lo, hi = map(np.atleast_1d, (x, y, lo, hi))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=marker, color=color, ecolor=color,
                elinewidth=0.9, capsize=2.0, ms=ms,
                mfc=color if filled else "white", mec=color, mew=0.9, zorder=zorder,
                clip_on=False, **kw)


def ref_line(ax, y, label=None, xmin=0, xmax=1, label_x=1.0, color=MID, ls=(0, (3, 2)), ha="right", below=False):
    """Horizontal reference line with an optional label just above (or below) the line."""
    ax.axhline(y, xmin=xmin, xmax=xmax, color=color, ls=ls, lw=0.8, zorder=1)
    if label:
        ax.annotate(label, xy=(label_x, y), xycoords=("axes fraction", "data"),
                    xytext=(0, -1.5 if below else 1.5), textcoords="offset points",
                    ha=ha, va="top" if below else "bottom", fontsize=FONT_SIZE, color=color)


def save(fig, path: str):
    fig.savefig(path, bbox_inches=None, pad_inches=0)   # exact figure size, no cropping
    plt.close(fig)
