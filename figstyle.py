"""One house style for every figure in the AAMAS paper.

Before this module the plots came from three unrelated scripts with three unrelated
looks: SciencePlots serif at 9pt in the synthetic figures, DejaVu Sans with bold
titles at 14pt in the G-NCovE evaluation, and something else again in the appendix.
Placed side by side in a two-column paper they read as figures borrowed from three
different papers.

The fix has two halves. Colours, weights and fonts come from the constants below, so
every series keeps its identity across the whole paper. Sizes are quoted in final
printed inches: a figure declared ``figsize=(COL, ...)`` is included at
``width=\\columnwidth`` with no scaling, so a 8pt tick label prints at 8pt next to
9pt body text. Scaling a 6.5in figure down to a 3.34in column is what made the old
text microscopic, and it is why two figures drawn at different native widths came out
at different text sizes on the same page.

Usage::

    import figstyle as fs
    fs.use()
    fig, ax = plt.subplots(figsize=(fs.COL, fs.COL * 0.72))
    ax.plot(x, y, **fs.line("greedy"))
    fs.save(fig, "outputs/fig3_mi_budget.pdf")
"""
from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

# ── Printed geometry, in inches ───────────────────────────────────────────────
# AAMAS sigconf: \columnwidth = 241.147pt, \textwidth = 506.295pt, at 72.27pt/in.
COL = 3.336        # one column, include at width=\columnwidth
FULL = 7.006       # both columns, include at width=\textwidth inside figure*
# Heights worth reusing so stacked floats line up down the page.
H_WIDE = 2.30      # a single plot panel under a COL-wide figure
H_TALL = 2.60      # same, when the legend sits inside and needs headroom
H_SQ = 2.95        # network / schematic panels that want near-square axes

# ── Palette ───────────────────────────────────────────────────────────────────
# Okabe-Ito, which stays distinguishable under the common colour-vision
# deficiencies and separates by lightness when printed in grey. Our method is the
# only near-black blue in the set, so it reads as the dominant line without needing
# a caption to say so.
OURS = "#12356B"       # deep navy   - Greedy-CMI, G-NCovE
ORACLE = "#111111"     # near black  - oracle / ground truth
VERM = "#D55E00"       # vermillion  - Lyapunov ODE
PURPLE = "#CC79A7"     # red purple  - high-variance
GREEN = "#009E73"      # bluish green- betweenness
ORANGE = "#E69F00"     # orange      - degree centrality
SKY = "#56B4E9"        # sky blue    - population-weighted
GREY = "#8C8C8C"       # grey        - random

# Compartment colours for the SIR trajectory panels.
S_COLOR = "#0072B2"
I_COLOR = "#D55E00"
R_COLOR = "#009E73"

# Sequential maps. One for magnitudes on a heatmap, one for the network nodes.
CMAP_SEQ = "viridis"
CMAP_NET = "Blues"
CMAP_ERR = "magma_r"

GRID = "#CFCFCF"
EDGE = "#BFBFBF"

# ── Series identities ─────────────────────────────────────────────────────────
# colour, dash, marker, and whether this is the line the reader should follow.
# The dash and marker carry the distinction when the paper is printed in grey.
_SERIES = {
    "greedy":   dict(label="Greedy-CMI (ours)",  color=OURS,   ls="-",             marker="o", lead=True),
    "gncove":   dict(label="G-NCovE (ours)",     color=OURS,   ls="-",             marker="s", lead=True),
    "oracle":   dict(label="Oracle CLE",         color=ORACLE, ls="-",             marker="o", lead=False),
    "true":     dict(label="True CLE",           color=ORACLE, ls="-",             marker="o", lead=False),
    "lyapunov": dict(label="Lyapunov ODE",       color=VERM,   ls=(0, (5, 1.6)),   marker="^", lead=False),
    "highvar":  dict(label="High-variance",      color=PURPLE, ls=(0, (4, 1.4, 1, 1.4)), marker="D", lead=False),
    "between":  dict(label="Betweenness",        color=GREEN,  ls=(0, (3.2, 1.4)), marker="v", lead=False),
    "degree":   dict(label="Degree centrality",  color=ORANGE, ls=(0, (1.6, 1.2)), marker="P", lead=False),
    "popw":     dict(label="Population-weighted", color=SKY,   ls=(0, (6, 1.4, 1, 1.4)), marker="X", lead=False),
    "random":   dict(label="Random",             color=GREY,   ls="-",             marker=None, lead=False),
    "sample":   dict(label="Sample covariance",  color=PURPLE, ls=(0, (4, 1.4, 1, 1.4)), marker="D", lead=False),
}

LW_LEAD = 2.7      # the line the reader should follow
LW_BASE = 1.7      # every other line
MS_LEAD = 5.2
MS_BASE = 4.2


def line(name: str, *, marker: bool = True, label: str | None = None, **over):
    """Keyword arguments for ``ax.plot`` that give ``name`` its house identity."""
    spec = _SERIES[name]
    lead = spec["lead"]
    kw = dict(
        color=spec["color"],
        linestyle=spec["ls"],
        linewidth=LW_LEAD if lead else LW_BASE,
        label=spec["label"] if label is None else label,
        zorder=6 if lead else 4,
        solid_capstyle="round",
    )
    if marker and spec["marker"] is not None:
        kw.update(
            marker=spec["marker"],
            markersize=MS_LEAD if lead else MS_BASE,
            markeredgecolor="white",
            markeredgewidth=0.7,
            markevery=1,
        )
    kw.update(over)
    return kw


def color(name: str) -> str:
    return _SERIES[name]["color"]


def use():
    """Install the house rcParams. Call once, before any figure is created."""
    mpl.rcParams.update({
        # Type 42 keeps the text as embedded TrueType instead of the Type 3 bitmaps
        # matplotlib emits by default, which ACM and arXiv both reject.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",

        # Sizes are printed points, because figures go on the page unscaled.
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 4.0,
        "axes.labelpad": 2.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "legend.title_fontsize": 8.0,
        "figure.titlesize": 10.0,
        "figure.titleweight": "bold",

        "lines.linewidth": LW_BASE,
        "lines.markersize": MS_BASE,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",

        "axes.linewidth": 0.9,
        "axes.edgecolor": "#4D4D4D",
        "axes.labelcolor": "#111111",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=[OURS, VERM, GREEN, ORANGE, PURPLE, SKY, GREY]),

        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,

        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        "xtick.labelcolor": "#111111",
        "ytick.labelcolor": "#111111",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": EDGE,
        "legend.fancybox": False,
        "legend.borderpad": 0.42,
        "legend.labelspacing": 0.34,
        "legend.handlelength": 1.9,
        "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.1,
        "legend.borderaxespad": 0.4,

        "figure.dpi": 200,
        "figure.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
        "savefig.transparent": False,
    })


def legend(ax, *, loc="best", ncol=1, **kw):
    """A legend with the house frame. Thin grey box, no drop shadow, no rounding."""
    leg = ax.legend(loc=loc, ncol=ncol, **kw)
    if leg is not None:
        leg.get_frame().set_linewidth(0.7)
        leg.get_frame().set_edgecolor(EDGE)
    return leg


def legend_below(fig, handles, labels, *, ncol=3, y=0.0, **kw):
    """A single legend under the whole figure, for multi-panel floats."""
    leg = fig.legend(handles, labels, loc="lower center", ncol=ncol,
                     bbox_to_anchor=(0.5, y), frameon=False, **kw)
    return leg


def save(fig, path, *, close=True):
    """Write the figure and report it, creating the parent directory if needed."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    if close:
        plt.close(fig)
    print(f"  {p}")
    return p
