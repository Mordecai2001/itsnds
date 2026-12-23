"""
fig_systems.py: Figure 3 of the paper, placement beyond the synthetic network
=============================================================================

Three panels of mutual information against the budget, in the style of Figure 2:
  (left)   SIR on the Texas county network with Facebook flux (E2),
           from EPIDEMIC/outputs_real/placement_facebook_tx.json,
  (middle) the Lotka-Volterra metapopulation (E3),
           from SYNTHETIC/LV/outputs_lv/paper/lv_placement.json,
  (right)  the lakes on held-out years (E4), mean over 50 query days,
           from LAKES/heldout/results/heldout_results.json.
Every curve is read from the JSON files the paper's tables use, so nothing is recomputed.

    python fig_systems.py      # from experiments/, writes outputs_fig/fig_systems.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

import figstyle as fs

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_fig" / "fig_systems.pdf"


def load(rel):
    with open(HERE / rel) as f:
        return json.load(f)


def placement_panel(ax, d, title, tick):
    B = np.array(d["budgets"])
    mi = {k: np.array(v) for k, v in d["mi"].items()}
    ax.fill_between(B, mi["rm"] - mi["rs"], mi["rm"] + mi["rs"], color=fs.color("random"), alpha=0.16, lw=0, zorder=1)
    ax.plot(B, mi["d"], **fs.line("highvar", markevery=2))
    ax.plot(B, mi["bet"], **fs.line("between", markevery=2))
    ax.plot(B, mi["deg"], **fs.line("degree", markevery=2))
    ax.plot(B, mi["pop"], **fs.line("popw", markevery=2))
    ax.plot(B, mi["rm"], **fs.line("random", label=r"Random (mean$\pm$std)"))
    ax.plot(B, mi["g"], **fs.line("greedy", markevery=2))
    ax.set_title(title)
    ax.set_xlim(B[0], B[-1])
    ax.set_ylim(0, max(mi["g"]) * 1.06)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick))


def lake_panel(ax, curves, title):
    B = np.arange(len(curves["oracle"]))
    ax.plot(B, curves["high_variance"], **fs.line("highvar"))
    ax.plot(B, curves["betweenness"], **fs.line("between"))
    ax.plot(B, curves["degree"], **fs.line("degree"))
    ax.plot(B, curves["random"], **fs.line("random", label=r"Random (mean$\pm$std)"))
    ax.plot(B, curves["oracle"], **fs.line("oracle", label="Greedy-CMI on the reference covariance",
                                            linestyle=(0, (4, 1.6)), marker=None, linewidth=1.6))
    ax.plot(B, curves["empirical"], **fs.line("greedy"))
    ax.set_title(title)
    ax.set_xlim(0, B[-1])
    ax.set_ylim(0, max(curves["oracle"]) * 1.06)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))


def main():
    fs.use()
    tx = load("EPIDEMIC/outputs_real/placement_facebook_tx.json")
    lv = load("SYNTHETIC/LV/outputs_lv/paper/lv_placement.json")
    lakes = load("LAKES/heldout/results/heldout_results.json")["placement"]["mean_curves"]

    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.15), gridspec_kw=dict(wspace=0.26))
    placement_panel(axes[0], tx, "SIR, Texas (Facebook)", 5)
    placement_panel(axes[1], lv, "Lotka-Volterra", 3)
    lake_panel(axes[2], lakes, "Lakes, held-out years")
    axes[0].set_ylabel(r"$I(\mathbf{X}_A;\,Z)$ (nats)")
    for ax in axes:
        ax.set_xlabel(r"Budget $B$")

    # One legend for all three panels: every series of the left panel, plus the reference line.
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index("Greedy-CMI (ours)")] + [i for i, s in enumerate(l) if s != "Greedy-CMI (ours)"]
    h2, l2 = axes[2].get_legend_handles_labels()
    ref = l2.index("Greedy-CMI on the reference covariance")
    handles = [h[i] for i in order] + [h2[ref]]
    labels = [l[i] for i in order] + [l2[ref]]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.84), ncol=4, frameon=False,
               handlelength=1.6, columnspacing=0.9, handletextpad=0.35)
    fig.subplots_adjust(top=0.76)
    fs.save(fig, OUT)


if __name__ == "__main__":
    main()
