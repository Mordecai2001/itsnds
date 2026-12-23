"""
lake_heldout_figs.py — the held-out lake placement figure for the AAMAS appendix
================================================================================

Reads results/heldout_results.json (written by lake_heldout_eval.py) and draws the mean
mutual information of each placement over the held-out query days, scored under the
held-out reference covariance, in the shared house style (experiments/figstyle.py).

    python lake_heldout_figs.py      # writes results/lake_heldout_placement.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import figstyle as fs  # noqa: E402

fs.use()


def main():
    res = json.loads((HERE / "results" / "heldout_results.json").read_text())
    c = res["placement"]["mean_curves"]
    B = res["placement"]["budget"]
    xs = np.arange(B + 1)

    fig, ax = plt.subplots(figsize=(fs.COL, fs.H_TALL))
    # Greedy-CMI on four covariances, then the four covariance-free baselines.
    ax.plot(xs, c["oracle"], **fs.line("oracle", label="Greedy-CMI, reference"))
    ax.plot(xs, c["empirical"], **fs.line("greedy", label="Greedy-CMI, 50-day sample"))
    ax.plot(xs, c["gncove"], **fs.line("lyapunov", label="Greedy-CMI, G-NCovE"))
    clim = fs.line("lyapunov", label="Greedy-CMI, climatology", color=fs.GREY)
    clim["marker"] = "s"  # fs.line's own `marker` argument is an on/off switch
    ax.plot(xs, c["climatology"], **clim)
    ax.plot(xs, c["betweenness"], **fs.line("between"))
    ax.plot(xs, c["degree"], **fs.line("degree"))
    ax.plot(xs, c["random"], **fs.line("random", linestyle=(0, (1, 1.2))))
    ax.plot(xs, c["high_variance"], **fs.line("highvar"))
    ax.set_xlabel(r"Sensor budget $B$")
    ax.set_ylabel("Mutual info. under reference (nats)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.set_xlim(0, B)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fs.save(fig, HERE / "results" / "lake_heldout_placement.pdf")


if __name__ == "__main__":
    main()
