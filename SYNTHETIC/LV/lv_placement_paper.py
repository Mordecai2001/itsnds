"""
lv_placement_paper.py — Greedy-CMI on the Lotka-Volterra NDS, for the AAMAS paper
===============================================================================

Reruns the placement sweep of synthetic_lv.py (K = 30 Erdos-Renyi patches, predator
covariance from 3000 simulated trajectories, budgets 1 to 15) and draws it in the
shared house style (experiments/figstyle.py) instead of synthetic_lv.py's own.

    python lv_placement_paper.py      # from experiments/SYNTHETIC/LV

Writes outputs_lv/paper/lv_placement.pdf and outputs_lv/paper/lv_placement.json.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
os.chdir(HERE)
import synthetic_lv as s  # noqa: E402
import figstyle as fs  # noqa: E402

fs.use()  # after the import, which installs synthetic_lv's own rcParams

OUT = HERE / "outputs_lv" / "paper"


def main():
    np.random.seed(0)
    G, K, N_i, A = s.build(K=30, seed=0)
    w = N_i / N_i.sum()
    Y, _, _ = s.simulate_lv(3000, K, A, t_star=s.T_STAR)
    Sig = s.empirical_cov(Y)
    ev = np.linalg.eigvalsh(Sig)
    if ev.min() < 1e-12:
        Sig += (1e-12 - ev.min()) * np.eye(K)
    Bs = list(range(1, K // 2 + 1))
    with contextlib.redirect_stdout(io.StringIO()):
        mi = s.sweep_mi(G, K, N_i, Sig, w, Bs)
        cv = s.sweep_mmse(G, K, N_i, Sig, w, Bs)

    # Population-Weighted: the B patches with the largest weights N_i.
    vZ = float(w @ Sig @ w)
    big = [int(v) for v in np.argsort(-N_i)]
    mi["pop"] = np.array([s.mi(set(big[:B]), Sig, K, w, vZ) for B in Bs])
    cv["pop"] = np.array([1.0] + [s.schur_var(set(big[:B]), Sig, K, w) / vZ for B in Bs])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "lv_placement.json", "w") as f:
        json.dump({"K": K, "budgets": Bs,
                   "mi": {k: [float(x) for x in v] for k, v in mi.items()},
                   "var_ratio": {k: [float(x) for x in v] for k, v in cv.items()}}, f, indent=2)
    b = Bs.index(15)
    best_mi = max(mi[k][b] for k in ("d", "deg", "bet", "rm"))
    best_cv = min(cv[k][b + 1] for k in ("d", "deg", "bet", "r"))
    print(f"B=15: greedy MI {mi['g'][b]:.3f} vs best baseline {best_mi:.3f} "
          f"({mi['g'][b] / best_mi:.2f}x); var ratio {cv['g'][b + 1]:.3f} vs {best_cv:.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.FULL, fs.H_WIDE), gridspec_kw=dict(wspace=0.26))
    series = [("g", "greedy"), ("d", "highvar"), ("bet", "between"), ("deg", "degree")]
    for key, sty in series:
        a1.plot(Bs, mi[key], **fs.line(sty))
    a1.plot(Bs, mi["rm"], **fs.line("random", label="Random (mean$\\pm$std)"))
    a1.fill_between(Bs, mi["rm"] - mi["rs"], mi["rm"] + mi["rs"], color=fs.GREY, alpha=0.18, lw=0)
    a1.set_xlabel(r"Sensor budget $B$")
    a1.set_ylabel(r"$I(\mathbf{X}_A; Z \mid t^*)$ (nats)")
    Bs0 = [0] + Bs
    for key, sty in series:
        a2.plot(Bs0, cv[key], **fs.line(sty))
    a2.plot(Bs0, cv["r"], **fs.line("random", label="Random (mean)"))
    a2.set_xlabel(r"Sensor budget $B$")
    a2.set_ylabel(r"$\mathrm{Var}(Z \mid \mathbf{X}_A) / \mathrm{Var}(Z)$")
    a2.set_ylim(bottom=0)
    for ax in (a1, a2):
        ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.895), ncol=5, frameon=False)
    fs.save(fig, OUT / "lv_placement.pdf")


if __name__ == "__main__":
    main()
