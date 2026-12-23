"""
lake_paper.py — the lake-temperature numbers and figures used in the AAMAS paper
================================================================================

ncov_eval_lakes.py evaluates sensor placement on one random day, which is too thin
to quote. This script reuses its pieces and reports every lake number in the paper
as an average over query days:

1. Covariance fidelity, M = 25..500 input snapshots, 20 queries per M
   (Table 2, lake columns).
2. Sensor placement, 20 query days, budget B = 8: oracle mutual information of the
   sets Greedy-CMI picks from the oracle, G-NCovE and empirical covariances, and of
   the high-variance, degree, betweenness and random baselines (Section E6 and the
   appendix figure).
3. Figures in the shared house style (experiments/figstyle.py): the covariance
   heatmaps for one query and the mean placement curve.

    python lake_paper.py            # from experiments/LAKES, CPU is enough

Writes output_lakes/results/lake_paper_results.json and output_lakes/figures/paper/.
The model is trained on day-of-year windows drawn from the same 1981 to 2024 record
that the queries come from, so these numbers measure how well G-NCovE learns the
seasonal covariance of that record, not transfer to unseen years.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402
from ncov_eval_lakes import (  # noqa: E402
    frob_error, greedy_order, load_model, mi, query_covariances,
)
from ncov_lakes import set_seed  # noqa: E402

fs.use()

DATA = HERE / "output_lakes" / "data" / "processed_lakes.npz"
OUT = HERE / "output_lakes"
CKPT = OUT / "models" / "lake_gncove_K21_N3000_M100_W21.pt"
SEED = 42
M = 50
M_LIST = [25, 50, 100, 200, 500]
M_ORACLE = 1000
N_QUERIES = 20
BUDGET = 8
SCALE_MIN, SCALE_MAX = 0.5, 2.0


def random_scale(rng):
    return float(np.exp(rng.uniform(np.log(SCALE_MIN), np.log(SCALE_MAX))))


def mi_curve(order, Sig, K, w, vZ, B):
    return [0.0] + [mi(order[:b], Sig, K, w, vZ) for b in range(1, B + 1)]


def main():
    set_seed(SEED)
    device = torch.device("cpu")
    data = np.load(DATA, allow_pickle=True)
    cfg, model, adj = load_model(data, str(OUT), str(CKPT), device)
    X = data["X"].astype(np.float32)
    doy = data["doy"].astype(np.int16)
    w = data["weights"].astype(np.float64)
    w = w / w.sum()
    K = X.shape[1]
    A = np.array(data["A"], dtype=float)
    np.fill_diagonal(A, 0.0)
    G = nx.from_numpy_array((A > 0).astype(int))
    dates = data["dates"]
    print(f"K={K} lakes, {X.shape[0]} daily rows, {dates[0]} to {dates[-1]}, "
          f"{G.number_of_edges()} undirected edges")

    res = {"K": K, "rows": int(X.shape[0]), "first_date": str(dates[0]),
           "last_date": str(dates[-1]), "edges": G.number_of_edges(),
           "M": M, "M_oracle": M_ORACLE, "queries": N_QUERIES, "budget": BUDGET}

    # 1. Fidelity against the number of input snapshots.
    rng = np.random.default_rng(SEED + 202)
    sweep = {}
    for m in M_LIST:
        ep, ee = [], []
        for _ in range(N_QUERIES):
            c, s = int(rng.integers(1, 367)), random_scale(rng)
            co, cp, ce = query_covariances(X, doy, c, s, m, M_ORACLE, cfg, model, adj, device, rng)
            ep.append(frob_error(cp, co))
            ee.append(frob_error(ce, co))
        sweep[m] = dict(gncove_mean=float(np.mean(ep)), gncove_std=float(np.std(ep)),
                        emp_mean=float(np.mean(ee)), emp_std=float(np.std(ee)))
        print(f"M={m:4d} | G-NCovE {sweep[m]['gncove_mean']*100:6.2f}% "
              f"| Empirical {sweep[m]['emp_mean']*100:6.2f}%")
    res["fidelity_vs_M"] = sweep

    # 2. Placement over query days, all scored under the oracle covariance.
    rng = np.random.default_rng(SEED + 303)
    deg = sorted(range(K), key=lambda v: -G.degree(v))
    btw_c = nx.betweenness_centrality(G)
    btw = sorted(range(K), key=lambda v: -btw_c[v])
    names = ["Oracle", "G-NCovE", "Empirical", "High-variance", "Degree", "Betweenness", "Random"]
    curves = {n: [] for n in names}
    example = None
    for q in range(N_QUERIES):
        c = int(rng.integers(1, 367))
        co, cp, ce = query_covariances(X, doy, c, 1.0, M, M_ORACLE, cfg, model, adj, device, rng)
        vZ = float(w @ co @ w)
        orders = {
            "Oracle": greedy_order(K, co, w, BUDGET),
            "G-NCovE": greedy_order(K, cp, w, BUDGET),
            "Empirical": greedy_order(K, ce, w, BUDGET),
            # The high-variance baseline ranks lakes by their variance in the small
            # sample it is given, the same information G-NCovE receives.
            "High-variance": list(np.argsort(-np.diag(ce))[:BUDGET]),
            "Degree": deg[:BUDGET],
            "Betweenness": btw[:BUDGET],
        }
        for n, o in orders.items():
            curves[n].append(mi_curve(o, co, K, w, vZ, BUDGET))
        rr = np.random.default_rng(1000 + q)
        rnd = [mi_curve(list(rr.permutation(K)[:BUDGET]), co, K, w, vZ, BUDGET) for _ in range(100)]
        curves["Random"].append(list(np.mean(rnd, axis=0)))
        if example is None:
            example = (c, co, cp, ce)
    mean_curves = {n: np.mean(curves[n], axis=0) for n in names}
    atB = {n: float(mean_curves[n][BUDGET]) for n in names}
    per_q_ratio = np.array(curves["G-NCovE"])[:, BUDGET] / np.array(curves["Oracle"])[:, BUDGET]
    res["placement"] = {
        "mi_at_B_mean": atB,
        "frac_of_oracle_at_B": {n: atB[n] / atB["Oracle"] for n in names},
        "gncove_min_frac_over_queries": float(per_q_ratio.min()),
        "mean_curves": {n: [float(v) for v in mean_curves[n]] for n in names},
    }
    print(f"\nPlacement, mean oracle MI at B={BUDGET} over {N_QUERIES} days:")
    for n in names:
        print(f"  {n:<13} {atB[n]:.4f} nats  ({atB[n] / atB['Oracle'] * 100:5.1f}% of oracle)")
    print(f"  G-NCovE worst day: {per_q_ratio.min() * 100:.1f}% of oracle")

    (OUT / "results").mkdir(parents=True, exist_ok=True)
    with open(OUT / "results" / "lake_paper_results.json", "w") as f:
        json.dump(res, f, indent=2)

    # 3. Figures.
    fig_dir = OUT / "figures" / "paper"
    c, co, cp, ce = example
    vmax = max(np.abs(co).max(), np.abs(cp).max(), np.abs(ce).max())
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 2.45), gridspec_kw=dict(wspace=0.12))
    titles = ["Oracle (M=1000)", f"G-NCovE (M={M})", f"Empirical (M={M})"]
    for ax, mat, title in zip(axes, [co, cp, ce], titles):
        im = ax.imshow(mat, cmap="RdBu_r", norm=norm)
        ax.set_title(title, pad=3)
        ax.set_xlabel("Lake")
        ax.grid(False)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
    axes[0].set_ylabel("Lake")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    for ax, mat in zip(axes[1:], [cp, ce]):
        ax.text(0.97, 0.03, rf"$\|\cdot\|_F$ err. {frob_error(mat, co) * 100:.1f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=fs.EDGE, lw=0.6))
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
    cb.set_label("Covariance")
    fs.save(fig, fig_dir / "lake_cov_heatmaps.pdf")

    # Legend above the axes in two columns, as in the synthetic MI figure: inside the
    # axes it covered the baselines where they cross the greedy curves.
    fig, ax = plt.subplots(figsize=(fs.COL, fs.H_TALL))
    xs = np.arange(BUDGET + 1)
    style = {"Oracle": ("oracle", "Oracle"), "G-NCovE": ("gncove", "G-NCovE (ours)"),
             "Empirical": ("lyapunov", "Empirical"), "High-variance": ("highvar", None),
             "Betweenness": ("between", None), "Degree": ("degree", None), "Random": ("random", None)}
    for n, (key, lab) in style.items():
        kw = fs.line(key, label=lab) if lab else fs.line(key)
        if n == "Empirical":
            kw.update(color=fs.GREY, linestyle=(0, (4, 1.6)), marker="^")
        if n == "Random":
            kw.update(linestyle=(0, (1, 1.2)))
        ax.plot(xs, mean_curves[n], **kw)
    ax.set_xlabel(r"Sensor budget $B$")
    ax.set_ylabel("Oracle mutual info. (nats)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.set_xlim(0, BUDGET)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fs.save(fig, fig_dir / "lake_placement.pdf")


if __name__ == "__main__":
    main()
