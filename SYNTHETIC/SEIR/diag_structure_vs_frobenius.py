"""Why does the estimator with the lower Frobenius error place sensors worse?

Table 1 scores each covariance estimator by relative Frobenius error against the
oracle, and G-NCovE wins there for K >= 30. Experiment 3 scores the sensor sets
those same estimators choose, and G-NCovE loses at every budget, by a margin that
widens with K. Both cannot be measuring the same thing.

The greedy-CMI objective only ever reads conditional variances through Schur
complements, so it is invariant to any rescaling of the covariance and depends
only on its correlation structure. Frobenius error over the raw covariance is
dominated by the diagonal, which is large. An estimator can therefore drive the
reported error down by fitting variances while distorting the off-diagonal
structure that actually decides placements.

This script separates the two. For each estimator it reports the error Table 1
reports, then the same error on the correlation matrix, then on the off-diagonal
alone.

    python diag_structure_vs_frobenius.py --K 30 50
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from ncov import lyapunov_covariance, T_STAR, OUTPUT_DIR

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")


def corr(cov):
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    return cov / np.outer(d, d)


def rel_err(est, ref):
    # Flattened, so the same call works for the matrices and the diagonal vector.
    return np.linalg.norm((est - ref).ravel()) / np.linalg.norm(ref.ravel())


def offdiag(m):
    out = m.copy()
    np.fill_diagonal(out, 0.0)
    return out


def get_graph(K):
    import networkx as nx
    p_er = min(0.4, 10.0 / K)
    G = nx.erdos_renyi_graph(K, p=p_er, seed=42)
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(K, p=p_er)
    return nx.adjacency_matrix(G).toarray().astype(float)


def main(Ks):
    hdr = f"{'K':>4} {'estimator':<12} {'cov':>9} {'correlation':>13} {'off-diag':>10} {'diag':>9}"
    print(hdr)
    print("-" * len(hdr))

    for K in Ks:
        path = os.path.join(RESULTS_DIR, f"exp1_fidelity_K{K}_M50.pt")
        if not os.path.exists(path):
            print(f"  no cache for K={K} at {path}")
            continue
        data = torch.load(path, weights_only=False)
        oracle = data["cle_cov_large"]
        surr = data["surr_cov"]
        lyap = lyapunov_covariance(K, get_graph(K), t_star=T_STAR)

        c_o, c_s, c_l = corr(oracle), corr(surr), corr(lyap)
        do, ds, dl = np.diag(oracle), np.diag(surr), np.diag(lyap)

        for name, est, c_e, d_e in (("G-NCovE", surr, c_s, ds),
                                    ("Lyapunov", lyap, c_l, dl)):
            print(f"{K:>4} {name:<12} "
                  f"{rel_err(est, oracle)*100:>8.2f}% "
                  f"{rel_err(c_e, c_o)*100:>12.2f}% "
                  f"{rel_err(offdiag(c_e), offdiag(c_o))*100:>9.2f}% "
                  f"{rel_err(d_e, do)*100:>8.2f}%")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[30, 50])
    main(ap.parse_args().K)
