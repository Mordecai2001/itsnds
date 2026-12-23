"""
greedy_rank1.py: GREEDY-CMI with the O(K^2)-per-iteration update of Section 5
==============================================================================

This is Algorithm 1 of the paper with unit costs (c_v = 1 for every node), which is the setting
of all our experiments: the budget B is then the number of sensors. The cost-benefit rule of
Algorithm 1 for general costs is not implemented here.

Let P be the posterior covariance of all nodes given the current set A (P = Sigma when A is
empty). Adding node v lowers the posterior variance of Z = w^T X by (P w)_v^2 / P_vv, so one
matrix-vector product scores every candidate. After the best node v* is chosen, the rank-one
update P <- P - P[:, v*] P[v*, :] / P[v*, v*] gives the posterior covariance given A + {v*}.
Each iteration therefore costs O(K^2), with no matrix inversion. With unit costs, maximizing the
variance reduction is the same as maximizing the gain in I(X_A; Z) (Proposition 6.1).

As in Algorithm 1, the loop stops early when no unchosen node has a posterior variance P_vv above
a small threshold (relative to the largest prior variance): such nodes are already determined by
the chosen ones and add no information, so fewer than B nodes may be returned.

Ties are broken towards the lowest node index, as in the per-candidate Schur-complement loops
that this replaces.
"""
from __future__ import annotations

import numpy as np


def greedy_rank1(Sig, w, B, return_variances=False):
    """Return the order in which GREEDY-CMI (unit costs) adds nodes, for budget B.

    The order has at most B nodes. It is shorter only when every remaining node has (numerically)
    zero posterior variance. With return_variances=True, also return Var(Z | X_A) after each
    addition."""
    P = np.array(Sig, dtype=np.float64, copy=True)
    w = np.asarray(w, dtype=np.float64)
    K = P.shape[0]
    tol = 1e-14 * max(1.0, float(np.abs(np.diag(P)).max()))
    chosen = np.zeros(K, dtype=bool)
    order, post = [], []
    for _ in range(min(B, K)):
        Pw = P @ w
        d = np.diag(P).copy()
        ok = (~chosen) & (d > tol)
        if not ok.any():
            # Algorithm 1 stops here: every remaining node is determined by the chosen ones
            break
        score = np.full(K, -np.inf)
        score[ok] = Pw[ok] ** 2 / d[ok]
        v = int(np.argmax(score))
        order.append(v)
        chosen[v] = True
        P = P - np.outer(P[:, v], P[v, :]) / P[v, v]
        P = 0.5 * (P + P.T)
        post.append(max(float(w @ P @ w), 0.0))
    return (order, post) if return_variances else order
