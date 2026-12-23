"""Table 12 (Appendix L): sensors chosen from simulated trajectories instead of the Lyapunov covariance.

Two methods choose the sensors from simulated CLE trajectories, with no model covariance:

Sample    Greedy-CMI on the sample covariance of M simulated CLE trajectories, M in {50, 200,
          1000, 10000}: greedy selection on the sample covariance of simulated trajectories.
GreedyMI  the algorithm of Mishra et al. (AAAI 2026, Algorithms 1 and 2): greedily add the node
          that minimizes the plug-in (empirical) conditional entropy H(Z | X_A) computed from T
          sampled trajectories. Their node states are binary (infected or not). Our states are
          continuous, so each X_i is discretized into b levels at its quantiles on the selection
          sample (b = 2 splits at the median), and Z into q quantile bins.

Every set is scored exactly like Table 2 and Table 10 (validation_cle.py, same seeds): the share
of Var(Z) left unexplained by the best linear predictor of Z from the sensors, fitted on 10,000
CLE trajectories and scored on 10,000 independent ones (nmse_refit). Each set is also scored by
its mutual information under the Lyapunov covariance (the Table 1 score) and under the
covariance of the 10,000 test trajectories. The selection trajectories have their own seeds,
independent of both scoring batches. The paper's methods are recomputed on the same
trajectories, so every number in the output is comparable within a network. In the JSON, "n1"
holds the Sample runs and "n2" the GreedyMI runs.

    python rebuttal_baselines.py      # from experiments/, writes outputs_table/rebuttal_baselines.json

Needs a GPU for the CLE simulations (about 40,000 trajectories per network).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import validation_cle as vc  # noqa: E402  (the paper's own scoring code and seeds)
from greedy_rank1 import greedy_rank1  # noqa: E402

OUT = HERE / "outputs_table"
BMAX = max(vc.BUDGETS)
POOL_SEEDS = (9000, 9001)          # two batches of 10,000 selection trajectories per network
N1_PLAN = {50: 20, 200: 20, 1000: 10, 10_000: 2}           # M -> number of disjoint draws
N2_PLAN = [  # (T, b, q, draws)
    (1_000, 2, 10, 10), (10_000, 2, 10, 2), (10_000, 2, 20, 2),
    (1_000, 4, 10, 10), (10_000, 4, 10, 2),
]


# ── GreedyMI (Mishra et al.) with discretized states ────────────────────────
def _entropy(codes):
    _, c = np.unique(codes, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def discretize(Xs, Zs, b, q):
    """Node levels 0..b-1 at each node's quantiles, Z bins 0..q-1 at Z's quantiles."""
    qs = np.linspace(0, 1, b + 1)[1:-1]
    L = np.empty(Xs.shape, dtype=np.int64)
    for v in range(Xs.shape[1]):
        L[:, v] = np.searchsorted(np.quantile(Xs[:, v], qs), Xs[:, v], side="right")
    zb = np.searchsorted(np.quantile(Zs, np.linspace(0, 1, q + 1)[1:-1]), Zs, side="right")
    return L, zb.astype(np.int64)


def greedy_mi_plugin(Xs, w, B, b, q):
    """Mishra et al. Algorithm 1 with Algorithm 2's plug-in conditional entropy:
    A <- A + argmin_v H_D(Z | X_{A+v}), with H(Z|X) = H(X, Z) - H(X)."""
    L, zb = discretize(Xs, Xs @ w, b, q)
    K = Xs.shape[1]
    key = np.zeros(len(Xs), dtype=np.int64)
    A, Hs = [], []
    for _ in range(B):
        best, best_h = None, np.inf
        for v in range(K):
            if v in A:
                continue
            kv = key * b + L[:, v]
            h = _entropy(kv * q + zb) - _entropy(kv)
            if h < best_h - 1e-12:
                best, best_h = v, h
        A.append(best)
        Hs.append(best_h)
        key = key * b + L[:, best]
    return A, Hs


# ── scoring ─────────────────────────────────────────────────────────────────
def score(A, w, S, ref, Xfit, X):
    return {"nmse_refit": vc.nmse_refit(A, w, Xfit, X), "mi_lyap": vc.mi(A, S, w),
            "mi_cle": vc.mi(A, ref, w)}


def summarize(rows):
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
    return out


def network_block(name, G, K, N_i, F, seed_p, mu, S, seed, paper):
    t0 = time.time()
    w = N_i / N_i.sum()
    X = vc.cle_test(K, N_i, F, seed_p, seed)              # the paper's test batch
    Xfit = vc.cle_test(K, N_i, F, seed_p, seed + 5000)    # the paper's fitting batch
    pool = np.concatenate([vc.cle_test(K, N_i, F, seed_p, seed + s) for s in POOL_SEEDS])
    ref = np.cov(X, rowvar=False)
    res = {"K": K, "paper_methods": {}, "n1": {}, "n2": {}, "check": {}}

    # the paper's methods, rescored on these trajectories (same RNG order as validation_cle.py)
    rng = np.random.default_rng(seed)
    for B in vc.BUDGETS:
        sets = vc.method_sets(G, S, w, N_i, B)
        res["paper_methods"][B] = {m: {**score(A, w, S, ref, Xfit, X), "set": [int(a) for a in A]}
                                   for m, A in sets.items()}
        rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
        res["paper_methods"][B]["random"] = summarize([score(A, w, S, ref, Xfit, X) for A in rs])
        if paper is not None:
            res["check"][B] = {"paper_greedy_nmse_refit": paper["nmse_refit"][str(B)]["greedy"],
                               "rerun_greedy_nmse_refit": res["paper_methods"][B]["greedy"]["nmse_refit"]}

    # N1: Greedy-CMI on the sample covariance of M selection trajectories
    prng = np.random.default_rng(seed + 777)
    for M, draws in N1_PLAN.items():
        perm = prng.permutation(len(pool))
        per = {B: [] for B in vc.BUDGETS}
        sets = []
        for d in range(draws):
            idx = perm[d * M:(d + 1) * M]
            order = greedy_rank1(np.cov(pool[idx], rowvar=False), w, BMAX)
            sets.append([int(a) for a in order])
            for B in vc.BUDGETS:
                per[B].append(score(order[:B], w, S, ref, Xfit, X))
        res["n1"][M] = {B: summarize(per[B]) for B in vc.BUDGETS}
        res["n1"][M]["sets"] = sets
        print(f"  {name} N1 M={M}: " + ", ".join(
            f"B={B} nmse {res['n1'][M][B]['nmse_refit']['mean']:.3f}" for B in vc.BUDGETS), flush=True)

    # N2: GreedyMI with the plug-in conditional entropy on discretized states
    for T, b, q, draws in N2_PLAN:
        perm = prng.permutation(len(pool))
        per = {B: [] for B in vc.BUDGETS}
        sets = []
        for d in range(draws):
            idx = perm[d * T:(d + 1) * T]
            order, _ = greedy_mi_plugin(pool[idx], w, BMAX, b, q)
            sets.append([int(a) for a in order])
            for B in vc.BUDGETS:
                per[B].append(score(order[:B], w, S, ref, Xfit, X))
        tag = f"T{T}_b{b}_q{q}"
        res["n2"][tag] = {B: summarize(per[B]) for B in vc.BUDGETS}
        res["n2"][tag]["sets"] = sets
        print(f"  {name} N2 {tag}: " + ", ".join(
            f"B={B} nmse {res['n2'][tag][B]['nmse_refit']['mean']:.3f}" for B in vc.BUDGETS), flush=True)

    g = {B: res["paper_methods"][B]["greedy"]["nmse_refit"] for B in vc.BUDGETS}
    print(f"{name}: Greedy-CMI (Lyapunov) nmse {g}, {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    paper_path = OUT / "validation_cle.json"
    paper = json.load(open(paper_path)) if paper_path.exists() else {}
    res = {"plan": {"n1": N1_PLAN, "n2": N2_PLAN, "pool_seeds": POOL_SEEDS}}
    res["SIR synthetic"] = network_block("SIR synthetic", *vc.synthetic_network(), seed=100,
                                         paper=paper.get("SIR synthetic"))
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            res[name] = network_block(name, *vc.real_network(st.upper(), src),
                                      seed=200 + 10 * i + j, paper=paper.get(name))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "rebuttal_baselines.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT / "rebuttal_baselines.json")


if __name__ == "__main__":
    main()
