"""Table 17 (Appendix S): a sensor set chosen for one horizon, used at other horizons.

The paper chooses each set for one horizon t* = 30 days. Here every set is chosen at t* = 30
and then read at t in {20, 25, 30, 35, 40}, with the estimator refitted at each t but the
sensors kept. It is compared with
  - greedy_rechosen: Greedy-CMI run again on the Lyapunov covariance of each t (an oracle that
    knows the horizon in advance),
  - greedy_multi: one set chosen for all five horizons at once by the multi-horizon objective of
    Appendix S, a greedy that adds the node with the largest summed normalized variance
    reduction, sum_t (P_t w)_v^2 / (P_t)_vv / Var(Z_t),
  - the paper's baselines, all chosen at t* = 30 (Krause, High-Variance, Degree, Betweenness,
    Population-Weighted) and Random.
Scoring at each t is the Table 2 metric on CLE trajectories simulated to time t: a linear
predictor of Z(t) fitted on 10,000 trajectories, scored on 10,000 independent ones. Known seed
and parameters, as in the paper.

    python rebuttal_horizons.py    # from experiments/, writes outputs_table/rebuttal_horizons.json
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import validation_cle as vc  # noqa: E402
from greedy_rank1 import greedy_rank1  # noqa: E402

OUT = HERE / "outputs_table"
HORIZONS = (20.0, 25.0, 30.0, 35.0, 40.0)
N_RUN, BATCH = 10_000, 2_500


def greedy_multi(Ss, w, B):
    """Greedy on sum_t R^2_t(A): each P_t is the posterior covariance at horizon t given A."""
    Ps = [np.array(S, dtype=np.float64, copy=True) for S in Ss]
    vz = [float(w @ S @ w) for S in Ss]
    K, A = len(w), []
    for _ in range(B):
        score = np.zeros(K)
        for P, v in zip(Ps, vz):
            Pw, d = P @ w, np.diag(P).copy()
            ok = d > 1e-14
            s = np.zeros(K); s[ok] = Pw[ok] ** 2 / d[ok] / v
            score += s
        score[A] = -np.inf
        u = int(np.argmax(score))
        A.append(u)
        for k, P in enumerate(Ps):
            if P[u, u] > 0:
                P = P - np.outer(P[:, u], P[u, :]) / P[u, u]
                Ps[k] = 0.5 * (P + P.T)
    return A


def cle_at(K, N_i, F, seed_p, t, seed):
    import torch
    from EPIDEMIC.real import simulate_cle_real
    torch.manual_seed(seed)
    out = [simulate_cle_real(BATCH, K, N_i, F, seed_p, vc.BETA, vc.GAMMA, dt=0.1, t_star=t).cpu().numpy()
           for _ in range(N_RUN // BATCH)]
    return np.concatenate(out).astype(np.float64)


def network_block(name, G, K, N_i, F, seed_p, mu30, S30, seed):
    import SYNTHETIC.SEIR.synthetic as syn
    t0 = time.time()
    w = N_i / N_i.sum()
    X0 = np.zeros(K); X0[seed_p] = 0.01
    Ss = {}
    for t in HORIZONS:
        with contextlib.redirect_stdout(io.StringIO()):
            Ss[t] = np.asarray(syn.integrate(K, N_i, F, vc.BETA, vc.GAMMA, X0, t)[2], float)
    res = {"K": K, "horizons": HORIZONS, "scores": {}}
    rng = np.random.default_rng(seed)
    fixed = {B: vc.method_sets(G, Ss[30.0], w, N_i, B) for B in vc.BUDGETS}
    multi = {B: greedy_multi([Ss[t] for t in HORIZONS], w, B) for B in vc.BUDGETS}
    rand = {B: [list(rng.permutation(K)[:B]) for _ in range(100)] for B in vc.BUDGETS}
    for k, t in enumerate(HORIZONS):
        X = cle_at(K, N_i, F, seed_p, t, seed + 100 * k)
        Xfit = cle_at(K, N_i, F, seed_p, t, seed + 100 * k + 5000)
        res["scores"][t] = {}
        for B in vc.BUDGETS:
            sets = dict(fixed[B])
            sets["greedy_rechosen"] = greedy_rank1(Ss[t], w, B)
            sets["greedy_multi"] = multi[B]
            sc = {m: {"nmse_refit": vc.nmse_refit(A, w, Xfit, X), "mi_lyap": vc.mi(A, Ss[t], w),
                      "set": [int(a) for a in A]} for m, A in sets.items()}
            sc["random"] = {"nmse_refit": float(np.mean([vc.nmse_refit(A, w, Xfit, X) for A in rand[B]]))}
            res["scores"][t][B] = sc
            print(f"  {name} t={t:.0f} B={B}: fixed {sc['greedy']['nmse_refit']:.3f}, "
                  f"rechosen {sc['greedy_rechosen']['nmse_refit']:.3f}, multi {sc['greedy_multi']['nmse_refit']:.3f}, "
                  f"best baseline {min(sc[m]['nmse_refit'] for m in sc if not m.startswith('greedy')):.3f}",
                  flush=True)
    print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    res = {}
    res["SIR synthetic"] = network_block("SIR synthetic", *vc.synthetic_network(), seed=700)
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            res[name] = network_block(name, *vc.real_network(st.upper(), src), seed=800 + 10 * i + j)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "rebuttal_horizons.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT / "rebuttal_horizons.json")


if __name__ == "__main__":
    main()
