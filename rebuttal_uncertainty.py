"""Table 16 (Appendix R): sensor placement with an unknown seed county and unknown parameters.

The paper's Lyapunov covariance assumes a known seed county and known parameters. Here the
outbreak starts in a county drawn uniformly at random, with an infection rate beta drawn
uniformly from [0.25, 0.35] (gamma = 0.1, horizon 30 days as in the paper). The sensors are
tested on CLE trajectories drawn from that prior.

Greedy-CMI handles the uncertainty through the law of total covariance,
    Sigma_mix = E[Sigma_theta] + Cov(mu_theta),
averaged over every seed county and beta in {0.25, 0.30, 0.35} (one Lyapunov solve each), and
runs unchanged on Sigma_mix. It is compared with
  - greedy_nominal: the paper's Greedy-CMI set (known seed = lowest-degree county, beta = 0.3),
  - Krause and High-Variance on Sigma_mix, Degree, Betweenness, Population-Weighted, Random,
  - Greedy-CMI on the sample covariance of 1,000 or 10,000 CLE trajectories from the prior.
Scoring is the Table 2 metric: a linear predictor of Z fitted on 10,000 prior trajectories and
scored on 10,000 independent ones (share of Var(Z) left unexplained).

    python rebuttal_uncertainty.py    # from experiments/, writes outputs_table/rebuttal_uncertainty.json
"""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import validation_cle as vc  # noqa: E402
from greedy_rank1 import greedy_rank1  # noqa: E402

OUT = HERE / "outputs_table"
BETA_GRID = (0.25, 0.30, 0.35)
BETA_LO, BETA_HI = 0.25, 0.35
N_RUN, BATCH = 10_000, 2_500
SAMPLE_M = (1_000, 10_000)
WORKERS = 24


def lyap_job(args):
    import SYNTHETIC.SEIR.synthetic as syn
    K, N_i, F, beta, seed_p = args
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        mu, _, S, _, _ = syn.integrate(K, N_i, F, beta, vc.GAMMA, X0, vc.T_STAR)
    return np.asarray(mu, float), np.asarray(S, float)


def mixture_cov(K, N_i, F, pool):
    jobs = [(K, N_i, F, b, s) for s in range(K) for b in BETA_GRID]
    res = list(pool.map(lyap_job, jobs, chunksize=2))
    mus = np.array([r[0] for r in res]); Ss = np.array([r[1] for r in res])
    S_between = np.cov(mus, rowvar=False, bias=True)
    S_mix = Ss.mean(0) + S_between
    return mus.mean(0), 0.5 * (S_mix + S_mix.T), len(jobs), S_between


def simulate_cle_prior(K, N_i, F, seeds, betas, dt=0.1):
    """simulate_cle_real of EPIDEMIC/real.py with a seed county and a beta per trajectory."""
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n, steps = len(seeds), int(vc.T_STAR / dt)
    Ft = torch.tensor(F, dtype=torch.float32, device=device)
    N_vec = torch.tensor(N_i, dtype=torch.float32, device=device)
    f_out = Ft.sum(dim=1)
    S = torch.ones(n, K, device=device); I = torch.zeros(n, K, device=device)
    rows = torch.arange(n, device=device); sd = torch.tensor(seeds, device=device)
    S[rows, sd] = 0.99; I[rows, sd] = 0.01
    beta = torch.tensor(betas, dtype=torch.float32, device=device)[:, None]
    gamma, sdt = vc.GAMMA, float(np.sqrt(dt))
    for _ in range(steps):
        a_inf = beta * S * I * N_vec
        a_rec = gamma * I * N_vec
        dS = (-beta * S * I + (torch.mm(S, Ft) - S * f_out) / N_vec) * dt
        dI = (beta * S * I - gamma * I + (torch.mm(I, Ft) - I * f_out) / N_vec) * dt
        n_inf = torch.sqrt(a_inf.clamp(0)) * torch.randn_like(S) * sdt / N_vec
        n_rec = torch.sqrt(a_rec.clamp(0)) * torch.randn_like(I) * sdt / N_vec
        rs = Ft[None] * S.unsqueeze(2); ri = Ft[None] * I.unsqueeze(2)
        ns = torch.sqrt(rs.clamp(0)) * torch.randn_like(rs) * sdt
        ni = torch.sqrt(ri.clamp(0)) * torch.randn_like(ri) * sdt
        S = (S + dS - n_inf + ns.sum(1) / N_vec - ns.sum(2) / N_vec).clamp(0, 1)
        I = (I + dI + n_inf - n_rec + ni.sum(1) / N_vec - ni.sum(2) / N_vec).clamp(0, 1)
    return I.cpu().numpy().astype(np.float64)


def cle_prior(K, N_i, F, n, seed):
    import torch
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, K, n); betas = rng.uniform(BETA_LO, BETA_HI, n)
    torch.manual_seed(seed)
    return np.concatenate([simulate_cle_prior(K, N_i, F, seeds[i:i + BATCH], betas[i:i + BATCH])
                           for i in range(0, n, BATCH)])


def network_block(name, G, K, N_i, F, seed_p, mu, S, seed, pool):
    t0 = time.time()
    w = N_i / N_i.sum()
    mu_mix, S_mix, n_solves, S_between = mixture_cov(K, N_i, F, pool)
    X = cle_prior(K, N_i, F, N_RUN, seed)
    Xfit = cle_prior(K, N_i, F, N_RUN, seed + 5000)
    pool_sel = cle_prior(K, N_i, F, max(SAMPLE_M), seed + 9000)
    ref = np.cov(X, rowvar=False)
    rel = lambda A_: float(np.linalg.norm(A_ - ref) / np.linalg.norm(ref))
    res = {"K": K, "lyapunov_solves": n_solves,
           "cov_rel_err_vs_prior_cle": {"nominal": rel(S), "mixture": rel(S_mix)},
           # share of Var(Z) under the prior that comes from not knowing the seed and beta
           "var_share_between_scenarios": float((w @ S_between @ w) / (w @ S_mix @ w)),
           "scores": {}}
    deg = dict(G.degree())
    import networkx as nx
    btw = nx.betweenness_centrality(G)
    rng = np.random.default_rng(seed)
    for B in vc.BUDGETS:
        sets = {"greedy_mixture": greedy_rank1(S_mix, w, B), "greedy_nominal": greedy_rank1(S, w, B),
                "krause_mixture": vc.krause(S_mix, B), "highvar_mixture": vc.ranked(np.diag(S_mix), B),
                "degree": vc.ranked([deg[v] for v in range(K)], B),
                "between": vc.ranked([btw[v] for v in range(K)], B), "pop": vc.ranked(N_i, B)}
        for M in SAMPLE_M:
            sets[f"greedy_sample_{M}"] = greedy_rank1(np.cov(pool_sel[:M], rowvar=False), w, B)
        sc = {m: {"nmse_refit": vc.nmse_refit(A, w, Xfit, X), "mi_mixture": vc.mi(A, S_mix, w),
                  "set": [int(a) for a in A]} for m, A in sets.items()}
        rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
        sc["random"] = {"nmse_refit": float(np.mean([vc.nmse_refit(A, w, Xfit, X) for A in rs])),
                        "mi_mixture": float(np.mean([vc.mi(A, S_mix, w) for A in rs]))}
        res["scores"][B] = sc
        best = min(sc, key=lambda m: sc[m]["nmse_refit"])
        print(f"  {name} B={B}: " + ", ".join(f"{m} {sc[m]['nmse_refit']:.3f}" for m in sc)
              + f"  -> best {best}", flush=True)
    print(f"{name}: between-scenario share of Var(Z) {res['var_share_between_scenarios']:.2f}, "
          f"{n_solves} Lyapunov solves, cov err nominal {res['cov_rel_err_vs_prior_cle']['nominal']:.2f} "
          f"mixture {res['cov_rel_err_vs_prior_cle']['mixture']:.2f}, {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    res = {"prior": {"seed": "uniform over counties", "beta": [BETA_LO, BETA_HI], "beta_grid": BETA_GRID,
                     "gamma": vc.GAMMA, "t_star": vc.T_STAR}}
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn")) as pool:
        res["SIR synthetic"] = network_block("SIR synthetic", *vc.synthetic_network(), seed=400, pool=pool)
        for i, st in enumerate(("ga", "ia", "tx")):
            for j, src in enumerate(("facebook", "fred")):
                name = f"SIR {st.upper()} {src}"
                res[name] = network_block(name, *vc.real_network(st.upper(), src),
                                          seed=500 + 10 * i + j, pool=pool)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "rebuttal_uncertainty.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT / "rebuttal_uncertainty.json")


if __name__ == "__main__":
    main()
