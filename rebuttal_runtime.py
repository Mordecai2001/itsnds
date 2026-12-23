"""Table 15 (Appendix Q): end-to-end running time on larger networks.

Section 5 times the Lyapunov ODE on a county network with K = 50. Here the covariance and the
selection are timed together on synthetic Erdos-Renyi metapopulations of K = 50 to 2000 patches,
built like E1 (log-uniform populations, daily flux 0.04 N_i times U[0.4, 2] per edge) but with
mean degree about 6 at every K (E1's K = 30, p = 0.2 network has mean degree 5.8), so the flux
per resident stays the same as K grows.

- lyap_paper: SYNTHETIC/SEIR/synthetic.integrate, the integrator of the placement experiments.
  Its right-hand side fills the 2K x 2K Jacobian and noise matrices with Python double loops,
  so it is timed only up to K = 200.
- lyap_fast: the same equations and the same solver (solve_ivp RK45, max_step 0.2, rtol 1e-5,
  atol 1e-8) with the matrices built by array operations, and only the final state stored.
  Its covariance is compared with lyap_paper's where both run.
- greedy: Greedy-CMI with rank-one updates on the Lyapunov covariance, B = min(50, K/2).
- cle_1000: 1,000 CLE trajectories on one GPU (the sample-covariance alternative of Table 12).
  Without a CUDA GPU this column is left out of the JSON, and the table prints n/a.

    python rebuttal_runtime.py    # from experiments/, writes outputs_table/rebuttal_runtime.json
Set OMP_NUM_THREADS (the paper's run used 16) before running; times depend on the machine.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from greedy_rank1 import greedy_rank1  # noqa: E402

OUT = HERE / "outputs_table"
KS = (50, 100, 200, 500, 1000, 2000)
PAPER_MAX_K = 200
BETA, GAMMA, T_STAR = 0.30, 0.10, 30.0


def build_er(K, seed=0, fbar=0.04, mean_deg=6.0):
    rng = np.random.default_rng(seed)
    G = nx.erdos_renyi_graph(K, p=min(0.2, mean_deg / (K - 1)), seed=seed)
    if not nx.is_connected(G):
        cc = list(nx.connected_components(G))
        for i in range(len(cc) - 1):
            G.add_edge(list(cc[i])[0], list(cc[i + 1])[0])
    N_i = np.exp(rng.uniform(np.log(50_000), np.log(1_000_000), K))
    F = np.zeros((K, K))
    for u, v in G.edges():
        F[u, v] = fbar * rng.uniform(0.4, 2.0) * N_i[u]
        F[v, u] = fbar * rng.uniform(0.4, 2.0) * N_i[v]
    return G, N_i, F


def lyap_fast(K, N_i, F, beta, gamma, X0, T, dt=0.2, sparse=False):
    """synthetic.integrate with array-built J and B (Appendix B.2), final state only.
    With sparse=True the Jacobian is a sparse matrix, so J @ Sigma costs O(K^2 * degree)."""
    import scipy.sparse as sp
    outf = F.sum(axis=1)
    d = outf / N_i
    Mob = F.T / N_i[:, None]
    np.fill_diagonal(Mob, 0.0)
    Nin_outer = np.outer(N_i, N_i)
    ar = np.arange(K)
    if sparse:
        Jmob = sp.kron(sp.csr_matrix(Mob), sp.identity(2), format="csr")

    def jac_sparse(s, io_):
        main = np.empty(2 * K); main[0::2] = -beta * io_ - d; main[1::2] = beta * s - gamma - d
        up = np.zeros(2 * K - 1); up[0::2] = -beta * s
        lo = np.zeros(2 * K - 1); lo[0::2] = beta * io_
        return (Jmob + sp.diags([lo, main, up], [-1, 0, 1], format="csr")).tocsr()

    def rhs(t, yflat):
        Y = yflat[:2 * K]
        Sig = yflat[2 * K:].reshape(2 * K, 2 * K)
        s = np.clip(Y[0::2], 0., 1.); io_ = np.clip(Y[1::2], 0., 1.)
        dY = np.empty(2 * K)
        dY[0::2] = -beta * s * io_ - (outf * s) / N_i + (F.T @ s) / N_i
        dY[1::2] = beta * s * io_ - gamma * io_ - (outf * io_) / N_i + (F.T @ io_) / N_i
        if sparse:
            J = jac_sparse(s, io_)
        else:
            J = np.zeros((2 * K, 2 * K))
            J[0::2, 0::2] = Mob
            J[1::2, 1::2] = Mob
            J[2 * ar, 2 * ar] = -beta * io_ - d
            J[2 * ar, 2 * ar + 1] = -beta * s
            J[2 * ar + 1, 2 * ar] = beta * io_
            J[2 * ar + 1, 2 * ar + 1] = beta * s - gamma - d
        c_inf = beta * s * io_ / N_i
        c_rec = gamma * io_ / N_i
        c_ms = (outf * s + F.T @ s) / N_i ** 2
        c_mi = (outf * io_ + F.T @ io_) / N_i ** 2
        Bss = -(F * s[:, None] + F.T * s[None, :]) / Nin_outer
        Bii = -(F * io_[:, None] + F.T * io_[None, :]) / Nin_outer
        np.fill_diagonal(Bss, c_inf + c_ms)
        np.fill_diagonal(Bii, c_inf + c_rec + c_mi)
        B = np.zeros((2 * K, 2 * K))
        B[0::2, 0::2] = Bss
        B[1::2, 1::2] = Bii
        B[2 * ar, 2 * ar + 1] = -c_inf
        B[2 * ar + 1, 2 * ar] = -c_inf
        JS = np.asarray(J @ Sig)
        return np.concatenate([dY, (JS + JS.T + B).ravel()])

    y0 = np.zeros(2 * K + (2 * K) ** 2)
    y0[0:2 * K:2] = 1.0 - X0
    y0[1:2 * K:2] = X0
    sol = solve_ivp(rhs, [0, T], y0, method="RK45", max_step=dt, rtol=1e-5, atol=1e-8, t_eval=[T])
    Sig_full = sol.y[2 * K:, -1].reshape(2 * K, 2 * K)
    Sig_full = 0.5 * (Sig_full + Sig_full.T)
    ii = np.arange(1, 2 * K, 2)
    S = Sig_full[np.ix_(ii, ii)]
    S = 0.5 * (S + S.T)
    ev = np.linalg.eigvalsh(S)
    if ev.min() < 1e-12:
        S += (1e-12 - ev.min()) * np.eye(K)
    return np.clip(sol.y[1:2 * K:2, -1], 0., 1.), S, int(sol.nfev)


def timed(f):
    t = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t


def cle_time(K, N_i, F, seed_p, M=1000):
    """Seconds to simulate M CLE trajectories on the GPU, and the batch size used.
    Only called when a CUDA GPU is present."""
    import torch
    from EPIDEMIC.real import simulate_cle_real
    batch = int(max(1, min(M, 1.5e8 // K ** 2)))
    simulate_cle_real(min(batch, 8), K, N_i, F, seed_p, BETA, GAMMA, dt=0.1, t_star=1.0)  # warm-up
    torch.cuda.synchronize()
    t = time.perf_counter()
    done = 0
    while done < M:
        b = min(batch, M - done)
        simulate_cle_real(b, K, N_i, F, seed_p, BETA, GAMMA, dt=0.1, t_star=T_STAR)
        done += b
    torch.cuda.synchronize()
    return time.perf_counter() - t, batch


def main():
    import SYNTHETIC.SEIR.synthetic as syn
    import torch
    has_gpu = torch.cuda.is_available()
    # The GPU column is left out of every row when there is no CUDA GPU (rebuttal_tables.py
    # then prints n/a), and the GPU model is recorded so the table caption can name it.
    res = {"threads": os.environ.get("OMP_NUM_THREADS"),
           "gpu": torch.cuda.get_device_name(0) if has_gpu else None, "rows": []}
    for K in KS:
        G, N_i, F = build_er(K)
        deg = dict(G.degree()); seed_p = min(deg, key=deg.get)
        X0 = np.zeros(K); X0[seed_p] = 0.01
        w = N_i / N_i.sum()
        row = {"K": K, "edges": G.number_of_edges(), "mean_degree": 2 * G.number_of_edges() / K}
        (mu, S, nfev), row["lyap_fast_s"] = timed(lambda: lyap_fast(K, N_i, F, BETA, GAMMA, X0, T_STAR))
        row["rhs_evals"] = nfev
        (_, Ssp, _), row["lyap_sparse_s"] = timed(lambda: lyap_fast(K, N_i, F, BETA, GAMMA, X0, T_STAR,
                                                                   sparse=True))
        row["sparse_vs_fast_rel_diff"] = float(np.linalg.norm(Ssp - S) / np.linalg.norm(S))
        if K <= PAPER_MAX_K:
            with contextlib.redirect_stdout(io.StringIO()):
                out, row["lyap_paper_s"] = timed(lambda: syn.integrate(K, N_i, F, BETA, GAMMA, X0, T_STAR))
            Sp = np.asarray(out[2], float)
            row["fast_vs_paper_rel_diff"] = float(np.linalg.norm(S - Sp) / np.linalg.norm(Sp))
        B = min(50, K // 2)
        _, row["greedy_s"] = timed(lambda: greedy_rank1(S, w, B))
        row["greedy_B"] = B
        if has_gpu:
            row["cle_1000_gpu_s"], row["cle_batch"] = cle_time(K, N_i, F, seed_p)
        row["end_to_end_dense_s"] = row["lyap_fast_s"] + row["greedy_s"]
        row["end_to_end_sparse_s"] = row["lyap_sparse_s"] + row["greedy_s"]
        print(json.dumps(row), flush=True)
        res["rows"].append(row)
        OUT.mkdir(exist_ok=True)
        with open(OUT / "rebuttal_runtime.json", "w") as f:
            json.dump(res, f, indent=1)
    print("wrote", OUT / "rebuttal_runtime.json")


if __name__ == "__main__":
    main()
