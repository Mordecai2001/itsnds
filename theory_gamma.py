"""How strong is the Greedy-CMI guarantee on the paper's own instances?

With unit costs, Greedy-CMI picks at every step the node that minimises Var(Z | X_A),
so it is the Forward Regression algorithm for the squared multiple correlation
R^2_A = 1 - Var(Z | X_A) / Var(Z) = 1 - exp(-2 I(X_A; Z)). Das and Kempe (JMLR 2018,
Theorem 16 and Lemma 13) give R^2(greedy) >= (1 - exp(-gamma)) R^2(OPT), where the
submodularity ratio gamma is at least the smallest eigenvalue of the correlation
matrix of X. This script reports, for every covariance the paper places sensors on:

  lam_min   smallest eigenvalue of the correlation matrix (a lower bound on gamma)
  bound     1 - exp(-lam_min), the guaranteed fraction of the optimal R^2
  ratio_B   R^2 of Greedy-CMI over the exact optimum R^2, by enumerating every set of
            size B = 2, 3, 4, and the same for the mutual information

    python theory_gamma.py            # from experiments/, writes outputs_table/theory_gamma.{json,tex}
    python theory_gamma.py --tex      # rebuild only the LaTeX table from the saved json

The synthetic, Lotka-Volterra and real-network covariances are rebuilt exactly as in
synthetic.py, lv_placement_paper.py and real.py (same seeds), and the lake covariances
are the 50 held-out reference covariances of lake_heldout_eval.py's placement queries.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
BUDGETS = (2, 3, 4)


def corr_lam_min(S):
    d = 1.0 / np.sqrt(np.diag(S))
    return float(np.linalg.eigvalsh(d[:, None] * S * d[None, :]).min())


def r2(A, S, w):
    """R^2 of Z = w^T X from X_A: c_A^T S_AA^{-1} c_A / Var(Z), with c = S w."""
    A = list(A)
    c = S @ w
    return float(c[A] @ np.linalg.solve(S[np.ix_(A, A)], c[A]) / (w @ S @ w))


def greedy(S, w, B):
    """Greedy-CMI with unit costs: add the node that minimises Var(Z | X_A), using the
    O(K^2)-per-iteration rank-one update of Section 5."""
    from greedy_rank1 import greedy_rank1
    return greedy_rank1(S, w, B)


def best_r2(S, w, B):
    """Exact optimum over all sets of size B, vectorised over the subsets."""
    K = len(w)
    c, vz = S @ w, float(w @ S @ w)
    best = 0.0
    combos = np.array(list(itertools.combinations(range(K), B)))
    for chunk in np.array_split(combos, max(1, len(combos) // 200_000)):
        SA = S[chunk[:, :, None], chunk[:, None, :]]
        cA = c[chunk]
        val = np.einsum("ni,ni->n", cA, np.linalg.solve(SA, cA[..., None])[..., 0]) / vz
        best = max(best, float(val.max()))
    return best


def mi_of(r):
    return -0.5 * np.log(max(1.0 - r, 1e-20))


def report(S, w):
    lam = corr_lam_min(S)
    out = {"K": int(len(w)), "lam_min": lam, "bound": 1 - np.exp(-lam)}
    g = greedy(S, w, max(BUDGETS))
    for B in BUDGETS:
        rg, ro = r2(g[:B], S, w), best_r2(S, w, B)
        out[f"r2_ratio_B{B}"] = rg / ro
        out[f"mi_ratio_B{B}"] = mi_of(rg) / mi_of(ro)
    out["greedy_mi_B4"] = mi_of(r2(g[:4], S, w))
    return out


def synthetic_sir():
    import SYNTHETIC.SEIR.synthetic as syn
    G, K, N_i, F = syn.build(K=30, seed=0, fbar=0.04)
    deg = dict(G.degree())
    seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, Sig, _, _ = syn.integrate(K, N_i, F, 0.30, 0.10, X0, 30)
    return Sig, N_i / N_i.sum()


def real_network(state, source):
    """real.py's covariance: the Lyapunov ODE, as in the synthetic experiment."""
    import SYNTHETIC.SEIR.synthetic as syn
    from EPIDEMIC.real import build_real
    with contextlib.redirect_stdout(io.StringIO()):
        G, K, N_i, F = build_real(state_abbr=state, source=source, scaling=0.05,
                                  data_dir=str(HERE / "data"), limit_k=50)
    deg = dict(G.degree())
    seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, Sig, _, _ = syn.integrate(K, N_i, F, 0.30, 0.10, X0, 30)
    return Sig, N_i / N_i.sum()


def lotka_volterra():
    sys.path.insert(0, str(HERE / "SYNTHETIC" / "LV"))
    import synthetic_lv as s
    np.random.seed(0)
    G, K, N_i, A = s.build(K=30, seed=0)
    Y, _, _ = s.simulate_lv(3000, K, A, t_star=s.T_STAR)
    Sig = s.empirical_cov(Y)
    ev = np.linalg.eigvalsh(Sig)
    if ev.min() < 1e-12:
        Sig += (1e-12 - ev.min()) * np.eye(K)
    return Sig, N_i / N_i.sum()


def lake_references():
    """The held-out reference covariances of the 50 placement queries, replaying
    lake_heldout_eval.py's random draws exactly (G-NCovE draws nothing from them)."""
    sys.path.insert(0, str(HERE / "LAKES"))
    from ncov_lakes import Config, cyclic_doy_distance
    import glob
    H = HERE / "LAKES" / "heldout"
    d = np.load(H / "data" / "full_lakes.npz", allow_pickle=True)
    X, doy = d["X"].astype(np.float64), d["doy"].astype(np.int16)
    is_test, year = d["is_test"].astype(bool), d["year"].astype(int)
    w = d["weights"].astype(np.float64); w = w / w.sum()
    ck = torch.load(sorted(glob.glob(str(H / "out" / "models" / "lake_gncove_*.pt")))[-1],
                    map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    M, MIN_REF = 50, 100
    rng = np.random.default_rng(2026 + 1)
    refs, tries = [], 0
    while len(refs) < 50 and tries < 1000:
        tries += 1
        c = int(rng.integers(1, 367))
        win = max(1, int(round(cfg.base_window_days * 1.0)))
        te = np.flatnonzero(is_test & (cyclic_doy_distance(doy, c) <= win))
        if len(te) < M + max(M, MIN_REF):
            continue
        perm = rng.permutation(te)
        ref = perm[M:]
        rng.permutation(ref)                       # the half split, drawn but unused here
        rng.permutation(np.unique(year[ref]))      # the year split, likewise
        Xc = X[ref] - X[ref].mean(axis=0)
        refs.append(Xc.T @ Xc / (len(ref) - 1))
    return refs, w


NAMES = [("SIR synthetic", "SIR, synthetic"),
         ("SIR GA facebook", "SIR, Georgia (Facebook)"), ("SIR GA fred", "SIR, Georgia (FRED)"),
         ("SIR IA facebook", "SIR, Iowa (Facebook)"), ("SIR IA fred", "SIR, Iowa (FRED)"),
         ("SIR TX facebook", "SIR, Texas (Facebook)"), ("SIR TX fred", "SIR, Texas (FRED)"),
         ("Lotka-Volterra", "Lotka-Volterra, synthetic")]


def write_tex(res):
    """The appendix table: lambda_min(C), the guaranteed fraction, and greedy/OPT for R^2."""
    f3 = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"
    rows = []
    for key, name in NAMES:
        r = res[key]
        rows.append(f"{name} & {r['K']} & {f3(r['lam_min'])} & {f3(r['bound'])} & "
                    + " & ".join(f"{r[f'r2_ratio_B{B}']:.3f}" for B in BUDGETS) + r" \\")
    L = res["Lakes (50 queries)"]
    for stat in ("min", "median"):
        rows.append(f"Lakes, {stat} over days & {L['K']} & {f3(L['lam_min'][stat])} & {f3(L['bound'][stat])} & "
                    + " & ".join(f"{L[f'r2_ratio_B{B}'][stat]:.3f}" for B in BUDGETS) + r" \\")
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Tightness of Theorem~\ref{thm:greedy} with unit costs. $\lambda_{\min}(C)$ "
        r"lower-bounds $\gamma$, and $1-e^{-\lambda_{\min}(C)}$ is the guaranteed fraction of the "
        r"optimal $R^2$. The last three columns divide the $R^2$ of \textsc{Greedy-CMI} by the "
        r"exact optimum over all sets of $B$ sensors. For the lakes, \textsc{Greedy-CMI} uses the "
        r"held-out reference covariance of each query day.}",
        r"\label{tab:gamma}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"System & $K$ & $\lambda_{\min}(C)$ & Bound & $B{=}2$ & $B{=}3$ & $B{=}4$ \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT / "theory_gamma.tex").write_text(tex + "\n", encoding="utf-8")


def main():
    if "--tex" in sys.argv:          # rebuild the table from the saved results only
        write_tex(json.load(open(OUT / "theory_gamma.json")))
        return
    res = {}
    S, w = synthetic_sir()
    res["SIR synthetic"] = report(S, w)
    for st in ("ga", "ia", "tx"):
        for src in ("facebook", "fred"):
            S, w = real_network(st.upper(), src)
            res[f"SIR {st.upper()} {src}"] = report(S, w)
    S, w = lotka_volterra()
    res["Lotka-Volterra"] = report(S, w)
    refs, w = lake_references()
    per = [report(R, w) for R in refs]
    res["Lakes (50 queries)"] = {
        "K": per[0]["K"],
        **{k: {"min": float(min(p[k] for p in per)), "median": float(np.median([p[k] for p in per]))}
           for k in per[0] if k != "K"}}
    OUT.mkdir(exist_ok=True)
    with open(OUT / "theory_gamma.json", "w") as f:
        json.dump(res, f, indent=2)
    write_tex(res)
    for name, r in res.items():
        print(name, json.dumps(r))


if __name__ == "__main__":
    main()
