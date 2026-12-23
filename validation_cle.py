"""Out-of-model check and the Krause baseline for the paper's placement results.

1. Every epidemic result in the paper scores a sensor set under the covariance that
   Greedy-CMI optimised (the Lyapunov ODE). Here each method's sensors are instead tested on the stochastic process
   itself: 10,000 fresh chemical Langevin (CLE) trajectories per network, independent of
   everything used to choose the sensors. The MMSE estimator of Eq. (7), built from the
   model mean and covariance, predicts the prevalence Z of each trajectory from its
   sensors, and we report the empirical error mean((Z - Zhat)^2) / var(Z).
2. Krause et al.'s placement criterion I(X_A; X_{V\\A}), maximised greedily with their
   algorithm, is added as a baseline on every system of Table 1.

    python validation_cle.py           # from experiments/, writes outputs_table/validation_cle.{json,tex}
    python validation_cle.py --tex     # rebuild only the LaTeX table from the saved json

The covariances are rebuilt exactly as in synthetic.py, real.py, lv_placement_paper.py
and lake_heldout_eval.py (same seeds). Needs a GPU for reasonable speed.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
BUDGETS = (4, 8)
N_TEST, BATCH = 10_000, 2_500
BETA, GAMMA, T_STAR = 0.30, 0.10, 30.0


# ── sensor sets ─────────────────────────────────────────────────────────────
def r2(A, S, w):
    A = list(A)
    if not A:
        return 0.0
    c = S @ w
    return float(c[A] @ np.linalg.solve(S[np.ix_(A, A)], c[A]) / (w @ S @ w))


def mi(A, S, w):
    return -0.5 * np.log(max(1.0 - r2(A, S, w), 1e-20))


def greedy_cmi(S, w, B):
    """Greedy-CMI with the O(K^2)-per-iteration rank-one update of Section 5."""
    from greedy_rank1 import greedy_rank1
    return greedy_rank1(S, w, B)


def krause(S, B):
    """Krause, Singh and Guestrin (2008), Algorithm 1: greedy on I(X_A; X_rest), adding the
    y that maximises Var(y | A) / Var(y | everything else except y)."""
    K, A = S.shape[0], []
    for _ in range(B):
        best, val = None, -np.inf
        for y in range(K):
            if y in A:
                continue
            rest = [v for v in range(K) if v != y and v not in A]
            num = S[y, y] - (S[y, A] @ np.linalg.solve(S[np.ix_(A, A)], S[A, y]) if A else 0.0)
            den = S[y, y] - (S[y, rest] @ np.linalg.solve(S[np.ix_(rest, rest)], S[rest, y]) if rest else 0.0)
            d = num / max(den, 1e-300)
            if d > val:
                best, val = y, d
        A.append(best)
    return A


def ranked(score, B):
    return sorted(range(len(score)), key=lambda v: -score[v])[:B]


def method_sets(G, S, w, N_i, B):
    deg = dict(G.degree())
    btw = nx.betweenness_centrality(G)
    sets = {"greedy": greedy_cmi(S, w, B), "highvar": ranked(np.diag(S), B),
            "degree": ranked([deg[v] for v in range(len(w))], B),
            "between": ranked([btw[v] for v in range(len(w))], B),
            "krause": krause(S, B)}
    if N_i is not None:
        sets["pop"] = ranked(N_i, B)
    return sets


# ── epidemic networks ───────────────────────────────────────────────────────
def synthetic_network():
    import SYNTHETIC.SEIR.synthetic as syn
    G, K, N_i, F = syn.build(K=30, seed=0, fbar=0.04)
    deg = dict(G.degree()); seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        mu, _, Sig, _, _ = syn.integrate(K, N_i, F, BETA, GAMMA, X0, T_STAR)
    return G, K, N_i, F, seed_p, np.asarray(mu, float), Sig


def real_network(state, source):
    """real.py's pipeline: the Lyapunov ODE gives the mean and the covariance used to choose
    the sensors and to estimate Z."""
    import SYNTHETIC.SEIR.synthetic as syn
    from EPIDEMIC.real import build_real
    with contextlib.redirect_stdout(io.StringIO()):
        G, K, N_i, F = build_real(state_abbr=state, source=source, scaling=0.05,
                                  data_dir=str(HERE / "data"), limit_k=50)
    deg = dict(G.degree()); seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        mu, _, S, _, _ = syn.integrate(K, N_i, F, BETA, GAMMA, X0, T_STAR)
    return G, K, N_i, F, seed_p, np.asarray(mu, float), S


def cle_test(K, N_i, F, seed_p, seed):
    from EPIDEMIC.real import simulate_cle_real
    torch.manual_seed(seed)
    out = [simulate_cle_real(BATCH, K, N_i, F, seed_p, BETA, GAMMA, dt=0.1, t_star=T_STAR).cpu().numpy()
           for _ in range(N_TEST // BATCH)]
    return np.concatenate(out).astype(np.float64)


def nmse(A, S, mu, w, X):
    """Empirical error of the MMSE estimate of Z from the sensors in A, Eq. (7)."""
    A = list(A); U = [v for v in range(len(w)) if v not in A]
    a = w[A] + np.linalg.solve(S[np.ix_(A, A)], S[np.ix_(A, U)] @ w[U])
    Z = X @ w
    Zhat = w @ mu + (X[:, A] - mu[A]) @ a
    return float(np.mean((Z - Zhat) ** 2) / np.var(Z))


def nmse_refit(A, w, Xfit, Xtest):
    """Error of the best linear predictor of Z from the sensors in A, fitted by least
    squares on one batch of CLE trajectories and scored on an independent batch. It
    measures how informative the sensors are about Z on the stochastic process itself,
    with no model covariance involved."""
    A = list(A)
    design = lambda X: np.c_[np.ones(len(X)), X[:, A]]
    coef, *_ = np.linalg.lstsq(design(Xfit), Xfit @ w, rcond=None)
    Zt = Xtest @ w
    return float(np.mean((Zt - design(Xtest) @ coef) ** 2) / np.var(Zt))


def epidemic_row(name, G, K, N_i, F, seed_p, mu, S, seed):
    w = N_i / N_i.sum()
    X = cle_test(K, N_i, F, seed_p, seed)
    Xfit = cle_test(K, N_i, F, seed_p, seed + 5000)
    ref = np.cov(X, rowvar=False)
    scale = float(np.sum(S * ref) / np.sum(S * S))
    row = {"K": K, "cov_rel_err_vs_cle": float(np.linalg.norm(S - ref) / np.linalg.norm(ref)),
           "cov_rel_err_rescaled": float(np.linalg.norm(scale * S - ref) / np.linalg.norm(ref)),
           "mi": {}, "nmse_cle": {}, "nmse_refit": {}, "nmse_model": {}}
    rng = np.random.default_rng(seed)
    for B in BUDGETS:
        sets = method_sets(G, S, w, N_i, B)
        row["mi"][B] = {m: mi(A, S, w) for m, A in sets.items()}
        row["nmse_cle"][B] = {m: nmse(A, S, mu, w, X) for m, A in sets.items()}
        row["nmse_refit"][B] = {m: nmse_refit(A, w, Xfit, X) for m, A in sets.items()}
        row["nmse_model"][B] = {m: 1 - r2(A, S, w) for m, A in sets.items()}
        rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
        row["nmse_cle"][B]["random"] = float(np.mean([nmse(A, S, mu, w, X) for A in rs]))
        row["nmse_refit"][B]["random"] = float(np.mean([nmse_refit(A, w, Xfit, X) for A in rs]))
        row["nmse_model"][B]["random"] = float(np.mean([1 - r2(A, S, w) for A in rs]))
    print(name, json.dumps({k: v for k, v in row.items() if k != "mi"}, default=float)[:600], flush=True)
    return row


# ── Lotka-Volterra and lakes: the Krause baseline only ──────────────────────
def lv_row():
    from theory_gamma import lotka_volterra
    sys.path.insert(0, str(HERE / "SYNTHETIC" / "LV"))
    import synthetic_lv as s
    np.random.seed(0)
    G, K, N_i, A = s.build(K=30, seed=0)
    S, w = lotka_volterra()
    return {"K": K, "mi": {B: {"krause": mi(krause(S, B), S, w)} for B in BUDGETS}}


def lake_row():
    """Krause's sets are chosen on the sample covariance of the 50 input days and scored
    under the held-out reference, exactly like Greedy-CMI's in lake_heldout_eval.py."""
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
    cov = lambda Y: np.cov(Y, rowvar=False)
    rng = np.random.default_rng(2026 + 1)
    vals, tries = {B: [] for B in BUDGETS}, 0
    while len(vals[BUDGETS[0]]) < 50 and tries < 1000:
        tries += 1
        c = int(rng.integers(1, 367))
        win = max(1, int(round(cfg.base_window_days * 1.0)))
        te = np.flatnonzero(is_test & (cyclic_doy_distance(doy, c) <= win))
        if len(te) < 50 + max(50, 100):
            continue
        perm = rng.permutation(te)
        inp, ref = perm[:50], perm[50:]
        rng.permutation(ref); rng.permutation(np.unique(year[ref]))
        R, E = cov(X[ref]), cov(X[inp])
        for B in BUDGETS:
            vals[B].append(mi(krause(E, B), R, w))
    return {"K": int(X.shape[1]), "mi": {B: {"krause": float(np.mean(v))} for B, v in vals.items()}}


SIR_NAMES = [("SIR synthetic", "SIR, synthetic"),
             ("SIR GA facebook", "SIR, Georgia (Facebook)"), ("SIR GA fred", "SIR, Georgia (FRED)"),
             ("SIR IA facebook", "SIR, Iowa (Facebook)"), ("SIR IA fred", "SIR, Iowa (FRED)"),
             ("SIR TX facebook", "SIR, Texas (Facebook)"), ("SIR TX fred", "SIR, Texas (FRED)")]
METHODS = ["greedy", "krause", "highvar", "degree", "between", "pop", "random"]
HEAD = [r"\textsc{Greedy-CMI}", r"\textsc{Krause}", r"\textsc{High-Var.}", r"\textsc{Degree}",
        r"\textsc{Betweenness}", r"\textsc{Pop.-Weighted}", r"\textsc{Random}"]


def write_tex(res):
    """Appendix table: unexplained variance of Z on held-out CLE trajectories."""
    def cells(v):
        best = min(round(x, 3) for x in v.values())
        return [rf"\textbf{{{round(v[m], 3):.3f}}}" if round(v[m], 3) == best else f"{v[m]:.3f}"
                for m in METHODS]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in HEAD)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(METHODS)))
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Out-of-model check on the CLE of each SIR network. Each entry is the fraction of "
             r"$\mathrm{Var}(Z)$ left unexplained by the best linear predictor of $Z$ from a method's "
             r"sensors, fitted on $10{,}000$ simulated CLE trajectories and scored on $10{,}000$ "
             r"independent ones, at budget $B=4$ and $B=8$. Lower is better, and the best method "
             r"at each budget is in bold, ties included. The sensors are the same as in "
             r"Table~\ref{tab:placement_summary}, and the trajectories are not used to choose them.}",
             r"\label{tab:validation_cle_full}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{lr" + "rr" * len(METHODS) + "}", r"\toprule",
             r"& & " + head + r" \\", rules,
             r"System & $K$ & " + " & ".join(["$B{=}4$ & $B{=}8$"] * len(METHODS)) + r" \\",
             r"\midrule"]
    for key, name in SIR_NAMES:
        r = res[key]
        c4, c8 = cells(r["nmse_refit"]["4"]), cells(r["nmse_refit"]["8"])
        lines.append(f"{name} & {r['K']} & " + " & ".join(f"{a} & {b}" for a, b in zip(c4, c8)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "validation_cle.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if "--tex" in sys.argv:
        write_tex(json.load(open(OUT / "validation_cle.json")))
        return
    res = {}
    res["SIR synthetic"] = epidemic_row("SIR synthetic", *synthetic_network(), seed=100)
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            res[name] = epidemic_row(name, *real_network(st.upper(), src), seed=200 + 10 * i + j)
    res["Lotka-Volterra"] = lv_row()
    res["Lakes"] = lake_row()
    print("LV", res["Lotka-Volterra"], "\nLakes", res["Lakes"])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "validation_cle.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    write_tex(json.load(open(OUT / "validation_cle.json")))


if __name__ == "__main__":
    main()
