"""Agent-based check of the SIR placements (Section 7, E2).

The metapopulation model is the large-population limit of a system of individual agents. Here
the sensors chosen under the Lyapunov covariance are tested on such a system directly.

Agents. Every person has a home county h and a work county j. The share of the residents of h
who work in j is F[h, j] / N_h, the same flux matrix that the metapopulation model uses (the
synthetic network of E1 and the six county networks of E2, scaled exactly as in the paper), and
the rest work at home. Each day has two half-day phases: agents spend the day in their work
county and the night in their home county. In each phase a susceptible agent at location l is
infected with probability 1 - exp(-beta * I_l / N_l * 0.5), where I_l and N_l count the infected
and all agents present at l, and an infected agent recovers with probability
1 - exp(-gamma * 0.5). Agents of the same (home, work, state) class are exchangeable, so the
simulation draws binomial counts per class, which is exact for this agent model.

The outbreak starts with 1% of the residents of the seed county infected, as in the paper, and
X_h(t*) is the infected share of the residents of h after t* = 30 days. As in the CLE check, each
method's sensors are scored by the best linear predictor of Z = w^T X fitted on 10,000 agent
simulations and tested on 10,000 independent ones.

    python EPIDEMIC/agent_based.py          # from experiments/, writes outputs_table/agent_based.{json,tex}
    python EPIDEMIC/agent_based.py --tex    # rebuild only the LaTeX table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
import validation_cle as vc

BETA, GAMMA, T_STAR, HALF = 0.30, 0.10, 30, 0.5
N_TEST, BATCH = 10_000, 2_500
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def commuter_classes(N_i, F):
    """Integer class sizes P[h, j]: residents of h who work in j (j = h: work at home)."""
    N = np.rint(np.asarray(N_i, dtype=np.float64))
    c = np.asarray(F, dtype=np.float64) / N[:, None]
    np.fill_diagonal(c, 0.0)
    assert (c.sum(1) < 1).all(), "more commuters than residents"
    P = np.rint(N[:, None] * c)
    np.fill_diagonal(P, N - P.sum(1))
    return P


def simulate(P, seed_p, n, gen):
    """n independent agent simulations; returns the infected share of residents, (n, K)."""
    K = P.shape[0]
    P_t = torch.tensor(P, dtype=torch.float32, device=DEV)
    N_home = P_t.sum(1)
    N_work = P_t.sum(0)
    I = torch.zeros(n, K, K, device=DEV)
    I[:, seed_p, :] = torch.round(0.01 * P_t[seed_p])
    S = P_t.expand(n, K, K) - I
    R = torch.zeros_like(I)
    p_rec = 1.0 - np.exp(-GAMMA * HALF)
    for step in range(int(T_STAR / HALF)):
        if step % 2 == 0:      # day: agents of class (h, j) are in county j
            lam = BETA * I.sum(1) / N_work                      # (n, K) by work county
            p_inf = 1.0 - torch.exp(-lam * HALF)[:, None, :]    # broadcast over h
        else:                  # night: agents are at home h
            lam = BETA * I.sum(2) / N_home
            p_inf = 1.0 - torch.exp(-lam * HALF)[:, :, None]    # broadcast over j
        new_inf = torch.binomial(S, p_inf.expand_as(S), generator=gen)
        new_rec = torch.binomial(I, torch.full_like(I, p_rec), generator=gen)
        S = S - new_inf
        I = I + new_inf - new_rec
        R = R + new_rec
    return (I.sum(2) / N_home).double().cpu().numpy()


def agent_samples(P, seed_p, n, seed):
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    return np.concatenate([simulate(P, seed_p, BATCH, gen) for _ in range(n // BATCH)])


def row(name, G, K, N_i, F, seed_p, mu, S, seed):
    w = N_i / N_i.sum()
    P = commuter_classes(N_i, F)
    X = agent_samples(P, seed_p, N_TEST, seed)
    Xfit = agent_samples(P, seed_p, N_TEST, seed + 5000)
    ref = np.cov(X, rowvar=False)
    out = {"K": K, "commuting_share_median": float(np.median(1 - np.diag(P) / P.sum(1))),
           "prevalence_mean_agents": float(np.mean(X @ w)), "prevalence_ode": float(mu @ w),
           "cov_rel_err_vs_lyapunov": float(np.linalg.norm(S - ref) / np.linalg.norm(ref)),
           "nmse_refit": {}}
    rng = np.random.default_rng(seed)
    for B in vc.BUDGETS:
        sets = vc.method_sets(G, S, w, N_i, B)
        out["nmse_refit"][B] = {m: vc.nmse_refit(A, w, Xfit, X) for m, A in sets.items()}
        rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
        out["nmse_refit"][B]["random"] = float(np.mean([vc.nmse_refit(A, w, Xfit, X) for A in rs]))
    print(name, json.dumps(out)[:400], flush=True)
    return out


def write_tex(res):
    def cells(v):
        best = min(round(x, 3) for x in v.values())
        return [rf"\textbf{{{round(v[m], 3):.3f}}}" if round(v[m], 3) == best else f"{v[m]:.3f}"
                for m in vc.METHODS]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in vc.HEAD)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(vc.METHODS)))
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Out-of-model check on an agent-based simulation of each SIR network. Every "
             r"person has a home and a work county, spends the day in the work county and the night "
             r"at home, and is infected and recovers individually. Each entry is the fraction of "
             r"$\mathrm{Var}(Z)$ left unexplained by the best linear predictor of $Z$ from a method's "
             r"sensors, fitted on $10{,}000$ agent simulations and scored on $10{,}000$ independent "
             r"ones, at budget $B=4$ and $B=8$. Lower is better, and the best method at each budget is "
             r"in bold, ties included. The sensors are those of Table~\ref{tab:placement_summary}, "
             r"chosen under the Lyapunov covariance of the metapopulation model.}",
             r"\label{tab:validation_abm}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{lr" + "rr" * len(vc.METHODS) + "}", r"\toprule",
             r"& & " + head + r" \\", rules,
             r"System & $K$ & " + " & ".join(["$B{=}4$ & $B{=}8$"] * len(vc.METHODS)) + r" \\",
             r"\midrule"]
    for key, name in vc.SIR_NAMES:
        r = res[key]
        c4, c8 = cells(r["nmse_refit"]["4"]), cells(r["nmse_refit"]["8"])
        lines.append(f"{name} & {r['K']} & " + " & ".join(f"{a} & {b}" for a, b in zip(c4, c8)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "agent_based.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tex_merged(cle, abm, B="8"):
    """Body table: both out-of-model checks at one budget, CLE and agents side by side."""
    def cells(v):
        best = min(round(x, 3) for x in v.values())
        return [rf"\textbf{{{round(v[m], 3):.3f}}}" if round(v[m], 3) == best else f"{v[m]:.3f}"
                for m in vc.METHODS]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in vc.HEAD)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(vc.METHODS)))
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Out-of-model checks on the SIR networks at budget $B=" + B + r"$. Each entry "
             r"is the fraction of $\mathrm{Var}(Z)$ left unexplained by the best linear predictor of $Z$ "
             r"from a method's sensors, fitted on $10{,}000$ simulations and scored on $10{,}000$ "
             r"independent ones. CLE: the chemical Langevin equation of the metapopulation model. "
             r"Agents: an agent-based simulation in which every person has a home and a work county, "
             r"spends the day at work and the night at home, and is infected and recovers individually. "
             r"Lower is better, and the best method under each check is in bold, ties included. The "
             r"sensors are those of Table~\ref{tab:placement_summary}, chosen under the Lyapunov "
             r"covariance, and no simulation is used to choose them. Both checks at $B=4$ and $B=8$ are "
             r"in Appendix~\ref{app:validation}.}",
             r"\label{tab:validation_cle}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{lr" + "rr" * len(vc.METHODS) + "}", r"\toprule",
             r"& & " + head + r" \\", rules,
             r"System & $K$ & " + " & ".join(["CLE & Agents"] * len(vc.METHODS)) + r" \\",
             r"\midrule"]
    for key, name in vc.SIR_NAMES:
        a, b = cells(cle[key]["nmse_refit"][B]), cells(abm[key]["nmse_refit"][B])
        lines.append(f"{name} & {cle[key]['K']} & " + " & ".join(f"{x} & {y}" for x, y in zip(a, b)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "outofmodel_b8.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if "--tex" in sys.argv:
        write_tex(json.load(open(OUT / "agent_based.json")))
        write_tex_merged(json.load(open(OUT / "validation_cle.json")), json.load(open(OUT / "agent_based.json")))
        return
    res = {"SIR synthetic": row("SIR synthetic", *vc.synthetic_network(), seed=300)}
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            res[name] = row(name, *vc.real_network(st.upper(), src), seed=400 + 10 * i + j)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "agent_based.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    write_tex(json.load(open(OUT / "agent_based.json")))
    write_tex_merged(json.load(open(OUT / "validation_cle.json")), json.load(open(OUT / "agent_based.json")))


if __name__ == "__main__":
    main()
