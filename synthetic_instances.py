"""E1 on many synthetic networks instead of one.

Repeats the synthetic experiment of E1 on 10 random Erdos-Renyi metapopulations
(seeds 1 to 10, K = 30, the same construction as synthetic.py) at three surveillance
horizons, t* = 20, 30 and 40 days, with the Lyapunov covariance. For each instance it
scores all seven placement methods of Table 1 at B = 4 and B = 8 and records their rank.

    python synthetic_instances.py     # from experiments/, writes outputs_table/synthetic_instances.{json,tex}
    python synthetic_instances.py --tex
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
SEEDS = range(1, 11)
HORIZONS = (20, 30, 40)
BUDGETS = (4, 8)
METHODS = ["greedy", "krause", "highvar", "degree", "between", "pop", "random"]
HEAD = [r"\textsc{Greedy-CMI}", r"\textsc{Krause}", r"\textsc{High-Var.}", r"\textsc{Degree}",
        r"\textsc{Betweenness}", r"\textsc{Pop.-Weighted}", r"\textsc{Random}"]


def ranks(vals):
    """Rank 1 = highest MI, values compared to three decimals, ties share the mean rank."""
    v = {m: round(x, 3) for m, x in vals.items()}
    return {m: sum(1 for y in v.values() if y > x) + (sum(1 for y in v.values() if y == x) + 1) / 2
            for m, x in v.items()}


def instance(seed, T):
    import SYNTHETIC.SEIR.synthetic as syn
    from validation_cle import krause, method_sets, mi
    G, K, N_i, F = syn.build(K=30, seed=seed, fbar=0.04)
    deg = dict(G.degree()); seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, S, _, _ = syn.integrate(K, N_i, F, 0.30, 0.10, X0, T)
    w = N_i / N_i.sum()
    rng = np.random.default_rng(seed)
    out = {}
    for B in BUDGETS:
        sets = method_sets(G, S, w, N_i, B)
        vals = {m: mi(A, S, w) for m, A in sets.items()}
        vals["random"] = float(np.mean([mi(list(rng.permutation(K)[:B]), S, w) for _ in range(200)]))
        out[B] = {"mi": vals, "rank": ranks(vals)}
    return out


def write_tex(res):
    rows = []
    for T in HORIZONS:
        avg = {B: {m: np.mean([res[str(T)][str(s)][str(B)]["rank"][m] for s in SEEDS]) for m in METHODS}
               for B in BUDGETS}
        best = {B: min(avg[B].values()) for B in BUDGETS}
        f = lambda B, m: (rf"\textbf{{{avg[B][m]:.2f}}}" if abs(avg[B][m] - best[B]) < 1e-9 else f"{avg[B][m]:.2f}")
        top = lambda v: round(v["greedy"], 3) == max(round(x, 3) for x in v.values())
        wins = {B: sum(top(res[str(T)][str(s)][str(B)]["mi"]) for s in SEEDS) for B in BUDGETS}
        rows.append(f"$t^*={T}$ & {wins[4]}/10 & {wins[8]}/10 & "
                    + " & ".join(f"{f(4, m)} & {f(8, m)}" for m in METHODS) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in HEAD)
    rules = " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(METHODS)))
    tex = "\n".join([
        r"\begin{table*}[t]", r"\centering",
        r"\caption{E1 repeated on 10 random synthetic networks ($K=30$) at three horizons $t^*$. "
        r"Each entry is a method's average rank over the 10 networks, at $B=4$ and $B=8$, where 1 "
        r"is best and tied methods share the mean rank. The first two columns count the networks "
        r"on which \textsc{Greedy-CMI} is alone in first place or tied for it.}",
        r"\label{tab:synthetic_instances}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lrr" + "rr" * len(METHODS) + "}", r"\toprule",
        r"& \multicolumn{2}{c}{Best} & " + head + r" \\", rules,
        r"Horizon & $B{=}4$ & $B{=}8$ & " + " & ".join(["$B{=}4$ & $B{=}8$"] * len(METHODS)) + r" \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (OUT / "synthetic_instances.tex").write_text(tex + "\n", encoding="utf-8")


def main():
    if "--tex" in sys.argv:
        write_tex(json.load(open(OUT / "synthetic_instances.json")))
        return
    res = {}
    for T in HORIZONS:
        res[str(T)] = {}
        for s in SEEDS:
            r = instance(s, T)
            res[str(T)][str(s)] = {str(B): {"mi": r[B]["mi"], "rank": r[B]["rank"]} for B in BUDGETS}
            print(T, s, {B: round(r[B]["rank"]["greedy"], 1) for B in BUDGETS}, flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "synthetic_instances.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    write_tex(res)


if __name__ == "__main__":
    main()
