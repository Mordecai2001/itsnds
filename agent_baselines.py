"""Table 12, agent-based rows (Appendix L): the sample-based baselines on the agent-based check.

rebuttal_baselines.py scores two baselines that choose sensors from simulated trajectories
(Sample: Greedy-CMI on the sample covariance of M CLE trajectories; GreedyMI: the algorithm of
Mishra et al. on discretized states) on the CLE check of Table 10. This script puts the same
baselines on the agent-based check of Table 11 (EPIDEMIC/agent_based.py), with the same agent
simulations: test batch `seed`, fitting batch `seed + 5000`, and the seeds of agent_based.py.

Two versions of each baseline are scored:

cle_selected    the exact sensor sets of rebuttal_baselines.json, chosen from CLE trajectories
                of the metapopulation model. Like Greedy-CMI (Lyapunov covariance) and every other
                method of Table 11, they never see the agent system they are tested on. This is
                the version that joins the out-of-model table.
agent_selected  the same two algorithms run on simulations of the agent system itself (two
                further batches of 10,000, seeds `seed + 9000` and `seed + 9001`, disjoint from
                both scoring batches). They see the test system, which no other column does.

Every set is scored like Table 11: the share of Var(Z) left unexplained by the best linear
predictor of Z from the sensors, fitted on 10,000 agent simulations and scored on 10,000
independent ones (nmse_refit). The paper's methods are rescored on the same simulations, and
"check" compares Greedy-CMI with agent_based.json.

    python agent_baselines.py            # from experiments/, writes outputs_table/agent_baselines.json
    python agent_baselines.py --summary  # the averages that Appendix L quotes, from the shipped json

The first form needs a GPU for the agent simulations (40,000 per network) and outputs_table/rebuttal_baselines.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "EPIDEMIC"))

import validation_cle as vc  # noqa: E402  (the paper's scoring code and networks)
import agent_based as ab  # noqa: E402  (the agent simulator of Table 11)
from greedy_rank1 import greedy_rank1  # noqa: E402
from rebuttal_baselines import N1_PLAN, N2_PLAN, greedy_mi_plugin, summarize  # noqa: E402

OUT = HERE / "outputs_table"
BMAX = max(vc.BUDGETS)
POOL_OFFSETS = (9000, 9001)


def score(A, w, S, ref, Xfit, X):
    return {"nmse_refit": vc.nmse_refit(A, w, Xfit, X), "mi_lyap": vc.mi(A, S, w),
            "mi_agents": vc.mi(A, ref, w)}


def rescore(sets, w, S, ref, Xfit, X):
    """Mean score over the draws of one configuration, at every budget."""
    return {B: summarize([score(order[:B], w, S, ref, Xfit, X) for order in sets]) for B in vc.BUDGETS}


def network_block(name, G, K, N_i, F, seed_p, mu, S, seed, paper, cle):
    t0 = time.time()
    w = N_i / N_i.sum()
    P = ab.commuter_classes(N_i, F)
    X = ab.agent_samples(P, seed_p, ab.N_TEST, seed)             # Table 11's test batch
    Xfit = ab.agent_samples(P, seed_p, ab.N_TEST, seed + 5000)   # Table 11's fitting batch
    ref = np.cov(X, rowvar=False)
    res = {"K": K, "paper_methods": {}, "cle_selected": {"n1": {}, "n2": {}},
           "agent_selected": {"n1": {}, "n2": {}}, "check": {}}

    # the paper's methods, rescored on these simulations (same RNG order as agent_based.py)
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

    # cle_selected: the sets of Table 12, chosen from CLE trajectories, scored on the agents
    for M in N1_PLAN:
        res["cle_selected"]["n1"][M] = rescore(cle["n1"][str(M)]["sets"], w, S, ref, Xfit, X)
    for T, b, q, _ in N2_PLAN:
        tag = f"T{T}_b{b}_q{q}"
        res["cle_selected"]["n2"][tag] = rescore(cle["n2"][tag]["sets"], w, S, ref, Xfit, X)

    # agent_selected: the same algorithms on simulations of the agent system
    pool = np.concatenate([ab.agent_samples(P, seed_p, ab.N_TEST, seed + s) for s in POOL_OFFSETS])
    prng = np.random.default_rng(seed + 777)
    for M, draws in N1_PLAN.items():
        perm = prng.permutation(len(pool))
        sets = [[int(a) for a in greedy_rank1(np.cov(pool[perm[d * M:(d + 1) * M]], rowvar=False), w, BMAX)]
                for d in range(draws)]
        res["agent_selected"]["n1"][M] = {**rescore(sets, w, S, ref, Xfit, X), "sets": sets}
    for T, b, q, draws in N2_PLAN:
        perm = prng.permutation(len(pool))
        sets = [[int(a) for a in greedy_mi_plugin(pool[perm[d * T:(d + 1) * T]], w, BMAX, b, q)[0]]
                for d in range(draws)]
        tag = f"T{T}_b{b}_q{q}"
        res["agent_selected"]["n2"][tag] = {**rescore(sets, w, S, ref, Xfit, X), "sets": sets}

    g = {B: round(res["paper_methods"][B]["greedy"]["nmse_refit"], 3) for B in vc.BUDGETS}
    c1 = {B: round(res["cle_selected"]["n1"][1000][B]["nmse_refit"]["mean"], 3) for B in vc.BUDGETS}
    c2 = {B: round(res["cle_selected"]["n2"]["T10000_b2_q10"][B]["nmse_refit"]["mean"], 3) for B in vc.BUDGETS}
    a1 = {B: round(res["agent_selected"]["n1"][1000][B]["nmse_refit"]["mean"], 3) for B in vc.BUDGETS}
    print(f"{name}: Greedy-CMI {g} | CLE Sample M=1000 {c1} | CLE GreedyMI T=1e4 {c2} | "
          f"agent Sample M=1000 {a1} | check {res['check']} | {time.time() - t0:.0f}s", flush=True)
    return res


def summary():
    """Mean relative error of every sampled variant against Greedy-CMI on the Lyapunov covariance."""
    r = json.load(open(OUT / "agent_baselines.json"))
    county = [n for n in r if n not in ("plan", "SIR synthetic")]
    greedy = lambda n, B: r[n]["paper_methods"][B]["greedy"]["nmse_refit"]
    for source in ("cle_selected", "agent_selected"):
        print(f"{source}: 12 county-network cases, then the synthetic network at B=4 and B=8")
        for kind in ("n1", "n2"):
            for key in r[county[0]][source][kind]:
                err = lambda n, B: r[n][source][kind][key][B]["nmse_refit"]["mean"]
                rel = [err(n, B) / greedy(n, B) - 1 for n in county for B in ("4", "8")]
                diff = [err(n, B) - greedy(n, B) for n in county for B in ("4", "8")]
                label = f"Sample M={key}" if kind == "n1" else f"GreedyMI {key}"
                print(f"  {label:24s} {100 * np.mean(rel):+5.0f}%, ahead by more than 0.005 in "
                      f"{sum(d < -0.005 for d in diff)} (at most {max(0.0, -min(diff)):.3f}) | synthetic "
                      + ", ".join(f"{err('SIR synthetic', B):.3f} against {greedy('SIR synthetic', B):.3f}"
                                  for B in ("4", "8")))


def main():
    if "--summary" in sys.argv:
        return summary()
    cle = json.load(open(OUT / "rebuttal_baselines.json"))
    paper = json.load(open(OUT / "agent_based.json"))
    res = {"plan": {"n1": N1_PLAN, "n2": N2_PLAN, "pool_offsets": POOL_OFFSETS}}
    res["SIR synthetic"] = network_block("SIR synthetic", *vc.synthetic_network(), seed=300,
                                         paper=paper.get("SIR synthetic"), cle=cle["SIR synthetic"])
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            res[name] = network_block(name, *vc.real_network(st.upper(), src), seed=400 + 10 * i + j,
                                      paper=paper.get(name), cle=cle[name])
    with open(OUT / "agent_baselines.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT / "agent_baselines.json")


if __name__ == "__main__":
    main()
