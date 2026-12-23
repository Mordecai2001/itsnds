"""
robustness_real.py: does the E2 ranking depend on the seed county or the horizon?
==================================================================================

E2 seeds each county network in its lowest-degree county and uses t* = 30 days. This script
repeats the placement on all six networks with five seeds (the paper's county, the most
populous county and three random counties) and three horizons (20, 30 and 40 days), and checks
whether Greedy-CMI is best or tied against the high-variance, degree, betweenness, population
and random baselines at B = 4 and B = 8. The random baseline averages 100 placements.

    python EPIDEMIC/robustness_real.py     # from experiments/, about five minutes on a CPU

Writes outputs_table/robustness_real.json.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
with contextlib.redirect_stdout(io.StringIO()):
    from EPIDEMIC.real import build_real          # noqa: E402
    import SYNTHETIC.SEIR.synthetic as S          # noqa: E402

BETA, GAMMA, BUDGETS, HORIZONS = 0.30, 0.10, (4, 8), (20, 30, 40)


def main():
    os.chdir(ROOT)
    rows = []
    for src in ("fred", "facebook"):
        for st in ("GA", "IA", "TX"):
            with contextlib.redirect_stdout(io.StringIO()):
                G, K, N, F = build_real(st, src, 0.05, "data", 50)
            w = N / N.sum()
            deg = dict(G.degree())
            rng = np.random.default_rng(0)
            seeds = {"paper (lowest degree)": min(deg, key=deg.get), "most populous": int(np.argmax(N))}
            for j, v in enumerate(rng.choice(K, 3, replace=False)):
                seeds[f"random {j}"] = int(v)
            for sname, sp in seeds.items():
                for T in HORIZONS:
                    X0 = np.zeros(K); X0[sp] = 0.01
                    with contextlib.redirect_stdout(io.StringIO()):
                        _, _, Sig, _, _ = S.integrate(K, N, F, BETA, GAMMA, X0, T)
                    vZ = float(w @ Sig @ w)
                    rec = {"network": f"{src}_{st.lower()}", "seed": sname, "seed_index": int(sp), "t_star": T}
                    for B in BUDGETS:
                        g = float(S.greedy(K, Sig, w, B)[1])
                        base = {"highvar": S.high_var_bl(K, Sig, w, B, vZ)[1],
                                "degree": S.degree_bl(G, K, Sig, w, B, vZ)[1],
                                "betweenness": S.betweenness_bl(G, K, Sig, w, B, vZ)[1],
                                "pop": S.pop_bl(K, N, Sig, w, B, vZ)[1],
                                "random": S.rand_bl(K, Sig, w, B, vZ, n=100)[0]}
                        best = max(base, key=base.get)
                        rec[f"B{B}"] = {"greedy": g, "best_baseline": best, "best_baseline_mi": float(base[best]),
                                        "greedy_best_or_tied": bool(g >= base[best] - 1e-12)}
                    rows.append(rec)
            print(f"{src}_{st.lower()} done", flush=True)
    summary = {f"B{B}": {"greedy_best_or_tied": sum(r[f"B{B}"]["greedy_best_or_tied"] for r in rows),
                         "configurations": len(rows)} for B in BUDGETS}
    for B in BUDGETS:
        s = summary[f"B{B}"]
        print(f"B={B}: Greedy-CMI best or tied in {s['greedy_best_or_tied']}/{s['configurations']} configurations")
    os.makedirs("outputs_table", exist_ok=True)
    with open(os.path.join("outputs_table", "robustness_real.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print("wrote outputs_table/robustness_real.json")


if __name__ == "__main__":
    main()
