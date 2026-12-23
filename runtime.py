"""Wall-clock cost of the placement pipeline (Section 5, complexity paragraph).

1. The Lyapunov ODE on the Texas county network with commuting flux (K = 50), as in E2.
2. Greedy-CMI with rank-one updates on that covariance, for B = 25.
3. Greedy-CMI on a random K = 2000 covariance, for B = 50, to show the O(K^2) iterations.

    python runtime.py        # from experiments/, writes outputs_table/runtime.json

Times are medians and depend on the machine.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"


def median_time(f, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    import SYNTHETIC.SEIR.synthetic as syn
    from EPIDEMIC.real import build_real
    from greedy_rank1 import greedy_rank1

    with contextlib.redirect_stdout(io.StringIO()):
        G, K, N_i, F = build_real(state_abbr="TX", source="fred", scaling=0.05,
                                  data_dir=str(HERE / "data"), limit_k=50)
    deg = dict(G.degree()); seed = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed] = 0.01
    out = {}

    def lyap():
        with contextlib.redirect_stdout(io.StringIO()):
            out["S"] = syn.integrate(K, N_i, F, 0.3, 0.1, X0, 30.0)[2]
    t_lyap = median_time(lyap, 5)
    S, w = np.asarray(out["S"]), N_i / N_i.sum()
    t_greedy = median_time(lambda: greedy_rank1(S, w, 25), 20)

    rng = np.random.default_rng(0)
    K2 = 2000
    A = rng.normal(size=(K2, K2 // 2))
    S2 = A @ A.T / K2 + 0.1 * np.eye(K2)
    w2 = rng.random(K2); w2 /= w2.sum()
    t_big = median_time(lambda: greedy_rank1(S2, w2, 50), 3)

    res = {"K": K, "lyapunov_seconds": t_lyap, "greedy_B25_seconds": t_greedy,
           "greedy_K2000_B50_seconds": t_big, "sets_of_8_among_50": comb(50, 8)}
    print(res)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "runtime.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
