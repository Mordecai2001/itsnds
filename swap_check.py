"""Local optimality of Greedy-CMI at B = 8 (Section 6.2).

Exhaustive search is out of reach at B = 8 (about 5e8 sets of 8 among 50 nodes), so this script
checks a weaker certificate: whether any single swap, removing one chosen node and adding one
unchosen node, raises R^2 of the greedy set. It uses the covariances of Table 1 (theory_gamma.py):
the Lyapunov covariance for the SIR networks, 3000 trajectories for Lotka-Volterra, and the
held-out reference covariance of each lake query day.

    python swap_check.py        # from experiments/, writes outputs_table/swap_check.json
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
import theory_gamma as tg

B = 8


def best_swap(S, w, A):
    """Largest relative gain in R^2 over all single swaps of the set A."""
    base = tg.r2(A, S, w)
    K, best = S.shape[0], 0.0
    for i in range(len(A)):
        rest = A[:i] + A[i + 1:]
        for v in range(K):
            if v in A:
                continue
            best = max(best, tg.r2(rest + [v], S, w) / base - 1.0)
    return best


def main():
    systems = {}
    with contextlib.redirect_stdout(io.StringIO()):
        systems["SIR synthetic"] = tg.synthetic_sir()
        for st in ("GA", "IA", "TX"):
            for src in ("facebook", "fred"):
                systems[f"SIR {st} {src}"] = tg.real_network(st, src)
        systems["Lotka-Volterra"] = tg.lotka_volterra()
    res = {}
    for name, (S, w) in systems.items():
        A = list(tg.greedy(S, w, B))
        g = best_swap(S, w, A)
        res[name] = {"best_swap_gain": g, "swap_optimal": bool(g <= 1e-9)}
        print(name, res[name], flush=True)
    refs, w = tg.lake_references()
    gains = [best_swap(S, w, list(tg.greedy(S, w, B))) for S in refs]
    res["Lakes"] = {"days": len(gains), "swap_optimal_days": int(sum(g <= 1e-9 for g in gains)),
                    "max_gain": float(max(gains)), "median_gain": float(np.median(gains))}
    print("Lakes", res["Lakes"])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "swap_check.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
