"""
lv_holdout.py: Lotka-Volterra placement scored on fresh trajectories
====================================================================

lv_placement_paper.py chooses every method's sensors under the covariance of 3000 simulated
trajectories and scores them under that same covariance. This script chooses the sensors in
exactly the same way, then scores them under the covariance of 10,000 fresh, independent
trajectories, so the score plays no role in the choice.

    python lv_holdout.py      # from SYNTHETIC/LV, about a minute on a CPU

Writes outputs_lv/paper/lv_holdout.json.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    import synthetic_lv as s  # noqa: E402

OUT = HERE / "outputs_lv" / "paper"
BUDGETS = (4, 8, 15)


def main():
    np.random.seed(0)                                       # as in lv_placement_paper.py
    G, K, N_i, A = s.build(K=30, seed=0)
    w = N_i / N_i.sum()
    Y, _, _ = s.simulate_lv(3000, K, A, t_star=s.T_STAR)
    Sig = s.empirical_cov(Y)
    ev = np.linalg.eigvalsh(Sig)
    if ev.min() < 1e-12:
        Sig += (1e-12 - ev.min()) * np.eye(K)
    vZ = float(w @ Sig @ w)

    # simulate_lv draws from its own generator, so a fresh seed is passed to it directly.
    # (np.random.seed has no effect on it: before this fix the hold-out reused seed 42.)
    Y2, _, _ = s.simulate_lv(10000, K, A, t_star=s.T_STAR, seed=12345)
    Sig2 = s.empirical_cov(Y2)
    vZ2 = float(w @ Sig2 @ w)
    big = [int(v) for v in np.argsort(-N_i)]

    res = {"cov_rel_frobenius_difference": float(np.linalg.norm(Sig2 - Sig) / np.linalg.norm(Sig2)), "budgets": {}}
    for B in BUDGETS:
        sets = {"greedy": s.greedy(K, Sig, w, B)[0],
                "highvar": s.high_var_bl(K, Sig, w, B, vZ)[0],
                "degree": s.degree_bl(G, K, Sig, w, B, vZ)[0],
                "betweenness": s.betweenness_bl(G, K, Sig, w, B, vZ)[0],
                "pop": big[:B]}
        fresh = {k: float(s.mi(set(v), Sig2, K, w, vZ2)) for k, v in sets.items()}
        rng = np.random.default_rng(7)
        fresh["random"] = float(np.mean([s.mi(set(rng.permutation(K)[:B].tolist()), Sig2, K, w, vZ2)
                                         for _ in range(400)]))
        in_sample = float(s.mi(set(sets["greedy"]), Sig, K, w, vZ))
        best_other = max(fresh[k] for k in ("highvar", "degree", "betweenness", "random"))
        res["budgets"][str(B)] = {"fresh_mi": fresh, "greedy_in_sample_mi": in_sample,
                                  "greedy_loss_vs_in_sample": 1 - fresh["greedy"] / in_sample,
                                  "greedy_over_best_var_cent_random": fresh["greedy"] / best_other,
                                  "pop_over_greedy": fresh["pop"] / fresh["greedy"]}
        r = res["budgets"][str(B)]
        print(f"B={B:2d}: greedy {fresh['greedy']:.3f} (in-sample {in_sample:.3f}, loss {r['greedy_loss_vs_in_sample']:.1%}), "
              f"{r['greedy_over_best_var_cent_random']:.2f}x the best variance/centrality/random baseline, "
              f"population-weighted {r['pop_over_greedy']:.3f}x greedy")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "lv_holdout.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {OUT / 'lv_holdout.json'}")


if __name__ == "__main__":
    main()
