"""Convex-relaxation baseline (Joshi and Boyd 2009, adapted to the ITSNDS criterion).

Joshi and Boyd relax sensor selection to weights z in [0, 1] with sum z = B. For ITSNDS the
natural relaxed criterion is the posterior variance of Z when node i is observed with noise of
variance r_i / z_i:
    f(z) = w^T (Sigma^{-1} + diag(z / r))^{-1} w,
which is convex in z. We take r_i = 0.01 Sigma_ii, minimize f by Frank-Wolfe, keep the B largest
weights, and score that set exactly like every other method in Table 1: the exact mutual
information I(X_A; Z) under the scoring covariance (for the lakes, the relaxation sees the 50-day
sample covariance and the set is scored under the held-out reference, as in E4).

    python convex_baseline.py        # from experiments/, writes outputs_table/convex_baseline.json
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
import theory_gamma as tg
import validation_cle as vc

ETA, BUDGETS = 0.01, (4, 8)


def _post(Rt, w, d):
    M = np.eye(Rt.shape[1]) + Rt.T @ (d[:, None] * Rt)
    u = Rt.T @ w
    x = np.linalg.solve(M, u)
    return float(u @ x), Rt @ x


def relaxed_set(S, w, B, iters=2000):
    lam, V = np.linalg.eigh((S + S.T) / 2)
    Rt = V * np.sqrt(np.clip(lam, 0, None))           # S = Rt Rt^T
    r = ETA * np.clip(np.diag(S), 1e-300, None)
    K = len(w)
    z = np.full(K, B / K)
    for t in range(iters):
        f, Pw = _post(Rt, w, z / r)
        g = -(Pw ** 2) / r
        s = np.zeros(K); s[np.argsort(g)[:B]] = 1.0
        if g @ (z - s) <= 1e-10 * f:
            break
        steps = [2.0 / (t + 2), 0.5, 0.25, 0.1, 0.05, 0.01]
        vals = [_post(Rt, w, (z + a * (s - z)) / r)[0] for a in steps]
        if min(vals) < f:
            z = z + steps[int(np.argmin(vals))] * (s - z)
    return [int(i) for i in np.argsort(-z)[:B]]


def mi(A, S, w):
    return vc.mi(A, S, w)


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
        res[name] = {}
        for B in BUDGETS:
            g, c = mi(vc.greedy_cmi(S, w, B), S, w), mi(relaxed_set(S, w, B), S, w)
            res[name][B] = {"greedy": g, "convex": c, "ratio": c / g}
        print(name, res[name], flush=True)
    # lakes: same 50 query days and split as validation_cle.lake_row
    import torch
    sys.path.insert(0, str(HERE / "LAKES"))
    from ncov_lakes import Config, cyclic_doy_distance
    H = HERE / "LAKES" / "heldout"
    d = np.load(H / "data" / "full_lakes.npz", allow_pickle=True)
    X, doy = d["X"].astype(np.float64), d["doy"].astype(np.int16)
    is_test, year = d["is_test"].astype(bool), d["year"].astype(int)
    w = d["weights"].astype(np.float64); w = w / w.sum()
    ck = torch.load(sorted(glob.glob(str(H / "out" / "models" / "lake_gncove_*.pt")))[-1],
                    map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    rng = np.random.default_rng(2026 + 1)
    vals, tries = {B: {"greedy": [], "convex": []} for B in BUDGETS}, 0
    while len(vals[BUDGETS[0]]["greedy"]) < 50 and tries < 1000:
        tries += 1
        c = int(rng.integers(1, 367))
        win = max(1, int(round(cfg.base_window_days * 1.0)))
        te = np.flatnonzero(is_test & (cyclic_doy_distance(doy, c) <= win))
        if len(te) < 150:
            continue
        perm = rng.permutation(te)
        inp, ref = perm[:50], perm[50:]
        rng.permutation(ref); rng.permutation(np.unique(year[ref]))
        Rf, E = np.cov(X[ref], rowvar=False), np.cov(X[inp], rowvar=False)
        for B in BUDGETS:
            vals[B]["greedy"].append(mi(vc.greedy_cmi(E, w, B), Rf, w))
            vals[B]["convex"].append(mi(relaxed_set(E, w, B), Rf, w))
    res["Lakes"] = {B: {"greedy": float(np.mean(v["greedy"])), "convex": float(np.mean(v["convex"])),
                        "ratio": float(np.mean(v["convex"]) / np.mean(v["greedy"]))} for B, v in vals.items()}
    print("Lakes", res["Lakes"])
    ratios = [res[k][B]["ratio"] for k in res for B in BUDGETS]
    res["summary"] = {"ratio_min": min(ratios), "ratio_max": max(ratios)}
    print("summary", res["summary"])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "convex_baseline.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
