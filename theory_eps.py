"""Relative spectral error of the covariances used for placement (Section 6.3).

For an estimate S_hat of a reference S_star, eps = || S_star^{-1/2} S_hat S_star^{-1/2} - I ||_2,
the quantity in Lemma 6.4, Corollary 6.5 and Theorem 6.6, which need eps < 1.

1. SIR networks: the Lyapunov covariance (the one Greedy-CMI optimises) against the sample
   covariance of 10,000 CLE trajectories, built exactly as in validation_cle.py.
2. Lakes: the sample covariance of the 50 input days against the held-out reference covariance,
   over the same 50 query days as validation_cle.py's lake row.

    python theory_eps.py        # from experiments/, writes outputs_table/theory_eps.json (GPU recommended)
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
import validation_cle as vc


def stats(S_hat, S_star):
    Li = np.linalg.inv(np.linalg.cholesky(S_star))
    M = Li @ S_hat @ Li.T
    lam = np.linalg.eigvalsh((M + M.T) / 2)
    eps = float(np.max(np.abs(lam - 1)))
    return {"eps": eps, "rho": (1 + eps) / (1 - eps) if eps < 1 else None,
            "lam_min": float(lam.min()), "lam_max": float(lam.max()),
            "rel_frobenius": float(np.linalg.norm(S_hat - S_star) / np.linalg.norm(S_star))}


def lakes():
    sys.path.insert(0, str(HERE / "LAKES"))
    from ncov_lakes import Config, cyclic_doy_distance
    H = HERE / "LAKES" / "heldout"
    d = np.load(H / "data" / "full_lakes.npz", allow_pickle=True)
    X, doy = d["X"].astype(np.float64), d["doy"].astype(np.int16)
    is_test, year = d["is_test"].astype(bool), d["year"].astype(int)
    ck = torch.load(sorted(glob.glob(str(H / "out" / "models" / "lake_gncove_*.pt")))[-1],
                    map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    rng = np.random.default_rng(2026 + 1)          # the query sequence of validation_cle.lake_row
    rows, tries = [], 0
    while len(rows) < 50 and tries < 1000:
        tries += 1
        c = int(rng.integers(1, 367))
        win = max(1, int(round(cfg.base_window_days * 1.0)))
        te = np.flatnonzero(is_test & (cyclic_doy_distance(doy, c) <= win))
        if len(te) < 50 + max(50, 100):
            continue
        perm = rng.permutation(te)
        inp, ref = perm[:50], perm[50:]
        rng.permutation(ref); rng.permutation(np.unique(year[ref]))
        rows.append(stats(np.cov(X[inp], rowvar=False), np.cov(X[ref], rowvar=False)))
    eps = np.array([r["eps"] for r in rows])
    return {"queries": len(rows), "eps_min": float(eps.min()), "eps_median": float(np.median(eps)),
            "eps_max": float(eps.max())}


def main():
    res = {}
    G, K, N_i, F, sp, mu, S = vc.synthetic_network()
    res["SIR synthetic"] = stats(S, np.cov(vc.cle_test(K, N_i, F, sp, 100), rowvar=False))
    print("SIR synthetic", res["SIR synthetic"], flush=True)
    for i, st in enumerate(("ga", "ia", "tx")):
        for j, src in enumerate(("facebook", "fred")):
            name = f"SIR {st.upper()} {src}"
            G, K, N_i, F, sp, mu, S = vc.real_network(st.upper(), src)
            X = vc.cle_test(K, N_i, F, sp, 200 + 10 * i + j)   # validation_cle.py's test seed
            res[name] = stats(S, np.cov(X, rowvar=False))
            print(name, res[name], flush=True)
    res["Lakes"] = lakes()
    print("Lakes", res["Lakes"])
    sir = [v["eps"] for k, v in res.items() if k.startswith("SIR")]
    res["summary"] = {"sir_eps_min": min(sir), "sir_eps_max": max(sir),
                      "lakes_eps_min": res["Lakes"]["eps_min"]}
    print("summary", res["summary"])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "theory_eps.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
