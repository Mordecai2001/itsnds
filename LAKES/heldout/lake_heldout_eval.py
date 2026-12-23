"""
lake_heldout_eval.py — evaluate the lake G-NCovE on years it never saw
======================================================================

Run after make_heldout_split.py and after ncov_lakes.py has trained on data/train_lakes.npz.

A query is a day of the year d and a window scale s (half-width 21 s days). For each query:

  * the M input days are drawn from the HELD-OUT years inside the window;
  * the reference covariance is the covariance of all the other held-out days in the window
    (the input days are excluded, so no estimator is scored on data it was given);
  * the estimators are
      G-NCovE      the model trained on the training years, fed the M held-out days
      Empirical    the sample covariance of the same M days
      Ledoit-Wolf  the shrunk covariance of the same M days
      Climatology  the covariance of every TRAINING-year day in the same window. This is the
                   strong baseline: a practitioner with the historical record would use it,
                   and it needs no model at all.

Covariance error is the relative Frobenius norm against the reference. Placement runs
Greedy-CMI (B = 8) on each estimate and scores every set under the reference covariance,
next to high-variance, degree, betweenness and random baselines.

The reference itself is noisy. About 89% of the variance in a seasonal window is
between-year offset (a warm year moves every lake together), so the window covariance is
effectively estimated from the 14 held-out years, not from the hundreds of days. The script
reports two noise floors: the disagreement between two random halves of the reference days
(which share years, so it understates the noise) and between the reference days of two
disjoint halves of the held-out years (which is the floor for any estimator built on years
other than the reference's).

    python lake_heldout_eval.py       # writes results/heldout_results.json
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # ncov_lakes.py lives one level up, in LAKES/
sys.path.insert(0, str(HERE.parent.parent))  # greedy_rank1.py lives in experiments/
from greedy_rank1 import greedy_rank1  # noqa: E402
from ncov_lakes import Config, LakeGNCovE, cyclic_doy_distance  # noqa: E402
FULL = HERE / "data" / "full_lakes.npz"
OUT = HERE / "results"
SEED = 2026
M_LIST = [25, 50, 100, 200]
N_FID = 50            # valid queries per M for the fidelity table
N_PLACE = 50          # query days for placement
M_PLACE = 50
BUDGET = 8
MIN_REF = 100         # the reference must keep at least this many held-out days


def cov(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / max(X.shape[0] - 1, 1)


def ledoit_wolf(X):
    try:
        from sklearn.covariance import LedoitWolf
        return LedoitWolf().fit(X).covariance_
    except ImportError:  # same estimator written out, so the run never dies on a missing package
        n, p = X.shape
        Xc = X - X.mean(axis=0)
        S = Xc.T @ Xc / n
        mu = np.trace(S) / p
        F = mu * np.eye(p)
        d2 = np.sum((S - F) ** 2)
        b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in Xc) / n ** 2
        b2 = min(b2, d2)
        return (b2 / d2) * F + (1 - b2 / d2) * S if d2 > 0 else S


def rel_err(P, T):
    return float(np.linalg.norm(P - T) / max(np.linalg.norm(T), 1e-12))


def schur_var(A_set, Sig, w):
    K = Sig.shape[0]
    Ai = sorted(set(A_set))
    Ui = [i for i in range(K) if i not in set(Ai)]
    if not Ui:
        return 1e-20
    wU = w[Ui]
    if not Ai:
        return float(wU @ Sig[np.ix_(Ui, Ui)] @ wU)
    Sc = Sig[np.ix_(Ui, Ui)] - Sig[np.ix_(Ui, Ai)] @ np.linalg.pinv(Sig[np.ix_(Ai, Ai)]) @ Sig[np.ix_(Ai, Ui)]
    return float(wU @ (0.5 * (Sc + Sc.T)) @ wU)


def mi(A_set, Sig, w, vZ):
    return 0.5 * np.log(max(vZ, 1e-20) / max(schur_var(A_set, Sig, w), 1e-20))


def greedy_order(Sig, w, B):
    """Greedy-CMI order, with the O(K^2)-per-iteration rank-one update of Section 5."""
    return greedy_rank1(Sig, w, B)


def curve(order, Sig, w, vZ):
    return [0.0] + [mi(order[:b], Sig, w, vZ) for b in range(1, BUDGET + 1)]


def main():
    t0 = time.time()
    d = np.load(FULL, allow_pickle=True)
    X = d["X"].astype(np.float64)
    doy = d["doy"].astype(np.int16)
    is_test = d["is_test"].astype(bool)
    year = d["year"].astype(int)
    w = d["weights"].astype(np.float64)
    w = w / w.sum()
    K = X.shape[1]
    deg_rank, btw_rank = list(d["deg_rank"]), list(d["btw_rank"])
    adj = torch.tensor(d["adj"].astype(np.float32))

    ckpts = sorted(glob.glob(str(HERE / "out" / "models" / "lake_gncove_*.pt")))
    ck = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    model = LakeGNCovE(K, cfg.embed_dim, cfg.hidden_dim, cfg.gcn_dim, cfg.diag_init)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"checkpoint {Path(ckpts[-1]).name}, best val loss {ck['best_val']:.4f}")
    print(f"held-out years {list(d['test_years'])}")

    def gncove(Xin, center, scale):
        with torch.no_grad():
            C, _ = model(torch.tensor(Xin[None], dtype=torch.float32),
                         torch.tensor([center / 366.0], dtype=torch.float32),
                         torch.tensor([scale], dtype=torch.float32), adj)
        return C.squeeze(0).numpy().astype(np.float64)

    def query(center, scale, M, rng):
        win = max(1, int(round(cfg.base_window_days * scale)))
        dist = cyclic_doy_distance(doy, center)
        te = np.flatnonzero(is_test & (dist <= win))
        tr = np.flatnonzero(~is_test & (dist <= win))
        if len(te) < M + max(M, MIN_REF):
            return None
        perm = rng.permutation(te)
        inp, ref = perm[:M], perm[M:]
        half = rng.permutation(ref)
        yrs = rng.permutation(np.unique(year[ref]))
        ya = np.isin(year[ref], yrs[: len(yrs) // 2])
        return dict(
            ref=cov(X[ref]),
            gncove=gncove(X[inp], center, scale),
            empirical=cov(X[inp]),
            ledoit_wolf=ledoit_wolf(X[inp]),
            climatology=cov(X[tr]),
            floor=rel_err(cov(X[half[: len(half) // 2]]), cov(X[half[len(half) // 2:]])),
            floor_years=rel_err(cov(X[ref[ya]]), cov(X[ref[~ya]])),
            n_ref=len(ref), n_train=len(tr),
        )

    methods = ["gncove", "empirical", "ledoit_wolf", "climatology"]
    res = {"K": K, "test_years": [int(y) for y in d["test_years"]],
           "checkpoint": Path(ckpts[-1]).name, "best_val": float(ck["best_val"]),
           "fidelity": {}, "placement": {}}

    # 1. Covariance error against the held-out reference.
    rng = np.random.default_rng(SEED)
    for M in M_LIST:
        errs = {m: [] for m in methods}
        floors, floors_y, nref, tries = [], [], [], 0
        while len(floors) < N_FID and tries < 20 * N_FID:
            tries += 1
            c = int(rng.integers(1, 367))
            s = float(np.exp(rng.uniform(np.log(cfg.scale_min), np.log(cfg.scale_max))))
            q = query(c, s, M, rng)
            if q is None:
                continue
            for m in methods:
                errs[m].append(rel_err(q[m], q["ref"]))
            floors.append(q["floor"])
            floors_y.append(q["floor_years"])
            nref.append(q["n_ref"])
        e = {m: np.array(v) for m, v in errs.items()}
        res["fidelity"][M] = {
            "n_queries": len(floors),
            "ref_days_median": float(np.median(nref)),
            "ref_half_split_disagreement": float(np.mean(floors)),
            "ref_year_split_disagreement": float(np.mean(floors_y)),
            "ref_year_split_disagreement_median": float(np.median(floors_y)),
            **{m: {"mean": float(e[m].mean()), "std": float(e[m].std()), "median": float(np.median(e[m]))}
               for m in methods},
            "gncove_beats_climatology": float(np.mean(e["gncove"] < e["climatology"])),
            "gncove_beats_empirical": float(np.mean(e["gncove"] < e["empirical"])),
        }
        f = res["fidelity"][M]
        print(f"M={M:3d} ({f['n_queries']} queries, ref ~{f['ref_days_median']:.0f} days, "
              f"day-split {f['ref_half_split_disagreement']*100:.1f}%, "
              f"year-split {f['ref_year_split_disagreement']*100:.1f}%) | "
              + " | ".join(f"{m} {f[m]['mean']*100:5.1f}%" for m in methods)
              + f" | G-NCovE beats climatology on {f['gncove_beats_climatology']*100:.0f}%")

    # 2. Placement, scored under the held-out reference.
    rng = np.random.default_rng(SEED + 1)
    names = ["oracle", *methods, "high_variance", "degree", "betweenness", "random"]
    curves = {n: [] for n in names}
    tries = 0
    while len(curves["oracle"]) < N_PLACE and tries < 20 * N_PLACE:
        tries += 1
        c = int(rng.integers(1, 367))
        q = query(c, 1.0, M_PLACE, rng)
        if q is None:
            continue
        R = q["ref"]
        vZ = float(w @ R @ w)
        orders = {"oracle": greedy_order(R, w, BUDGET)}
        for m in methods:
            orders[m] = greedy_order(q[m], w, BUDGET)
        orders["high_variance"] = list(np.argsort(-np.diag(q["empirical"]))[:BUDGET])
        orders["degree"] = deg_rank[:BUDGET]
        orders["betweenness"] = btw_rank[:BUDGET]
        for n, o in orders.items():
            curves[n].append(curve(o, R, w, vZ))
        rr = np.random.default_rng(10_000 + tries)
        curves["random"].append(list(np.mean(
            [curve(list(rr.permutation(K)[:BUDGET]), R, w, vZ) for _ in range(100)], axis=0)))
    C = {n: np.array(v) for n, v in curves.items()}
    at_b = {n: float(C[n][:, BUDGET].mean()) for n in names}
    ratio = {n: C[n][:, BUDGET] / C["oracle"][:, BUDGET] for n in names}
    res["placement"] = {
        "n_queries": int(C["oracle"].shape[0]), "M": M_PLACE, "budget": BUDGET,
        "mi_at_B_mean": at_b,
        "frac_of_oracle_at_B_mean": {n: float(ratio[n].mean()) for n in names},
        "frac_of_oracle_at_B_min": {n: float(ratio[n].min()) for n in names},
        "gncove_beats_climatology_at_B": float(np.mean(C["gncove"][:, BUDGET] > C["climatology"][:, BUDGET])),
        "mean_curves": {n: [float(x) for x in C[n].mean(axis=0)] for n in names},
    }
    print(f"\nPlacement over {C['oracle'].shape[0]} held-out query days, B={BUDGET}, M={M_PLACE}:")
    for n in names:
        print(f"  {n:<13} {at_b[n]:.4f} nats  mean {ratio[n].mean()*100:5.1f}% of oracle, "
              f"worst {ratio[n].min()*100:5.1f}%")
    print(f"  G-NCovE above climatology on {res['placement']['gncove_beats_climatology_at_B']*100:.0f}% of days")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "heldout_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {OUT / 'heldout_results.json'} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
