"""
between_year_share.py: how much of a window's variance comes from differences between years
==========================================================================================

E4 and the lake appendix state that the per-year means of the anomalies explain about 90% of
their variance within a window. For 200 random query days on the full record, this takes the
days within 21 days of the query (circular day of year), and reports the share of the anomaly
variance explained by the per-year means, pooled over lakes and for Z, the mean anomaly.

    python between_year_share.py      # from LAKES/heldout, after make_heldout_split.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_QUERIES, HALF_WIDTH, SEED = 200, 21, 0


def main():
    d = np.load(HERE / "data" / "full_lakes.npz", allow_pickle=True)
    X, doy, year = d["X"].astype(np.float64), d["doy"].astype(int), d["year"].astype(int)
    rng = np.random.default_rng(SEED)
    pooled, z_share = [], []
    for q in rng.integers(1, 366, size=N_QUERIES):
        dist = np.minimum(np.abs(doy - q), 365 - np.abs(doy - q))
        m = dist <= HALF_WIDTH
        Xw, yw = X[m], year[m]
        ybar = np.zeros_like(Xw)
        for y in np.unique(yw):
            k = yw == y
            ybar[k] = Xw[k].mean(axis=0)
        grand = Xw.mean(axis=0)
        pooled.append(((ybar - grand) ** 2).sum() / ((Xw - grand) ** 2).sum())
        z, zb = Xw.mean(axis=1), ybar.mean(axis=1)
        z_share.append(((zb - z.mean()) ** 2).sum() / ((z - z.mean()) ** 2).sum())
    res = {"n_queries": N_QUERIES, "half_width_days": HALF_WIDTH,
           "pooled_mean": float(np.mean(pooled)), "pooled_median": float(np.median(pooled)),
           "z_mean": float(np.mean(z_share)), "z_median": float(np.median(z_share))}
    print(f"between-year share, all lakes pooled: mean {res['pooled_mean']:.3f}, median {res['pooled_median']:.3f}")
    print(f"between-year share of Var(Z):          mean {res['z_mean']:.3f}, median {res['z_median']:.3f}")
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "between_year_share.json", "w") as f:
        json.dump(res, f, indent=2)
    print("wrote results/between_year_share.json")


if __name__ == "__main__":
    main()
