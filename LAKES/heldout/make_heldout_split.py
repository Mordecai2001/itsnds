"""
make_heldout_split.py — held-out-years version of the lake experiment
=====================================================================

The lake G-NCovE in the paper is trained and tested on day-of-year windows drawn from the
same 1981 to 2024 record, so it can only show that the model learns that record's seasonal
covariance. This script builds the split that tests transfer to unseen years.

Split: every third year from 1983 (1983, 1986, ..., 2022) is held out for testing, and the
other years are used for training. An interleaved split is used because a time-ordered one
is meaningless here: ten of the 21 lakes start between 2001 and 2017, and before that the
gap filling holds them flat, so an early training period would never see them move.

Nothing about the test years leaks into training: the day-of-year climatology, the per-lake
mean and standard deviation, and the correlation graph are all recomputed from training
rows only, and then applied to every row.

    python make_heldout_split.py      # from experiments/LAKES/heldout, needs the processed panel

Writes data/train_lakes.npz (training rows only, in the format ncov_lakes.py reads) and
data/full_lakes.npz (every row, with the year, the test mask, and the degree and
betweenness rankings of the training graph used by the placement baselines).
"""
from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prep_lake_temperatures import build_corr_graph, normalized_adjacency  # noqa: E402

SRC = HERE.parent / "output_lakes" / "data" / "processed_lakes.npz"
OUT = HERE / "data"
KNN = 4
FIRST_TEST_YEAR, TEST_EVERY = 1983, 3


def main():
    d = np.load(SRC, allow_pickle=True)
    raw = d["raw_temperature"].astype(np.float64)       # gap-filled daily temperatures
    dates = d["dates"].astype(str)
    doy = d["doy"].astype(np.int16)
    year = np.array([int(s[:4]) for s in dates])
    lake_ids = d["lake_ids"]
    weights = d["weights"].astype(np.float32)
    K = raw.shape[1]

    test_years = sorted(y for y in set(year.tolist())
                        if y >= FIRST_TEST_YEAR and (y - FIRST_TEST_YEAR) % TEST_EVERY == 0)
    is_test = np.isin(year, test_years)
    tr = ~is_test
    print(f"{len(set(year.tolist()))} years, {len(test_years)} held out: {test_years}")
    print(f"rows: {tr.sum()} train, {is_test.sum()} test")

    # Day-of-year climatology from training rows only.
    clim = np.full((367, K), np.nan)
    for t in range(1, 367):
        m = tr & (doy == t)
        if m.any():
            clim[t] = raw[m].mean(axis=0)
    for t in range(1, 367):                              # day 366 only exists in leap years
        if np.isnan(clim[t]).any():
            clim[t] = clim[t - 1] if t > 1 else clim[2]
    anom = raw - clim[doy]
    mu = anom[tr].mean(axis=0)
    sd = anom[tr].std(axis=0)
    sd[sd == 0] = 1.0
    X = ((anom - mu) / sd).astype(np.float32)

    A = build_corr_graph(X[tr], KNN)
    adj = normalized_adjacency(A)
    G = nx.from_numpy_array((A > 0).astype(int))
    btw = nx.betweenness_centrality(G)
    deg_rank = np.array(sorted(range(K), key=lambda v: -G.degree(v)))
    btw_rank = np.array(sorted(range(K), key=lambda v: -btw[v]))
    print(f"training graph: {G.number_of_edges()} undirected edges")

    OUT.mkdir(parents=True, exist_ok=True)
    common = dict(lake_ids=lake_ids, A=A.astype(np.float32), adj=adj.astype(np.float32),
                  weights=weights)
    np.savez_compressed(OUT / "train_lakes.npz", X=X[tr], doy=doy[tr], dates=dates[tr], **common)
    np.savez_compressed(OUT / "full_lakes.npz", X=X, doy=doy, dates=dates, year=year,
                        is_test=is_test, test_years=np.array(test_years),
                        deg_rank=deg_rank, btw_rank=btw_rank, **common)
    print(f"wrote {OUT / 'train_lakes.npz'} and {OUT / 'full_lakes.npz'}")


if __name__ == "__main__":
    main()
