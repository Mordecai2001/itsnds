"""
prep_lake_temperatures.py
=========================
Prepare a lake-temperature system for G-NCovE.

Input format
------------
A long CSV with at least:
    lake_id,date,temp_c
Optional columns:
    lat,lon,area_km2

The script pivots the data to a dense time x lake matrix, optionally converts
raw temperature to seasonal anomalies, builds a lake graph, and saves a compact
NPZ consumed by ncov_lakes.py and ncov_eval_lakes.py.

Examples
--------
# Smoke-test synthetic lake dataset
python prep_lake_temperatures.py --make-demo --out-dir lake_demo

# Real lake CSV with coordinate kNN graph
python prep_lake_temperatures.py \
  --input lake_temps.csv \
  --lake-col lake_id --date-col date --temp-col temp_c \
  --lat-col lat --lon-col lon --area-col area_km2 \
  --top-k 25 --graph-mode knn --knn 4 \
  --out-dir output_lakes/data

# If you already have a hydrologic edge list
python prep_lake_temperatures.py \
  --input lake_temps.csv --edge-csv lake_edges.csv --graph-mode edges \
  --out-dir output_lakes/data
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def _cyclic_distance(a: np.ndarray, b: np.ndarray, period: int = 366) -> np.ndarray:
    d = np.abs(a - b)
    return np.minimum(d, period - d)


def make_demo_csv(out_dir: Path, n_lakes: int = 14, n_years: int = 8, seed: int = 7) -> Path:
    """Create a small correlated lake-temperature panel for smoke testing."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    lake_ids = [f"lake_{i:02d}" for i in range(n_lakes)]
    lat = 43.0 + rng.normal(0, 0.35, size=n_lakes)
    lon = -89.5 + rng.normal(0, 0.35, size=n_lakes)
    depth = rng.uniform(3.0, 35.0, size=n_lakes)
    area = np.exp(rng.uniform(np.log(0.3), np.log(15.0), size=n_lakes))

    dates = pd.date_range("2015-01-01", periods=365 * n_years, freq="D")
    t = np.arange(len(dates))
    annual = 12.0 + 12.0 * np.sin(2 * np.pi * (t - 105) / 365.0)
    weather = np.zeros(len(dates))
    eps = rng.normal(0, 1.2, len(dates))
    for i in range(1, len(dates)):
        weather[i] = 0.92 * weather[i - 1] + eps[i]

    rows = []
    for j, lake in enumerate(lake_ids):
        depth_lag = 4.0 * np.log1p(depth[j])
        amp = 10.5 - 0.12 * depth[j]
        local = np.zeros(len(dates))
        local_eps = rng.normal(0, 0.55 + 0.02 * depth[j], len(dates))
        for i in range(1, len(dates)):
            local[i] = 0.82 * local[i - 1] + local_eps[i]
        temp = (
            12.0
            + amp * np.sin(2 * np.pi * (t - 105 - depth_lag) / 365.0)
            + 0.7 * weather
            + local
            + rng.normal(0, 0.25, len(dates))
        )
        # Add light missingness to exercise interpolation.
        keep = rng.random(len(dates)) > 0.04
        for d, y in zip(dates[keep], temp[keep]):
            rows.append(
                {
                    "lake_id": lake,
                    "date": d.strftime("%Y-%m-%d"),
                    "temp_c": float(y),
                    "lat": float(lat[j]),
                    "lon": float(lon[j]),
                    "area_km2": float(area[j]),
                    "mean_depth_m": float(depth[j]),
                }
            )

    path = out_dir / "demo_lake_temperatures.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote demo raw CSV: {path}")
    return path


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_knn_graph(meta: pd.DataFrame, lake_ids: Iterable[str], k: int, lat_col: str, lon_col: str) -> np.ndarray:
    meta = meta.set_index("lake_id").loc[list(lake_ids)]
    lat = meta[lat_col].to_numpy(float)
    lon = meta[lon_col].to_numpy(float)
    K = len(lake_ids)
    dist = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        dist[i] = haversine_km(lat[i], lon[i], lat, lon)
    A = np.zeros((K, K), dtype=np.float64)
    sigma = np.median(dist[dist > 0]) if np.any(dist > 0) else 1.0
    for i in range(K):
        nn = np.argsort(dist[i])[1 : k + 1]
        A[i, nn] = np.exp(-(dist[i, nn] ** 2) / (2 * sigma**2))
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def build_corr_graph(X: np.ndarray, k: int) -> np.ndarray:
    K = X.shape[1]
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(C, 0.0)
    A = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        nn = np.argsort(np.abs(C[i]))[-k:]
        A[i, nn] = np.maximum(C[i, nn], 0.0)
    A = np.maximum(A, A.T)
    if not np.any(A > 0):
        # Fall back to absolute correlations if all positive correlations vanished.
        for i in range(K):
            nn = np.argsort(np.abs(C[i]))[-k:]
            A[i, nn] = np.abs(C[i, nn])
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def build_edge_graph(edge_csv: Path, lake_ids: Iterable[str]) -> np.ndarray:
    ids = list(lake_ids)
    idx = {x: i for i, x in enumerate(ids)}
    edges = pd.read_csv(edge_csv)
    if {"src", "dst"}.issubset(edges.columns):
        src_col, dst_col = "src", "dst"
    else:
        src_col, dst_col = edges.columns[:2]
    weight_col = "weight" if "weight" in edges.columns else None
    A = np.zeros((len(ids), len(ids)), dtype=np.float64)
    for _, row in edges.iterrows():
        s, d = str(row[src_col]), str(row[dst_col])
        if s not in idx or d not in idx or s == d:
            continue
        w = float(row[weight_col]) if weight_col else 1.0
        A[idx[s], idx[d]] = max(A[idx[s], idx[d]], w)
        A[idx[d], idx[s]] = max(A[idx[d], idx[s]], w)
    return A


def normalized_adjacency(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    if not np.any(A > 0):
        raise ValueError("Graph has no positive edges. Use --graph-mode corr or provide coordinates/edges.")
    A_hat = A + np.eye(A.shape[0])
    deg = A_hat.sum(axis=1)
    D = np.diag(1.0 / np.sqrt(deg + 1e-12))
    return (D @ A_hat @ D).astype(np.float32)


def preprocess(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input) if args.input else None
    if args.make_demo:
        input_path = make_demo_csv(out_dir, n_lakes=args.demo_lakes, n_years=args.demo_years, seed=args.seed)
    if input_path is None:
        raise ValueError("Provide --input or use --make-demo.")

    df = pd.read_csv(input_path)
    for c in [args.lake_col, args.date_col, args.temp_col]:
        if c not in df.columns:
            raise ValueError(f"Missing required column {c!r} in {input_path}")

    work = df.rename(
        columns={args.lake_col: "lake_id", args.date_col: "date", args.temp_col: "temp_c"}
    ).copy()
    work["lake_id"] = work["lake_id"].astype(str)
    work["date"] = pd.to_datetime(work["date"])
    work["temp_c"] = pd.to_numeric(work["temp_c"], errors="coerce")
    work = work.dropna(subset=["lake_id", "date", "temp_c"])

    pivot = work.pivot_table(index="date", columns="lake_id", values="temp_c", aggfunc="mean").sort_index()
    obs_frac = pivot.notna().mean(axis=0)
    keep = obs_frac[obs_frac >= args.min_obs_frac].index.tolist()
    pivot = pivot[keep]
    if args.top_k and args.top_k < pivot.shape[1]:
        counts = pivot.notna().sum().sort_values(ascending=False)
        keep = counts.head(args.top_k).index.tolist()
        pivot = pivot[keep]
    if pivot.shape[1] < 3:
        raise ValueError("Need at least 3 lakes after filtering.")

    # Daily grid helps the seasonal-window sampler.
    daily = pivot.resample("D").mean()
    daily = daily.interpolate(method="time", limit_direction="both").ffill().bfill()

    raw_dense = daily.copy()
    if args.anomaly:
        doy = daily.index.dayofyear
        clim = daily.groupby(doy).transform("mean")
        X_df = daily - clim
    else:
        X_df = daily

    if args.standardize:
        mu = X_df.mean(axis=0)
        sd = X_df.std(axis=0).replace(0, 1.0)
        X_df = (X_df - mu) / sd
    else:
        mu = pd.Series(0.0, index=X_df.columns)
        sd = pd.Series(1.0, index=X_df.columns)

    lake_ids = X_df.columns.astype(str).tolist()
    meta_cols = ["lake_id"]
    rename_optional = {}
    for col, canonical in [(args.lat_col, "lat"), (args.lon_col, "lon"), (args.area_col, "area_km2")]:
        if col and col in df.columns:
            rename_optional[col] = canonical
    meta = work.merge(df.rename(columns=rename_optional), left_index=True, right_index=True, how="left")
    # Simpler robust metadata aggregation from original frame.
    orig = df.rename(columns={args.lake_col: "lake_id", **rename_optional}).copy()
    orig["lake_id"] = orig["lake_id"].astype(str)
    agg = {c: "first" for c in ["lat", "lon", "area_km2"] if c in orig.columns}
    meta = orig.groupby("lake_id", as_index=False).agg(agg) if agg else pd.DataFrame({"lake_id": lake_ids})
    meta = pd.DataFrame({"lake_id": lake_ids}).merge(meta, on="lake_id", how="left")

    X = X_df.to_numpy(np.float32)
    if args.graph_mode == "edges":
        if not args.edge_csv:
            raise ValueError("--graph-mode edges requires --edge-csv")
        A = build_edge_graph(Path(args.edge_csv), lake_ids)
    elif args.graph_mode == "knn":
        if "lat" not in meta.columns or "lon" not in meta.columns or meta[["lat", "lon"]].isna().any().any():
            print("Coordinates missing for some lakes; falling back to correlation graph.")
            A = build_corr_graph(X, args.knn)
        else:
            A = build_knn_graph(meta.rename(columns={"lat": args.lat_col or "lat", "lon": args.lon_col or "lon"}), lake_ids, args.knn, args.lat_col or "lat", args.lon_col or "lon")
    elif args.graph_mode == "corr":
        A = build_corr_graph(X, args.knn)
    else:
        raise ValueError(f"Unknown graph mode {args.graph_mode}")

    adj = normalized_adjacency(A)
    if "area_km2" in meta.columns and not meta["area_km2"].isna().all():
        weights = pd.to_numeric(meta["area_km2"], errors="coerce").fillna(meta["area_km2"].median()).to_numpy(float)
        weights = weights / weights.sum()
    else:
        weights = np.full(len(lake_ids), 1.0 / len(lake_ids), dtype=np.float64)

    out_path = out_dir / "processed_lakes.npz"
    np.savez_compressed(
        out_path,
        X=X.astype(np.float32),
        raw_temperature=raw_dense[lake_ids].to_numpy(np.float32),
        dates=np.array([d.strftime("%Y-%m-%d") for d in X_df.index]),
        doy=X_df.index.dayofyear.to_numpy(np.int16),
        lake_ids=np.array(lake_ids),
        A=A.astype(np.float32),
        adj=adj.astype(np.float32),
        weights=weights.astype(np.float32),
        mean=mu.loc[lake_ids].to_numpy(np.float32),
        std=sd.loc[lake_ids].to_numpy(np.float32),
        anomaly=np.array([bool(args.anomaly)]),
        standardized=np.array([bool(args.standardize)]),
    )
    meta.to_csv(out_dir / "lake_metadata.csv", index=False)

    print(f"Saved processed lake panel: {out_path}")
    print(f"  T={X.shape[0]} daily rows, K={X.shape[1]} lakes")
    print(f"  Graph edges={(A > 0).sum() // 2}, weights={'area_km2' if 'area_km2' in meta.columns else 'uniform'}")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare lake temperature data for G-NCovE.")
    p.add_argument("--input", type=str, default=None, help="Long CSV of lake temperatures.")
    p.add_argument("--out-dir", type=str, default="output_lakes/data")
    p.add_argument("--lake-col", type=str, default="lake_id")
    p.add_argument("--date-col", type=str, default="date")
    p.add_argument("--temp-col", type=str, default="temp_c")
    p.add_argument("--lat-col", type=str, default="lat")
    p.add_argument("--lon-col", type=str, default="lon")
    p.add_argument("--area-col", type=str, default="area_km2")
    p.add_argument("--edge-csv", type=str, default=None, help="Optional src,dst,weight edge list.")
    p.add_argument("--graph-mode", choices=["knn", "corr", "edges"], default="knn")
    p.add_argument("--knn", type=int, default=4, help="Neighbors per lake for kNN/correlation graph.")
    p.add_argument("--top-k", type=int, default=None, help="Keep top K lakes by observation count.")
    p.add_argument("--min-obs-frac", type=float, default=0.65)
    p.add_argument("--no-anomaly", dest="anomaly", action="store_false", help="Use raw temperature rather than seasonal anomalies.")
    p.add_argument("--no-standardize", dest="standardize", action="store_false", help="Do not z-score each lake after anomaly calculation.")
    p.add_argument("--make-demo", action="store_true", help="Generate and preprocess a synthetic demo lake dataset.")
    p.add_argument("--demo-lakes", type=int, default=14)
    p.add_argument("--demo-years", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(anomaly=True, standardize=True)
    return p.parse_args()


if __name__ == "__main__":
    preprocess(parse_args())
