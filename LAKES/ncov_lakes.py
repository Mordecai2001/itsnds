"""
ncov_lakes.py — G-NCovE training for lake-temperature covariance
=================================================================

This is the lake-temperature analogue of the uploaded SIR/LV G-NCovE scripts.
It learns

    (temperature snapshots around day t*, lake graph, t*, seasonal-window scale)
        -> Cov[temperature anomalies across lakes at t*]

The high-sample target is an empirical covariance from many historical local-
seasonal snapshots. The small-M input is a subset of those snapshots. This makes
real observational data fit the same covariance-learning interface used by the
paper and uploaded code.

Quick start
-----------
python prep_lake_temperatures.py --make-demo --out-dir lake_demo
python ncov_lakes.py --data lake_demo/processed_lakes.npz --epochs 30 \
  --train-instances 120 --val-instances 30 --m-small 40 --m-large 160 \
  --out-dir lake_demo

A more serious run can use larger values, for example:
python ncov_lakes.py --data output_lakes/data/processed_lakes.npz \
  --epochs 1500 --train-instances 3000 --val-instances 500 \
  --m-small 100 --m-large 1000 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


@dataclass
class Config:
    data: str = "output_lakes/data/processed_lakes.npz"
    out_dir: str = "output_lakes"
    seed: int = 7

    train_instances: int = 1000
    val_instances: int = 200
    m_small: int = 100
    m_large: int = 1000
    min_m_dynamic: int = 25
    gen_chunk_size: int = 50

    base_window_days: int = 21
    scale_min: float = 0.5
    scale_max: float = 2.0

    epochs: int = 1500
    batch_size: int = 64
    lr: float = 3e-4
    lr_min: float = 1e-5
    weight_decay: float = 1e-5

    embed_dim: int = 128
    hidden_dim: int = 256
    gcn_dim: int = 128
    diag_init: float = -2.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_log_uniform(low: float, high: float, size: int) -> np.ndarray:
    return np.exp(np.random.uniform(np.log(low), np.log(high), size=size)).astype(np.float32)


def covariance_from_samples(X: torch.Tensor) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    return (Xc.T @ Xc) / max(X.shape[0] - 1, 1)


def frobenius_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    diff = pred - true
    num = torch.norm(diff.reshape(diff.shape[0], -1), dim=1)
    den = torch.norm(true.reshape(true.shape[0], -1), dim=1).clamp_min(1e-8)
    return (num / den).mean()


def cyclic_doy_distance(doy: np.ndarray, center: int, period: int = 366) -> np.ndarray:
    d = np.abs(doy.astype(np.int32) - int(center))
    return np.minimum(d, period - d)


def sample_local_seasonal_ensemble(
    X: np.ndarray,
    doy: np.ndarray,
    center_doy: int,
    window_days: int,
    total: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample rows within a circular day-of-year window."""
    dist = cyclic_doy_distance(doy, center_doy)
    idx = np.flatnonzero(dist <= window_days)
    if len(idx) < 4:
        # If the panel is tiny or filtered hard, use the nearest available days.
        idx = np.argsort(dist)[: max(4, min(len(doy), total))]
    replace = len(idx) < total
    chosen = rng.choice(idx, size=total, replace=replace)
    return X[chosen].astype(np.float32)


def generate_dataset(
    name: str,
    X: np.ndarray,
    doy: np.ndarray,
    cfg: Config,
    n_instances: int,
    path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create small-M inputs and large-M covariance targets."""
    if path.exists():
        print(f"Loading cached {name}: {path}")
        data = torch.load(path, map_location="cpu", weights_only=False)
        return data["X_small"], data["S_large"], data["T_cond"], data["S_cond"]

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed + (11 if name == "train" else 23))
    centers = rng.integers(1, 367, size=n_instances).astype(np.int16)
    scales = sample_log_uniform(cfg.scale_min, cfg.scale_max, n_instances)

    Xs, Cs = [], []
    total = cfg.m_small + cfg.m_large
    t0 = time.time()
    print(f"Generating {name}: {n_instances} instances; M_small={cfg.m_small}, M_large={cfg.m_large}")
    for i in range(n_instances):
        win = max(1, int(round(cfg.base_window_days * float(scales[i]))))
        X_all_np = sample_local_seasonal_ensemble(X, doy, int(centers[i]), win, total, rng)
        X_all = torch.tensor(X_all_np, dtype=torch.float32)
        X_small = X_all[: cfg.m_small]
        X_large = X_all[cfg.m_small :]
        C_large = covariance_from_samples(X_large)
        Xs.append(X_small)
        Cs.append(C_large)
        if (i + 1) % cfg.gen_chunk_size == 0 or i + 1 == n_instances:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-9)
            eta = (n_instances - i - 1) / max(rate, 1e-9)
            print(f"  {i+1:5d}/{n_instances} | {elapsed:7.1f}s | ETA {eta:7.1f}s", flush=True)

    out = {
        "X_small": torch.stack(Xs, dim=0),
        "S_large": torch.stack(Cs, dim=0),
        # Normalize day-of-year for Fourier conditioning.
        "T_cond": torch.tensor(centers.astype(np.float32) / 366.0),
        "S_cond": torch.tensor(scales.astype(np.float32)),
    }
    torch.save(out, path)
    return out["X_small"], out["S_large"], out["T_cond"], out["S_cond"]


class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim: int, scale: float = 1.0):
        super().__init__()
        assert embed_dim % 2 == 0
        self.register_buffer("W", torch.randn(embed_dim // 2) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x[:, None] * self.W[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.neigh = nn.Linear(in_features, out_features, bias=False)
        self.self_ = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        msg = torch.einsum("ij,bjd->bid", adj, self.neigh(x))
        return self.norm(msg + self.self_(x))


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class LakeGNCovE(nn.Module):
    def __init__(self, K: int, embed_dim: int = 128, hidden_dim: int = 256, gcn_dim: int = 128, diag_init: float = -2.0):
        super().__init__()
        self.K = K
        self.t_proj = GaussianFourierProjection(embed_dim)
        self.s_proj = GaussianFourierProjection(embed_dim)
        self.encoder = make_mlp(1 + embed_dim, hidden_dim, hidden_dim, 3)
        self.gcn1 = GCNLayer(hidden_dim * 3, gcn_dim)
        self.gcn2 = GCNLayer(gcn_dim, gcn_dim)
        chol_dim = K * (K + 1) // 2
        self.decoder = make_mlp(K * gcn_dim, hidden_dim, chol_dim + 1, 3)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.decoder[-1].bias.data[-1] = -2.0
        self.log_diag_scale = nn.Parameter(torch.full((K,), float(diag_init)))
        rr, cc = torch.tril_indices(K, K)
        self.register_buffer("tril_row", rr)
        self.register_buffer("tril_col", cc)

    def forward(self, X: torch.Tensor, t_cond: torch.Tensor, s_cond: torch.Tensor, adj: torch.Tensor):
        # X: (B, M, K)
        B, M, K = X.shape
        ctx = self.t_proj(t_cond) + self.s_proj(torch.log(s_cond.clamp_min(1e-6)))
        ctx = ctx[:, None, None, :].expand(B, M, K, -1)
        h_in = torch.cat([X.unsqueeze(-1), ctx], dim=-1)
        h = self.encoder(h_in.reshape(B * M * K, -1)).reshape(B, M, K, -1)
        h_mean = h.mean(dim=1)
        h_max = h.max(dim=1).values
        h_std = h.std(dim=1, unbiased=False)
        node = torch.cat([h_mean, h_max, h_std], dim=-1)
        node = F.silu(self.gcn1(node, adj))
        node = F.silu(self.gcn2(node, adj))
        z = node.reshape(B, -1)
        out = self.decoder(z)
        l_vec = out[:, :-1]
        alpha = torch.sigmoid(out[:, -1]).view(B, 1, 1)

        L = torch.zeros(B, K, K, device=X.device, dtype=X.dtype)
        L[:, self.tril_row, self.tril_col] = l_vec
        diag = torch.arange(K, device=X.device)
        L[:, diag, diag] = F.softplus(L[:, diag, diag] + self.log_diag_scale)
        Sigma_neural = torch.bmm(L, L.transpose(1, 2))

        Xc = X - X.mean(dim=1, keepdim=True)
        Sigma_empirical = torch.bmm(Xc.transpose(1, 2), Xc) / max(M - 1, 1)
        Sigma_final = (1.0 - alpha) * Sigma_neural + alpha * Sigma_empirical
        return Sigma_final, Sigma_neural


def train(cfg: Config) -> Path:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    data_dir = out_dir / "data_cache"
    model_dir = out_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(cfg.data, allow_pickle=True)
    X = data["X"].astype(np.float32)
    doy = data["doy"].astype(np.int16)
    adj = torch.tensor(data["adj"].astype(np.float32), device=device)
    lake_ids = [str(x) for x in data["lake_ids"]]
    K = X.shape[1]

    print(f"Lake G-NCovE training | device={device} | T={X.shape[0]} | K={K}")
    print(f"Data: {cfg.data}")

    cfg_tag = f"K{K}_N{cfg.train_instances}_M{cfg.m_small}_W{cfg.base_window_days}"
    train_path = data_dir / f"lake_train_{cfg_tag}.pt"
    val_path = data_dir / f"lake_val_{cfg_tag}.pt"
    Xtr, Str, Ttr, ScaleTr = generate_dataset("train", X, doy, cfg, cfg.train_instances, train_path)
    Xva, Sva, Tva, ScaleVa = generate_dataset("val", X, doy, cfg, cfg.val_instances, val_path)

    model = LakeGNCovE(K, cfg.embed_dim, cfg.hidden_dim, cfg.gcn_dim, cfg.diag_init).to(device)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr_min)

    n = Xtr.shape[0]
    best_val = float("inf")
    best_path = model_dir / f"lake_gncove_{cfg_tag}.pt"
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        losses = []
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb = Xtr[idx].to(device)
            sb = Str[idx].to(device)
            tb = Ttr[idx].to(device)
            cb = ScaleTr[idx].to(device)
            # Variable-M training to reduce small-M inference shift.
            m_use = int(torch.randint(cfg.min_m_dynamic, cfg.m_small + 1, (1,)).item())
            xb = xb[:, :m_use, :]
            pred, neural = model(xb, tb, cb, adj)
            loss = frobenius_loss(pred, sb) + 0.5 * frobenius_loss(neural, sb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()

        if epoch == 1 or epoch % max(1, cfg.epochs // 20) == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for start in range(0, Xva.shape[0], cfg.batch_size):
                    xb = Xva[start : start + cfg.batch_size].to(device)
                    sb = Sva[start : start + cfg.batch_size].to(device)
                    tb = Tva[start : start + cfg.batch_size].to(device)
                    cb = ScaleVa[start : start + cfg.batch_size].to(device)
                    pred, neural = model(xb, tb, cb, adj)
                    val_losses.append(float((frobenius_loss(pred, sb) + 0.5 * frobenius_loss(neural, sb)).cpu()))
                val = float(np.mean(val_losses))
            tr = float(np.mean(losses))
            print(f"epoch {epoch:5d}/{cfg.epochs} | train {tr:.4f} | val {val:.4f} | lr {sched.get_last_lr()[0]:.2e}")
            if val < best_val:
                best_val = val
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": asdict(cfg),
                        "K": K,
                        "lake_ids": lake_ids,
                        "adjacency": data["A"].astype(np.float32),
                        "normalized_adjacency": data["adj"].astype(np.float32),
                        "weights": data["weights"].astype(np.float32),
                        "best_val": best_val,
                    },
                    best_path,
                )

    print(f"Training finished in {(time.time() - t0) / 60:.1f} min")
    print(f"Saved best checkpoint: {best_path}")
    with open(out_dir / "lake_training_config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    return best_path


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Train G-NCovE on lake-temperature data.")
    p.add_argument("--data", default="output_lakes/data/processed_lakes.npz")
    p.add_argument("--out-dir", default="output_lakes")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-instances", type=int, default=1000)
    p.add_argument("--val-instances", type=int, default=200)
    p.add_argument("--m-small", type=int, default=100)
    p.add_argument("--m-large", type=int, default=1000)
    p.add_argument("--min-m-dynamic", type=int, default=25)
    p.add_argument("--base-window-days", type=int, default=21)
    p.add_argument("--scale-min", type=float, default=0.5)
    p.add_argument("--scale-max", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--gcn-dim", type=int, default=128)
    p.add_argument("--diag-init", type=float, default=-2.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ns = p.parse_args()
    return Config(**vars(ns))


if __name__ == "__main__":
    train(parse_args())
