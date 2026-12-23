"""
--------------------------------
Synthetic Lotka--Volterra training script for a Graph-Conditioned Neural
Covariance Estimator (G-NCovE).

What it does
============
For each synthetic training instance it samples:
  * an epidemic/ecology horizon t_star
  * a mobility/flux scale s_flux
  * M_small stochastic Lotka--Volterra predator snapshots for model input
  * M_large stochastic snapshots for an oracle covariance target

The model maps
    (Y[1:M_small](t_star), normalized adjacency, t_star, s_flux) -> Cov[Y(t_star)]
where Y is the predator density over K patches. The covariance decoder is PSD by
construction through a Cholesky factor and is blended with empirical shrinkage,
matching the spirit of the uploaded SIR G-NCovE code.

Quick start
===========
    python train_gncove_lotka_volterra.py --K 20 --train-instances 500 --epochs 1000

Faster smoke test:
    python train_gncove_lotka_volterra.py --K 10 --train-instances 40 --val-instances 10 \
        --m-small 50 --m-large 300 --epochs 20 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# -----------------------------
# Config
# -----------------------------

@dataclass
class Config:
    K: int = 20
    seed: int = 7
    graph_p: float = 0.25
    t_min: float = 10.0
    t_max: float = 50.0
    scale_min: float = 0.5
    scale_max: float = 2.0
    dt: float = 0.05

    # Lotka--Volterra local dynamics:
    # dx/dt = a*x - b*x*y
    # dy/dt = d*x*y - c*y
    prey_growth: float = 1.2       # a
    pred_death: float = 0.7        # c
    predation: float = 0.6         # b
    conversion: float = 0.35       # d

    base_mobility: float = 0.035
    noise_scale: float = 0.06
    x0: float = 1.0
    y0: float = 0.35
    init_noise: float = 0.05
    state_clip: float = 5.0

    train_instances: int = 1000
    val_instances: int = 200
    m_small: int = 100
    m_large: int = 2000
    gen_chunk_size: int = 25

    epochs: int = 1500
    batch_size: int = 64
    lr: float = 3e-4
    lr_min: float = 1e-5
    min_m_dynamic: int = 25

    embed_dim: int = 128
    hidden_dim: int = 256
    gcn_dim: int = 128
    out_dir: str = "output_lv_gncove"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_connected_er(K: int, p: float, seed: int) -> Tuple[np.ndarray, torch.Tensor]:
    rng_seed = seed
    G = nx.erdos_renyi_graph(K, p=p, seed=rng_seed)
    while not nx.is_connected(G):
        rng_seed += 1
        G = nx.erdos_renyi_graph(K, p=p, seed=rng_seed)
    A = nx.to_numpy_array(G, dtype=np.float32)
    A_hat = A + np.eye(K, dtype=np.float32)
    deg = A_hat.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-8)).astype(np.float32)
    norm_adj = D_inv_sqrt @ A_hat @ D_inv_sqrt
    return A, torch.tensor(norm_adj, dtype=torch.float32)


# -----------------------------
# Stochastic graph Lotka--Volterra simulator
# -----------------------------

@torch.no_grad()
def simulate_lv_snapshots(
    num_samples: int,
    A: np.ndarray,
    cfg: Config,
    t_star: float,
    flux_scale: float,
    device: torch.device,
) -> torch.Tensor:
    """Return predator-density snapshots with shape (num_samples, K)."""
    K = cfg.K
    steps = max(1, int(math.ceil(t_star / cfg.dt)))
    dt = float(t_star) / steps
    sqrt_dt = math.sqrt(dt)

    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    deg = A_t.sum(dim=1).clamp(min=1.0)
    # Random-walk style diffusive coupling: neighbors averaged then minus own state.
    W = A_t / deg[:, None]
    mob = cfg.base_mobility * flux_scale

    x = torch.full((num_samples, K), cfg.x0, device=device)
    y = torch.full((num_samples, K), cfg.y0, device=device)
    x += cfg.init_noise * torch.randn_like(x)
    y += cfg.init_noise * torch.randn_like(y)
    x = x.clamp(1e-4, cfg.state_clip)
    y = y.clamp(1e-4, cfg.state_clip)

    for _ in range(steps):
        xy = x * y
        dx_local = cfg.prey_growth * x - cfg.predation * xy
        dy_local = cfg.conversion * xy - cfg.pred_death * y
        dx_mob = mob * (x @ W.T - x)
        dy_mob = mob * (y @ W.T - y)

        # CLE-style diagonal process noise. This is intentionally synthetic but
        # preserves state-dependent volatility and graph-coupled trajectories.
        sx = cfg.noise_scale * torch.sqrt((x.abs() + xy.abs()).clamp(min=1e-8))
        sy = cfg.noise_scale * torch.sqrt((y.abs() + xy.abs()).clamp(min=1e-8))

        x = x + (dx_local + dx_mob) * dt + sx * torch.randn_like(x) * sqrt_dt
        y = y + (dy_local + dy_mob) * dt + sy * torch.randn_like(y) * sqrt_dt
        x = x.clamp(1e-5, cfg.state_clip)
        y = y.clamp(1e-5, cfg.state_clip)

    return y


def covariance_from_samples(X: torch.Tensor) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    return (Xc.T @ Xc) / max(X.shape[0] - 1, 1)


def sample_log_uniform(low: float, high: float, size: int) -> np.ndarray:
    return np.exp(np.random.uniform(np.log(low), np.log(high), size=size)).astype(np.float32)


def generate_dataset(
    name: str,
    A: np.ndarray,
    cfg: Config,
    n_instances: int,
    path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if path.exists():
        print(f"Loading cached {name} dataset: {path}")
        data = torch.load(path, map_location="cpu")
        return data["X_small"], data["S_large"], data["T_cond"], data["S_cond"]

    path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    Xs, Cs = [], []
    t_stars = np.random.uniform(cfg.t_min, cfg.t_max, size=n_instances).astype(np.float32)
    scales = sample_log_uniform(cfg.scale_min, cfg.scale_max, n_instances)

    t0 = time.time()
    total = cfg.m_small + cfg.m_large
    print(f"Generating {name}: {n_instances} instances; M_small={cfg.m_small}, M_large={cfg.m_large}")
    for i in range(n_instances):
        X_all = simulate_lv_snapshots(total, A, cfg, float(t_stars[i]), float(scales[i]), device)
        X_small = X_all[: cfg.m_small].detach().cpu()
        X_large = X_all[cfg.m_small :]
        C_large = covariance_from_samples(X_large).detach().cpu()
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
        "T_cond": torch.tensor(t_stars),
        "S_cond": torch.tensor(scales),
    }
    torch.save(out, path)
    return out["X_small"], out["S_large"], out["T_cond"], out["S_cond"]


# -----------------------------
# G-NCovE model
# -----------------------------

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


class GNCovE(nn.Module):
    def __init__(self, K: int, embed_dim: int = 128, hidden_dim: int = 256, gcn_dim: int = 128):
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
        self.log_diag_scale = nn.Parameter(torch.full((K,), -4.6))
        tril = torch.tril_indices(K, K)
        self.register_buffer("tril_row", tril[0])
        self.register_buffer("tril_col", tril[1])

    def forward(self, X: torch.Tensor, t_star: torch.Tensor, flux_scale: torch.Tensor, adj: torch.Tensor):
        B, M, K = X.shape
        assert K == self.K
        cond = self.t_proj(t_star) + self.s_proj(flux_scale)
        cond = cond.view(B, 1, 1, -1).expand(B, M, K, -1)
        h_in = torch.cat([X.unsqueeze(-1), cond], dim=-1)
        H = self.encoder(h_in.reshape(B * M * K, -1)).view(B, M, K, -1)
        h = torch.cat([
            H.mean(dim=1),
            H.max(dim=1).values,
            H.std(dim=1, unbiased=False).clamp(min=1e-6),
        ], dim=-1)
        g = F.silu(self.gcn1(h, adj))
        g = F.silu(self.gcn2(g, adj)) + g
        dec = self.decoder(g.reshape(B, -1))

        l_vec = dec[:, :-1]
        alpha = torch.sigmoid(dec[:, -1]).view(B, 1, 1)
        L = torch.zeros(B, K, K, dtype=X.dtype, device=X.device)
        L[:, self.tril_row, self.tril_col] = l_vec
        diag = F.softplus(torch.diagonal(L, dim1=1, dim2=2)) + torch.exp(self.log_diag_scale)[None, :]
        L = L - torch.diag_embed(torch.diagonal(L, dim1=1, dim2=2)) + torch.diag_embed(diag)
        S_neural = L @ L.transpose(1, 2)

        # Empirical shrinkage prior from the small input batch.
        Xc = X - X.mean(dim=1, keepdim=True)
        S_emp = torch.bmm(Xc.transpose(1, 2), Xc) / max(M - 1, 1)
        diag_emp = torch.diag_embed(torch.diagonal(S_emp, dim1=1, dim2=2))
        S_final = (1.0 - alpha) * S_neural + alpha * diag_emp
        eye = torch.eye(K, dtype=X.dtype, device=X.device)[None, :, :]
        return S_final + 1e-8 * eye, S_neural + 1e-8 * eye


def relative_frobenius_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    num = torch.linalg.matrix_norm(pred - target, ord="fro", dim=(-2, -1))
    den = torch.linalg.matrix_norm(target, ord="fro", dim=(-2, -1)).clamp(min=1e-12)
    return (num / den).mean()


# -----------------------------
# Training
# ----------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    for field, value in asdict(Config()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(arg, action="store_true", default=value)
        else:
            p.add_argument(arg, type=type(value), default=value)
    args = p.parse_args()
    cfg = Config(**{k: getattr(args, k) for k in asdict(Config()).keys()})

    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    data_dir = out_dir / "data"
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    print(f"Device: {device}")
    A, adj = make_connected_er(cfg.K, cfg.graph_p, cfg.seed)
    adj = adj.to(device)
    np.save(out_dir / f"lv_adjacency_K{cfg.K}.npy", A)

    tag = f"K{cfg.K}_N{cfg.train_instances}_Ms{cfg.m_small}_Ml{cfg.m_large}"
    train_path = data_dir / f"lv_train_{tag}.pt"
    val_path = data_dir / f"lv_val_K{cfg.K}_N{cfg.val_instances}_Ms{cfg.m_small}_Ml{cfg.m_large}.pt"

    X_train, C_train, T_train, S_train = generate_dataset("train", A, cfg, cfg.train_instances, train_path)
    X_val, C_val, T_val, S_val = generate_dataset("val", A, cfg, cfg.val_instances, val_path)
    X_train, C_train, T_train, S_train = X_train.to(device), C_train.to(device), T_train.to(device), S_train.to(device)
    X_val, C_val, T_val, S_val = X_val.to(device), C_val.to(device), T_val.to(device), S_val.to(device)

    model = GNCovE(cfg.K, cfg.embed_dim, cfg.hidden_dim, cfg.gcn_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr_min)
    train_hist, val_hist = [], []
    n_train = X_train.shape[0]
    t0 = time.time()
    min_m = min(cfg.min_m_dynamic, cfg.m_small)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        idx = torch.randint(0, n_train, (cfg.batch_size,), device=device)
        m_batch = int(torch.randint(min_m, cfg.m_small + 1, (1,), device=device).item())
        pred, pred_neural = model(X_train[idx, :m_batch], T_train[idx], S_train[idx], adj)
        loss_final = relative_frobenius_loss(pred, C_train[idx])
        loss_neural = relative_frobenius_loss(pred_neural, C_train[idx])
        loss = loss_final + loss_neural
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        train_hist.append(float(loss_final.detach().cpu()))

        if epoch % 100 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                vi = torch.randint(0, X_val.shape[0], (min(cfg.batch_size, X_val.shape[0]),), device=device)
                pv, _ = model(X_val[vi], T_val[vi], S_val[vi], adj)
                vl = relative_frobenius_loss(pv, C_val[vi])
                val_hist.append(float(vl.cpu()))
            print(f"Epoch {epoch:5d}/{cfg.epochs} | train={loss_final.item():.4f} | val={vl.item():.4f}", flush=True)

    elapsed = time.time() - t0
    ckpt_path = model_dir / f"gncove_lotka_volterra_{tag}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "train_loss": train_hist,
            "val_loss": val_hist,
            "train_time": elapsed,
            "adjacency": A,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Training time: {elapsed:.1f}s")

    # Final quick fidelity check on the first validation instance.
    model.eval()
    with torch.no_grad():
        pred, _ = model(X_val[:1], T_val[:1], S_val[:1], adj)
        err = relative_frobenius_loss(pred, C_val[:1]).item()
        eig_min = torch.linalg.eigvalsh(pred[0]).min().item()
    print(f"Validation example relative Frobenius error: {err:.4f}; min eigenvalue={eig_min:.3e}")


if __name__ == "__main__":
    main()