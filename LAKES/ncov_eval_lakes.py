"""
ncov_eval_lakes.py — Evaluation for lake-temperature G-NCovE
=============================================================

Experiments
-----------
1. Covariance fidelity: G-NCovE vs. oracle local-seasonal covariance and small-M empirical baseline.
2. Sample efficiency: relative Frobenius error as a function of input snapshots M.
3. Sensor placement: GREEDY-CMI using predicted covariance, evaluated under oracle covariance.

Examples
--------
python ncov_eval_lakes.py --data lake_demo/processed_lakes.npz --out-dir lake_demo --M 40 --exp 1 2 3
python ncov_eval_lakes.py --data output_lakes/data/processed_lakes.npz --out-dir output_lakes --M 50 --budget 8
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch

from ncov_lakes import (
    Config,
    LakeGNCovE,
    covariance_from_samples,
    cyclic_doy_distance,
    sample_local_seasonal_ensemble,
    set_seed,
)

plt.rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "lines.linewidth": 2.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_GREEDY = "#1A237E"
C_EMP = "#757575"
C_ORACLE = "#1B5E20"


def frob_error(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true, "fro") / max(np.linalg.norm(true, "fro"), 1e-12))


def empirical_cov_np(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / max(X.shape[0] - 1, 1)


def find_checkpoint(out_dir: str, checkpoint: str | None = None) -> str:
    if checkpoint:
        return checkpoint
    pattern = os.path.join(out_dir, "models", "lake_gncove_*.pt")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No checkpoint found matching {pattern}. Train with ncov_lakes.py first.")
    return matches[-1]


def load_model(data_npz: np.lib.npyio.NpzFile, out_dir: str, checkpoint: str | None, device: torch.device):
    ckpt_path = find_checkpoint(out_dir, checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["config"])
    K = int(ckpt.get("K", data_npz["X"].shape[1]))
    model = LakeGNCovE(K, cfg.embed_dim, cfg.hidden_dim, cfg.gcn_dim, cfg.diag_init).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    adj = torch.tensor(data_npz["adj"].astype(np.float32), device=device)
    print(f"Loaded checkpoint: {ckpt_path}")
    return cfg, model, adj


def query_covariances(
    X: np.ndarray,
    doy: np.ndarray,
    center_doy: int,
    scale: float,
    M: int,
    m_oracle: int,
    cfg: Config,
    model: LakeGNCovE,
    adj: torch.Tensor,
    device: torch.device,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    win = max(1, int(round(cfg.base_window_days * float(scale))))
    total = M + m_oracle
    X_all = sample_local_seasonal_ensemble(X, doy, center_doy, win, total, rng)
    X_small = X_all[:M]
    X_large = X_all[M:]
    cov_oracle = empirical_cov_np(X_large)
    cov_emp = empirical_cov_np(X_small)
    with torch.no_grad():
        xb = torch.tensor(X_small[None], dtype=torch.float32, device=device)
        tb = torch.tensor([center_doy / 366.0], dtype=torch.float32, device=device)
        sb = torch.tensor([scale], dtype=torch.float32, device=device)
        cov_pred, _ = model(xb, tb, sb, adj)
    return cov_oracle, cov_pred.squeeze(0).cpu().numpy(), cov_emp


def exp1_fidelity(args, cfg, model, adj, data, device):
    print("\n── Experiment 1: Covariance Fidelity ──────────")
    rng = np.random.default_rng(args.seed + 101)
    X = data["X"].astype(np.float32)
    doy = data["doy"].astype(np.int16)
    fig_dir = Path(args.out_dir) / "figures" / "lakes_exp1"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.out_dir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    errors_pred, errors_emp = [], []
    example = None
    for q in range(args.queries):
        center = int(rng.integers(1, 367))
        scale = float(np.exp(rng.uniform(np.log(args.scale_min), np.log(args.scale_max))))
        cov_o, cov_p, cov_e = query_covariances(X, doy, center, scale, args.M, args.m_oracle, cfg, model, adj, device, rng)
        errors_pred.append(frob_error(cov_p, cov_o))
        errors_emp.append(frob_error(cov_e, cov_o))
        if example is None:
            example = (center, scale, cov_o, cov_p, cov_e)

    out = {
        "gncove_mean": float(np.mean(errors_pred)),
        "gncove_std": float(np.std(errors_pred)),
        "empirical_mean": float(np.mean(errors_emp)),
        "empirical_std": float(np.std(errors_emp)),
    }
    torch.save(out, res_dir / f"lake_exp1_fidelity_M{args.M}.pt")
    print(f"G-NCovE error:   {out['gncove_mean']*100:.2f}% ± {out['gncove_std']*100:.2f}%")
    print(f"Empirical error: {out['empirical_mean']*100:.2f}% ± {out['empirical_std']*100:.2f}%")

    center, scale, cov_o, cov_p, cov_e = example
    vmax = max(float(np.max(np.abs(cov_o))), float(np.max(np.abs(cov_p))), float(np.max(np.abs(cov_e))), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    for ax, mat, title in zip(axes, [cov_o, cov_p, cov_e], ["Oracle", f"G-NCovE (M={args.M})", "Empirical"]):
        im = ax.imshow(mat, cmap="coolwarm", norm=mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax))
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Lake")
        ax.set_ylabel("Lake")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Lake-temperature covariance, day={center}, scale={scale:.2f}", fontweight="bold", y=1.03)
    plt.tight_layout()
    path = fig_dir / f"lake_exp1_cov_heatmaps_M{args.M}.pdf"
    plt.savefig(path)
    plt.close()
    print(f"Saved heatmaps: {path}")


def exp2_sample_efficiency(args, cfg, model, adj, data, device):
    print("\n── Experiment 2: Sample Efficiency ──────────")
    rng = np.random.default_rng(args.seed + 202)
    X = data["X"].astype(np.float32)
    doy = data["doy"].astype(np.int16)
    M_list = [int(x) for x in args.M_list.split(",") if x.strip()]
    err_p: Dict[int, List[float]] = {m: [] for m in M_list}
    err_e: Dict[int, List[float]] = {m: [] for m in M_list}

    for m in M_list:
        for _ in range(args.trials):
            center = int(rng.integers(1, 367))
            scale = float(np.exp(rng.uniform(np.log(args.scale_min), np.log(args.scale_max))))
            cov_o, cov_p, cov_e = query_covariances(X, doy, center, scale, m, args.m_oracle, cfg, model, adj, device, rng)
            err_p[m].append(frob_error(cov_p, cov_o))
            err_e[m].append(frob_error(cov_e, cov_o))
        print(f"M={m:4d} | G-NCovE {np.mean(err_p[m])*100:6.2f}% | Emp {np.mean(err_e[m])*100:6.2f}%")

    fig_dir = Path(args.out_dir) / "figures" / "lakes_exp2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    xs = np.array(M_list)
    yp = np.array([np.mean(err_p[m]) for m in M_list]) * 100
    ye = np.array([np.mean(err_e[m]) for m in M_list]) * 100
    sp = np.array([np.std(err_p[m]) for m in M_list]) * 100
    se = np.array([np.std(err_e[m]) for m in M_list]) * 100
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(xs, yp, "o-", color=C_GREEDY, label="G-NCovE")
    ax.fill_between(xs, yp - sp, yp + sp, color=C_GREEDY, alpha=0.15)
    ax.plot(xs, ye, "s--", color=C_EMP, label="Empirical")
    ax.fill_between(xs, ye - se, ye + se, color=C_EMP, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Input snapshots M")
    ax.set_ylabel("Relative Frobenius error (%)")
    # ax.set_title("Lake covariance sample efficiency", fontweight="bold")
    ax.legend(frameon=True, edgecolor="none")
    plt.tight_layout()
    path = fig_dir / "lake_exp2_sample_efficiency.pdf"
    plt.savefig(path)
    plt.close()
    print(f"Saved sample-efficiency plot: {path}")


def schur_var(A_set: Iterable[int], Sig: np.ndarray, K: int, w: np.ndarray) -> float:
    Ai = sorted(set(A_set))
    Ui = [i for i in range(K) if i not in set(Ai)]
    if not Ui:
        return 1e-20
    wU = w[Ui]
    if not Ai:
        return float(wU @ Sig[np.ix_(Ui, Ui)] @ wU)
    Suu = Sig[np.ix_(Ui, Ui)]
    Sua = Sig[np.ix_(Ui, Ai)]
    Saa = Sig[np.ix_(Ai, Ai)]
    Sinv = np.linalg.pinv(Saa)
    Sc = Suu - Sua @ Sinv @ Sua.T
    Sc = 0.5 * (Sc + Sc.T)
    return float(wU @ Sc @ wU)


def mi(A_set: Iterable[int], Sig: np.ndarray, K: int, w: np.ndarray, vZ: float | None = None) -> float:
    if vZ is None:
        vZ = float(w @ Sig @ w)
    return 0.5 * np.log(max(vZ, 1e-20) / max(schur_var(A_set, Sig, K, w), 1e-20))


def greedy_order(K: int, Sig: np.ndarray, w: np.ndarray, B: int) -> List[int]:
    selected: set[int] = set()
    order: List[int] = []
    s2 = float(w @ Sig @ w)
    for _ in range(B):
        best_v, best_gain = None, -np.inf
        for v in range(K):
            if v in selected:
                continue
            sv = max(schur_var(selected | {v}, Sig, K, w), 1e-20)
            gain = 0.5 * np.log(max(s2, 1e-20) / sv)
            if gain > best_gain:
                best_gain, best_v = gain, v
        if best_v is None:
            break
        selected.add(best_v)
        order.append(best_v)
        s2 = max(schur_var(selected, Sig, K, w), 1e-20)
    return order


def exp3_sensor_placement(args, cfg, model, adj, data, device):
    print("\n── Experiment 3: Sensor Placement ──────────")
    rng = np.random.default_rng(args.seed + 303)
    X = data["X"].astype(np.float32)
    doy = data["doy"].astype(np.int16)
    w = data["weights"].astype(np.float64)
    w = w / w.sum()
    K = X.shape[1]
    Bmax = min(args.budget, K)

    center = args.center_doy if args.center_doy else int(rng.integers(1, 367))
    scale = args.eval_scale
    cov_o, cov_p, cov_e = query_covariances(X, doy, center, scale, args.M, args.m_oracle, cfg, model, adj, device, rng)
    orders = {
        "Oracle": greedy_order(K, cov_o, w, Bmax),
        "G-NCovE": greedy_order(K, cov_p, w, Bmax),
        "Empirical": greedy_order(K, cov_e, w, Bmax),
        "High-variance": list(np.argsort(-np.diag(cov_o))[:Bmax]),
    }
    vZ = float(w @ cov_o @ w)
    curves = {}
    for name, order in orders.items():
        vals = [0.0]
        for b in range(1, Bmax + 1):
            vals.append(mi(order[:b], cov_o, K, w, vZ))
        curves[name] = vals
        print(f"{name:<13} selected: {order[:Bmax]}")

    fig_dir = Path(args.out_dir) / "figures" / "lakes_exp3"
    fig_dir.mkdir(parents=True, exist_ok=True)
    xs = np.arange(Bmax + 1)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.plot(xs, curves["Oracle"], "o-", color=C_ORACLE, label="Oracle")
    ax.plot(xs, curves["G-NCovE"], "s--", color=C_GREEDY, label="G-NCovE")
    ax.plot(xs, curves["Empirical"], "^--", color=C_EMP, label="Empirical")
    ax.plot(xs, curves["High-variance"], "d:", color="#AD1457", label="High-variance")
    ax.set_xlabel("Sensor budget B")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    ax.set_ylabel("Oracle mutual information (nats)")
    # ax.set_title(f"Lake sensor placement, day={center}", fontweight="bold")
    ax.legend(frameon=True, edgecolor="none")
    plt.tight_layout()
    path = fig_dir / "lake_exp3_greedy_cmi.pdf"
    plt.savefig(path)
    plt.close()
    print(f"Saved sensor-placement plot: {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate lake-temperature G-NCovE.")
    p.add_argument("--data", default="output_lakes/data/processed_lakes.npz")
    p.add_argument("--out-dir", default="output_lakes")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--M", type=int, default=50)
    p.add_argument("--M-list", default="25,50,100,200,500")
    p.add_argument("--m-oracle", type=int, default=1000)
    p.add_argument("--queries", type=int, default=20)
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--center-doy", type=int, default=None)
    p.add_argument("--eval-scale", type=float, default=1.0)
    p.add_argument("--scale-min", type=float, default=0.5)
    p.add_argument("--scale-max", type=float, default=2.0)
    p.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    data = np.load(args.data, allow_pickle=True)
    cfg, model, adj = load_model(data, args.out_dir, args.checkpoint, device)

    if 1 in args.exp:
        exp1_fidelity(args, cfg, model, adj, data, device)
    if 2 in args.exp:
        exp2_sample_efficiency(args, cfg, model, adj, data, device)
    if 3 in args.exp:
        exp3_sensor_placement(args, cfg, model, adj, data, device)
