"""
ncov_eval_lv.py — Evaluation Suite for the LV G-NCovE Model
=============================================================
Mirrors the four-experiment structure of ncov_eval.py (SEIR) but adapted
for the synthetic Lotka--Volterra G-NCovE trained by ncov_lv.py.

Experiments
-----------
  1. Covariance Fidelity   — heatmaps, Frobenius / spectral error, PSD check
  2. Inference Speedup     — G-NCovE surrogate vs. direct large-M empirical MC
  3. Sample Efficiency     — Frobenius error as a function of input size M
  4. OOD Generalization    — flux, time, and topology extrapolation

Usage
-----
  # Run all four experiments for K=20 with M=50 inference samples
  python ncov_eval_lv.py --K 20 --M 50 --exp 1 2 3 4

  # Sweep several graph sizes, force re-evaluation
  python ncov_eval_lv.py --K 10 20 30 --M 100 --force

  # Only Exp 3 M-sweep with custom breakpoints
  python ncov_eval_lv.py --K 20 --exp 3 --M-list 25,50,100,200,500
"""

from __future__ import annotations

import argparse
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from ncov_lv import (
    Config,
    GNCovE,
    covariance_from_samples,
    make_connected_er,
    set_seed,
    simulate_lv_snapshots,
)

# ─────────────────────────────────────────────────────────────────────────────
# Directories  (mirror the layout used by ncov_lv.py)
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = "output_lv_gncove"
MODEL_DIR   = os.path.join(OUTPUT_DIR, "models")
FIG_DIR     = os.path.join(OUTPUT_DIR, "figures")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

for _d in [MODEL_DIR, FIG_DIR, RESULTS_DIR]:
    os.makedirs(_d, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# Publication-Ready Plot Styling  (identical to ncov_eval.py)
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "text.usetex":        False,
    "mathtext.fontset":   "dejavuserif",
    "font.size":          11,
    "axes.labelsize":     12,
    "axes.titlesize":     13,
    "xtick.labelsize":    12,
    "ytick.labelsize":    12,
    "legend.fontsize":    12,
    "figure.dpi":         400,
    "savefig.dpi":        400,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.08,
    "lines.linewidth":    2.5,
    "lines.markersize":   8,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linewidth":     1.0,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     1.2,
})

C_GREEDY = "#1A237E"
C_RANDOM = "#757575"
C_LW     = "#B71C1C"
C_LYAP   = "#1B5E20"

# Large-M reference used as oracle throughout all experiments.
M_ORACLE = 5_000


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_checkpoint(K: int) -> str:
    """Return the most recent checkpoint matching K inside MODEL_DIR."""
    pattern = os.path.join(MODEL_DIR, f"gncove_lotka_volterra_K{K}_*.pt")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No checkpoint found for K={K} in {MODEL_DIR}. "
            "Run ncov_lv.py first."
        )
    return matches[-1]


def load_model(K: int):
    """Load G-NCovE checkpoint for graph size K.

    Returns
    -------
    cfg : Config
    model : GNCovE   (eval mode, on device)
    A : np.ndarray   (raw adjacency, K×K)
    adj : torch.Tensor   (normalised adjacency, on device)
    """
    ckpt_path = find_checkpoint(K)
    # Our own checkpoint; it stores the adjacency as a numpy array, which torch 2.6+ refuses
    # to unpickle under its weights_only default.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["config"])
    cfg.device = str(device)

    # Prefer the adjacency stored in the checkpoint; fall back to re-deriving it.
    A_stored = ckpt.get("adjacency")
    if A_stored is not None:
        A = np.asarray(A_stored, dtype=np.float32)
        A_hat = A + np.eye(K, dtype=np.float32)
        D_inv = np.diag(1.0 / np.sqrt(A_hat.sum(axis=1) + 1e-8)).astype(np.float32)
        adj = torch.tensor(D_inv @ A_hat @ D_inv, dtype=torch.float32, device=device)
    else:
        A, adj = make_connected_er(K, cfg.graph_p, cfg.seed)
        adj = adj.to(device)

    model = GNCovE(K, cfg.embed_dim, cfg.hidden_dim, cfg.gcn_dim).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  -> Loaded checkpoint: {ckpt_path}")
    return cfg, model, A, adj


def oracle_cov(A: np.ndarray, cfg: Config, t_star: float, flux_scale: float) -> np.ndarray:
    """Compute large-M empirical covariance as the ground-truth oracle."""
    X = simulate_lv_snapshots(M_ORACLE, A, cfg, t_star, flux_scale, device)
    return covariance_from_samples(X).cpu().numpy()


@torch.no_grad()
def surrogate_cov(
    model: GNCovE, A: np.ndarray, cfg: Config,
    adj: torch.Tensor, M_eval: int,
    t_star: float, flux_scale: float,
) -> np.ndarray:
    """Run G-NCovE forward pass and return the predicted covariance."""
    X = simulate_lv_snapshots(M_eval, A, cfg, t_star, flux_scale, device)
    t = torch.tensor([t_star],     dtype=torch.float32, device=device)
    s = torch.tensor([flux_scale], dtype=torch.float32, device=device)
    S_final, _ = model(X.unsqueeze(0), t, s, adj)
    return S_final.squeeze(0).cpu().numpy()


def frob_error(pred: np.ndarray, true: np.ndarray) -> float:
    return float(
        np.linalg.norm(pred - true, "fro")
        / max(np.linalg.norm(true, "fro"), 1e-12)
    )


def _build_adj(A_mat: np.ndarray) -> torch.Tensor:
    K = A_mat.shape[0]
    A_hat = A_mat + np.eye(K)
    D_inv = np.diag(1.0 / np.sqrt(A_hat.sum(axis=1) + 1e-8))
    return torch.tensor((D_inv @ A_hat @ D_inv).astype(np.float32), device=device)


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 1: Covariance Fidelity
# ─────────────────────────────────────────────────────────────────────────────
def exp1_fidelity(K: int, M_eval: int, force: bool = False) -> None:
    print(f"\n── Experiment 1: Covariance Fidelity (K={K}, M={M_eval}) ──────────")
    res_path = os.path.join(RESULTS_DIR, f"lv_exp1_fidelity_K{K}_M{M_eval}.pt")

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached fidelity results from {res_path}...")
        data       = torch.load(res_path, weights_only=False)  # own cache, may hold numpy
        cov_oracle = data["cov_oracle"]
        cov_surr   = data["cov_surr"]
        frob_err   = data["frob_err"]
        spec_err   = data["spec_err"]
        lambda_min = data["lambda_min"]
    else:
        cfg, model, A, adj = load_model(K)
        t_star     = float((cfg.t_min + cfg.t_max) / 2.0)
        flux_scale = 1.0

        print(f"  -> Computing oracle covariance (M={M_ORACLE}) ...")
        cov_oracle = oracle_cov(A, cfg, t_star, flux_scale)

        print(f"  -> Running G-NCovE surrogate (M={M_eval}) ...")
        cov_surr   = surrogate_cov(model, A, cfg, adj, M_eval, t_star, flux_scale)

        frob_err   = frob_error(cov_surr, cov_oracle)
        eigvals    = np.linalg.eigvalsh(cov_surr)
        lambda_min = float(eigvals.min())
        lambda_max = float(eigvals.max())
        true_eig   = np.linalg.eigvalsh(cov_oracle)
        spec_err   = float(
            abs(lambda_max - true_eig.max()) / max(abs(true_eig.max()), 1e-12)
        )

        torch.save({
            "cov_oracle": cov_oracle, "cov_surr": cov_surr,
            "frob_err": frob_err, "spec_err": spec_err, "lambda_min": lambda_min,
        }, res_path)
        print(f"  -> Saved fidelity cache to {res_path}")

    print(f"   Surrogate Frob Error        : {frob_err * 100:.2f}%")
    print(f"   Spectral Error (lambda_max) : {spec_err:.6f}")
    print(f"   PSD?                          {lambda_min > -1e-8}  (lambda_min={lambda_min:.2e})")

    # ── Heatmaps ─────────────────────────────────────────────────────────────
    vmin_val = 1e-10
    vmax_val = max(float(cov_oracle.max()), float(cov_surr.max()), vmin_val)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4))
    cmap = plt.cm.Blues.copy()
    for ax, mat, title in zip(
        axes,
        [cov_oracle, cov_surr],
        [f"Oracle MC (M={M_ORACLE})", f"G-NCovE (M={M_eval})"],
    ):
        mat_safe = np.clip(mat, vmin_val, None)
        im = ax.imshow(mat_safe, cmap=cmap, norm=mcolors.LogNorm(vmin=vmin_val, vmax=vmax_val))
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Patch")
        ax.set_ylabel("Patch")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=10)

    fig.suptitle(
        f"Predator-Density Covariance  $K={K}$",
        fontsize=11, fontweight="bold", y=1.05,
    )
    plt.tight_layout()

    exp_fig_dir = os.path.join(FIG_DIR, "exp1")
    os.makedirs(exp_fig_dir, exist_ok=True)
    plot_path = os.path.join(exp_fig_dir, f"lv_eval_exp1_fidelity_K{K}.pdf")
    plt.savefig(plot_path)
    plt.close()
    print(f"  -> Saved figure to {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 2: Inference Speedup
# ─────────────────────────────────────────────────────────────────────────────
def exp2_speedup(
    K_list: list[int], M_eval: int, n_trials: int = 10, force: bool = False
) -> None:
    print(f"\n── Experiment 2: Inference Speedup (M={M_eval}) ──────────")
    print(f"  {'K':>4}   {'Oracle MC (ms)':>14}   {'G-NCovE (ms)':>13}   {'Speedup':>8}")
    print("-" * 52)

    res_path = os.path.join(RESULTS_DIR, f"lv_exp2_speedup_M{M_eval}.pt")

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached speedup results from {res_path}...")
        data       = torch.load(res_path, weights_only=False)  # own cache, may hold numpy
        mc_times   = data["mc_times"]
        surr_times = data["surr_times"]
        eval_Ks    = data["K_list"]
        for K, t_mc, t_surr in zip(eval_Ks, mc_times, surr_times):
            speedup = t_mc / t_surr if t_surr > 0 else 0.0
            print(f"  {K:>4}   {t_mc:>14.1f}   {t_surr:>13.1f}   {speedup:>7.2f}x", flush=True)
    else:
        mc_times   = []
        surr_times = []
        eval_Ks    = []

        for K in K_list:
            try:
                cfg, model, A, adj = load_model(K)
            except Exception as e:
                print(f"  Skipping K={K}: {e}")
                continue

            t_star     = float((cfg.t_min + cfg.t_max) / 2.0)
            flux_scale = 1.0
            t_ten = torch.tensor([t_star],     dtype=torch.float32, device=device)
            s_ten = torch.tensor([flux_scale], dtype=torch.float32, device=device)

            # Time oracle MC: large-M simulation + empirical covariance.
            mc_ts = []
            for _ in range(n_trials):
                t0 = time.time()
                X = simulate_lv_snapshots(M_ORACLE, A, cfg, t_star, flux_scale, device)
                _ = covariance_from_samples(X)
                mc_ts.append(time.time() - t0)
            t_mc = float(np.median(mc_ts)) * 1000

            # Time surrogate: small-M simulation + model forward pass.
            surr_ts = []
            with torch.no_grad():
                for _ in range(n_trials):
                    t0 = time.time()
                    X = simulate_lv_snapshots(M_eval, A, cfg, t_star, flux_scale, device)
                    model(X.unsqueeze(0), t_ten, s_ten, adj)
                    surr_ts.append(time.time() - t0)
            t_surr = float(np.median(surr_ts)) * 1000

            mc_times.append(t_mc)
            surr_times.append(t_surr)
            eval_Ks.append(K)

            speedup = t_mc / t_surr if t_surr > 0 else 0.0
            print(f"  {K:>4}   {t_mc:>14.1f}   {t_surr:>13.1f}   {speedup:>7.2f}x", flush=True)

        torch.save({"mc_times": mc_times, "surr_times": surr_times, "K_list": eval_Ks}, res_path)
        print(f"  -> Saved speedup cache to {res_path}")

    if len(eval_Ks) > 1:
        fig, ax = plt.subplots(figsize=(5.0, 3.8))
        ax.plot(eval_Ks, mc_times,   "o-", color=C_LYAP,   label=f"Oracle MC (M={M_ORACLE})",
                lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
        ax.plot(eval_Ks, surr_times, "s-", color=C_GREEDY, label=f"G-NCovE (M={M_eval})",
                lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlabel("Graph Size K")
        ax.set_ylabel("Inference Time (ms)")
        ax.set_yscale("log")
        # ax.set_title("Inference Latency: Oracle MC vs G-NCovE", fontweight="bold")
        ax.legend(frameon=True)
        plt.tight_layout()

        exp_fig_dir = os.path.join(FIG_DIR, "exp2")
        os.makedirs(exp_fig_dir, exist_ok=True)
        plot_path = os.path.join(exp_fig_dir, "lv_eval_exp2_speedup.pdf")
        plt.savefig(plot_path)
        plt.close()
        print(f"  -> Saved figure to {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 3: Sample Efficiency (M-Sweep)
# ─────────────────────────────────────────────────────────────────────────────
def exp3_sample_efficiency(
    K: int, M_list: list[int], n_trials: int = 20, force: bool = False
) -> None:
    print(f"\n── Experiment 3: Sample Efficiency / M-Sweep (K={K}) ──────────")
    print(f"  {'M':>6}   {'G-NCovE (%)':>12}   {'Empirical (%)':>14}")
    print("-" * 40)

    m_key    = "_".join(str(m) for m in M_list)
    res_path = os.path.join(RESULTS_DIR, f"lv_exp3_msweep_K{K}_M{m_key}.pt")

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached M-sweep results from {res_path}...")
        data     = torch.load(res_path, weights_only=False)  # own cache, may hold numpy
        err_surr = data["err_surr"]
        err_emp  = data["err_emp"]
        M_list   = data["M_list"]
        for M, es, ee in zip(M_list, err_surr, err_emp):
            print(f"  {M:>6}   {es * 100:>11.2f}%   {ee * 100:>13.2f}%", flush=True)
    else:
        try:
            cfg, model, A, adj = load_model(K)
        except Exception as e:
            print(f"  Skipping Exp 3 for K={K}: {e}")
            return

        np.random.seed(42)
        t_stars     = np.random.uniform(cfg.t_min, cfg.t_max, size=n_trials).astype(np.float32)
        flux_scales = np.exp(
            np.random.uniform(np.log(cfg.scale_min), np.log(cfg.scale_max), size=n_trials)
        ).astype(np.float32)

        err_surr = []
        err_emp  = []

        for M_eval in M_list:
            es_list, ee_list = [], []
            for trial in range(n_trials):
                t_star     = float(t_stars[trial])
                flux_scale = float(flux_scales[trial])

                cov_o   = oracle_cov(A, cfg, t_star, flux_scale)
                cov_s   = surrogate_cov(model, A, cfg, adj, M_eval, t_star, flux_scale)
                X_small = simulate_lv_snapshots(M_eval, A, cfg, t_star, flux_scale, device)
                cov_e   = covariance_from_samples(X_small).cpu().numpy()

                es_list.append(frob_error(cov_s, cov_o))
                ee_list.append(frob_error(cov_e, cov_o))

            err_surr.append(float(np.mean(es_list)))
            err_emp.append(float(np.mean(ee_list)))
            print(
                f"  {M_eval:>6}   {err_surr[-1] * 100:>11.2f}%   {err_emp[-1] * 100:>13.2f}%",
                flush=True,
            )

        torch.save({"err_surr": err_surr, "err_emp": err_emp, "M_list": M_list}, res_path)
        print(f"  -> Saved M-sweep cache to {res_path}")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(M_list, [e * 100 for e in err_surr], "o-",  color=C_GREEDY,
            label="G-NCovE",              lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
    ax.plot(M_list, [e * 100 for e in err_emp],  "s--", color=C_RANDOM,
            label="Empirical (small-M)",  lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("Input Samples M")
    ax.set_ylabel("Relative Frobenius Error (%)")
    # ax.set_title(f"Sample Efficiency (K={K})", fontweight="bold")
    ax.legend(frameon=True, edgecolor="none")
    plt.tight_layout()

    exp_fig_dir = os.path.join(FIG_DIR, "exp3")
    os.makedirs(exp_fig_dir, exist_ok=True)
    plot_path = os.path.join(exp_fig_dir, f"lv_eval_exp3_msweep_K{K}.pdf")
    plt.savefig(plot_path)
    plt.close()
    print(f"  -> Saved figure to {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 4: OOD Generalization
# ─────────────────────────────────────────────────────────────────────────────
def exp4_ood_generalization(K: int, M_eval: int, force: bool = False) -> None:
    print(f"\n── Experiment 4: OOD Generalization (K={K}, M={M_eval}) ──────────")

    # Bold values fall inside the default training distribution.
    flux_tests = [0.1, 0.5, 1.0, 2.0, 4.0, 6.0]        # Train: [0.5, 2.0]
    time_tests = [5.0, 10.0, 25.0, 50.0, 80.0, 100.0]  # Train: [10.0, 50.0]

    res_path = os.path.join(RESULTS_DIR, f"lv_exp4_ood_K{K}_M{M_eval}.pt")

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached OOD results from {res_path}...")
        data     = torch.load(res_path, weights_only=False)  # own cache, may hold numpy
        err_flux = data["err_flux"]
        err_time = data["err_time"]
        err_topo = data["err_topo"]
    else:
        try:
            cfg, model, A_er, adj_er = load_model(K)
        except Exception as e:
            print(f"  Skipping Exp 4 for K={K}: {e}")
            return

        t_mid = float((cfg.t_min + cfg.t_max) / 2.0)

        def eval_surr(A_mat: np.ndarray, adj_t: torch.Tensor,
                      t_val: float, s_val: float) -> float:
            cov_o = oracle_cov(A_mat, cfg, t_val, s_val)
            cov_s = surrogate_cov(model, A_mat, cfg, adj_t, M_eval, t_val, s_val)
            return frob_error(cov_s, cov_o)

        print("  -> Flux extrapolation ...")
        err_flux = [eval_surr(A_er, adj_er, t_mid, s) for s in flux_tests]

        print("  -> Time extrapolation ...")
        err_time = [eval_surr(A_er, adj_er, t, 1.0) for t in time_tests]

        print("  -> Topology transfer ...")
        # Unseen topology 1: Barabási-Albert (scale-free / hubs)
        G_ba   = nx.barabasi_albert_graph(K, m=min(3, K - 1), seed=42)
        A_ba   = nx.to_numpy_array(G_ba, dtype=np.float32)
        adj_ba = _build_adj(A_ba)

        # Unseen topology 2: Watts-Strogatz (small-world)
        G_ws   = nx.watts_strogatz_graph(K, k=min(4, K - 1), p=0.1, seed=42)
        A_ws   = nx.to_numpy_array(G_ws, dtype=np.float32)
        adj_ws = _build_adj(A_ws)

        err_topo = {
            "ER (Seen)":        eval_surr(A_er,  adj_er,  t_mid, 1.0),
            "BA (Scale-Free)":  eval_surr(A_ba,  adj_ba,  t_mid, 1.0),
            "WS (Small-World)": eval_surr(A_ws,  adj_ws,  t_mid, 1.0),
        }

        torch.save({"err_flux": err_flux, "err_time": err_time, "err_topo": err_topo}, res_path)
        print(f"  -> Saved OOD cache to {res_path}")

    # ── Console output ────────────────────────────────────────────────────────
    print(f"\n  [1] Flux Scale Generalization (Train range: 0.5 – 2.0)")
    for s, err in zip(flux_tests, err_flux):
        marker = "*" if s < 0.5 or s > 2.0 else " "
        print(f"      Flux = {s:>4.1f} {marker} : {err * 100:>6.2f}% error")

    print(f"\n  [2] Reference Time Generalization (Train range: 10.0 – 50.0)")
    for t, err in zip(time_tests, err_time):
        marker = "*" if t < 10.0 or t > 50.0 else " "
        print(f"      Time = {t:>5.1f} {marker} : {err * 100:>6.2f}% error")

    print("\n  [3] Graph Topology Transfer")
    for name, err in err_topo.items():
        print(f"      {name:<20}: {err * 100:>6.2f}% error")

    # ── Plots ─────────────────────────────────────────────────────────────────
    exp_fig_dir = os.path.join(FIG_DIR, "exp4")
    os.makedirs(exp_fig_dir, exist_ok=True)

    # Plot 1: Flux extrapolation
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(flux_tests, [e * 100 for e in err_flux], "o-", color=C_GREEDY,
            lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
    ax.axvspan(0.5, 2.0, color="gray", alpha=0.15, label="Train Dist")
    ax.set_xlabel("Mobility Flux Scale")
    ax.set_ylabel("Frob Error (%)")
    ax.set_title(f"Flux Extrapolation (K={K})", fontweight="bold")
    ax.legend(frameon=True, edgecolor="none")
    plt.tight_layout()
    path_flux = os.path.join(exp_fig_dir, f"lv_eval_exp4_ood_flux_K{K}.pdf")
    plt.savefig(path_flux)
    plt.close()

    # Plot 2: Time extrapolation
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(time_tests, [e * 100 for e in err_time], "s-", color=C_LYAP,
            lw=2.5, markersize=9, markeredgecolor="white", markeredgewidth=1.2)
    ax.axvspan(10.0, 50.0, color="gray", alpha=0.15, label="Train Dist")
    ax.set_xlabel("Reference Time (t*)")
    ax.set_ylabel("Frob Error (%)")
    ax.set_title(f"Time Extrapolation (K={K})", fontweight="bold")
    ax.legend(frameon=True, edgecolor="none")
    plt.tight_layout()
    path_time = os.path.join(exp_fig_dir, f"lv_eval_exp4_ood_time_K{K}.pdf")
    plt.savefig(path_time)
    plt.close()

    # Plot 3: Topology transfer
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.bar(
        list(err_topo.keys()),
        [e * 100 for e in err_topo.values()],
        color=[C_GREEDY, C_RANDOM, C_LW],
        edgecolor="white", linewidth=1.5, width=0.65,
    )
    ax.set_ylabel("Frob Error (%)")
    ax.set_title(f"Topology Transfer (K={K})", fontweight="bold")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
    plt.tight_layout()
    path_topo = os.path.join(exp_fig_dir, f"lv_eval_exp4_ood_topo_K{K}.pdf")
    plt.savefig(path_topo)
    plt.close()

    print(f"\n  -> Saved OOD plots to:")
    print(f"     - {path_flux}")
    print(f"     - {path_time}")
    print(f"     - {path_topo}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LV G-NCovE Evaluation Suite")
    parser.add_argument(
        "--K", type=int, nargs="+", default=[20],
        help="Graph sizes to evaluate (one checkpoint per K required in MODEL_DIR)",
    )
    parser.add_argument(
        "--M", type=int, default=50,
        help="LV snapshots fed to G-NCovE at inference (Exp 1, 2, 4)",
    )
    parser.add_argument(
        "--M-list", dest="m_list", default="25,50,100,200,500",
        help="Comma-separated M values for the Exp 3 sample-efficiency sweep",
    )
    parser.add_argument(
        "--exp", type=int, nargs="+", default=[1, 2, 3, 4],
        help="Experiments to run: 1=Fidelity  2=Speedup  3=M-Sweep  4=OOD",
    )
    parser.add_argument(
        "--trials", type=int, default=20,
        help="Repeated trials per M value for Exp 3 statistics",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-evaluation and overwrite cached results",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    m_list = [int(x) for x in args.m_list.split(",") if x.strip()]

    print(f"LV G-NCovE Evaluation Suite  |  device={device}  |  M={args.M}")

    if 1 in args.exp:
        for K in args.K:
            try:
                exp1_fidelity(K, args.M, force=args.force)
            except Exception as e:
                print(f"  Skipping Exp 1 for K={K}: {e}")

    if 2 in args.exp:
        exp2_speedup(args.K, args.M, force=args.force)

    if 3 in args.exp:
        for K in args.K:
            try:
                exp3_sample_efficiency(K, m_list, n_trials=args.trials, force=args.force)
            except Exception as e:
                print(f"  Skipping Exp 3 for K={K}: {e}")

    if 4 in args.exp:
        for K in args.K:
            try:
                exp4_ood_generalization(K, args.M, force=args.force)
            except Exception as e:
                print(f"  Skipping Exp 4 for K={K}: {e}")