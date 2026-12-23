"""
ncov_eval.py — Evaluation Suite for G-NCovE
====================================================================
Fast Information-Theoretic Surveillance in
Continuous Metapopulation Networks

This script evaluates the fixed Deep Sets G-NCovE surrogate 
(v2 with shrinkage) trained in ncov_main.py, including OOD generalization.
"""

import argparse
import contextlib
import io
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker

# Import the core components from our fixed main training script
from ncov import (
    NeuralCovEstimator, simulate_cle_sir, lyapunov_covariance,
    BETA, GAMMA, N_POP, T_STAR, OUTPUT_DIR, MODEL_DIR, COV_DIR, FIG_DIR,
    device
)

# Added Results Directory for caching
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Plot styling: shared with every other figure in the paper. See
# experiments/figstyle.py. These plots used to be drawn 6in wide at 14pt and then
# squeezed into a 3.34in column, which is why their labels came out half the size
# of the synthetic figures' on the same page.
# ─────────────────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import figstyle as fs
from greedy_rank1 import greedy_rank1

fs.use()

C_GREEDY = fs.color("gncove")
C_RANDOM = fs.color("random")
C_LW     = fs.color("highvar")
C_LYAP   = fs.color("lyapunov")

def get_graph(K):
    p_er = min(0.4, 10.0 / K)
    G = nx.erdos_renyi_graph(K, p=p_er, seed=42)
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(K, p=p_er)
    A = nx.adjacency_matrix(G).toarray().astype(float)
    
    A_hat = A + np.eye(K)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(A_hat.sum(axis=1)))
    norm_adj = D_inv_sqrt @ A_hat @ D_inv_sqrt
    adj_t = torch.tensor(norm_adj, dtype=torch.float32, device=device)
    return A, adj_t

def load_model(K):
    model = NeuralCovEstimator(K).to(device)
    model_path = os.path.join(MODEL_DIR, f"ncov_shrinkage_v2_K{K}_N10000_Ms100.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint missing at {model_path}. Train it first via ncov_main.py.")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model

# ─────────────────────────────────────────────────────────────────────────────
# Experiment 1: Covariance Fidelity
# ─────────────────────────────────────────────────────────────────────────────
def exp1_fidelity(K, M_eval, force=False):
    print(f"\n── Experiment 1: Covariance Fidelity (K={K}, M={M_eval}) ──────────")
    res_path = os.path.join(RESULTS_DIR, f"exp1_fidelity_K{K}_M{M_eval}.pt")

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached fidelity results from {res_path}...")
        # These caches are this project's own results and hold numpy arrays, which
        # torch 2.6+ refuses to unpickle under its weights_only default.
        data = torch.load(res_path, weights_only=False)
        cle_cov_large = data['cle_cov_large']
        surr_cov = data['surr_cov']
        lna_gap = data['lna_gap']
        frob_err = data['frob_err']
        spec_err = data['spec_err']
        lambda_min = data['lambda_min']
    else:
        A, adj_t = get_graph(K)
        model = load_model(K)

        # 1. Get true CLE covariance (Oracle)
        gt_path = os.path.join(COV_DIR, f"gt_cov_K{K}.npy")
        if os.path.exists(gt_path):
            cle_cov_large = np.load(gt_path)
        else:
            x_gt = simulate_cle_sir(20_000, K, A, device)
            cle_cov_large = np.cov(x_gt.cpu().numpy(), rowvar=False)

        # 2. Get Lyapunov Approximation
        lyap_cov = lyapunov_covariance(K, A)
        lna_gap = np.linalg.norm(cle_cov_large - lyap_cov, 'fro') / np.linalg.norm(cle_cov_large, 'fro')

        # 3. Get G-NCovE Surrogate
        t_test = torch.tensor([T_STAR], device=device)
        s_test = torch.tensor([1.0], device=device)
        Xe = simulate_cle_sir(M_eval, K, A, device, t_star=T_STAR, flux_scale=1.0)
        with torch.no_grad():
            Sp_final, _ = model(Xe.unsqueeze(0), t_test, s_test, adj_t)
            surr_cov = Sp_final.squeeze(0).cpu().numpy()

        # 4. Metrics
        frob_err = np.linalg.norm(surr_cov - cle_cov_large, 'fro') / np.linalg.norm(cle_cov_large, 'fro')
        
        eigvals, _ = np.linalg.eigh(surr_cov)
        lambda_min = eigvals.min()
        lambda_max = eigvals.max()
        
        true_eig, _ = np.linalg.eigh(cle_cov_large)
        spec_err = abs(lambda_max - true_eig.max()) / true_eig.max()

        torch.save({
            'cle_cov_large': cle_cov_large,
            'surr_cov': surr_cov,
            'lna_gap': lna_gap,
            'frob_err': frob_err,
            'spec_err': spec_err,
            'lambda_min': lambda_min
        }, res_path)
        print(f"  -> Saved fidelity metrics cache to {res_path}")

    print(f"   LNA-CLE Approx Gap         : {lna_gap*100:.2f}%")
    print(f"   Surrogate Frob Error       : {frob_err*100:.2f}%")
    print(f"   Spectral Error (lambda_max): {spec_err:.6f}")
    print(f"   PSD?                         {lambda_min > -1e-8}  (lambda_min={lambda_min:.2e})")

    # 5. Plot Heatmaps
    #
    # Two panels on one colour scale, which is the whole point: a reader can only
    # judge that the surrogate reproduces the oracle if both are keyed to the same
    # bar. The old version gave each panel its own identical colourbar, spending a
    # third of the width on the duplicate. The Frobenius error is printed on the
    # surrogate panel so the visual claim carries its number.
    vmin_val = 1e-8
    vmax_val = max(cle_cov_large.max(), surr_cov.max())
    norm = mcolors.LogNorm(vmin=vmin_val, vmax=vmax_val)

    fig, axes = plt.subplots(1, 2, figsize=(fs.COL, 2.06),
                             gridspec_kw=dict(wspace=0.18))

    # Two-line titles: at column width the panels are about 1.3in across and the
    # single-line versions ran into each other.
    for j, (ax_curr, mat, title) in enumerate(zip(
            axes, [cle_cov_large, surr_cov],
            [r'True CLE' '\n' r'$M{=}20\mathrm{k}$',
             'G-NCovE\n' rf'$M{{=}}{M_eval}$'])):
        mat_safe = np.clip(mat, 1e-8, None)
        im = ax_curr.imshow(mat_safe, cmap=fs.CMAP_SEQ, norm=norm)

        ax_curr.set_title(title, pad=3)
        ax_curr.set_xlabel('Patch')
        ax_curr.grid(False)
        if j == 0:
            ax_curr.set_ylabel('Patch')
        else:
            ax_curr.set_yticklabels([])
        ax_curr.xaxis.set_major_locator(mticker.MultipleLocator(25))
        ax_curr.yaxis.set_major_locator(mticker.MultipleLocator(25))
        ax_curr.tick_params(length=2.4, width=0.7)
        for s in ax_curr.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.7)
            s.set_edgecolor(fs.EDGE)

    axes[1].text(0.96, 0.06, rf'$\|\cdot\|_F$ err. {frob_err*100:.1f}\%'.replace('\\%', '%'),
                 transform=axes[1].transAxes, ha='right', va='bottom', fontsize=7.0,
                 color='#111111',
                 bbox=dict(boxstyle='square,pad=0.25', facecolor='white',
                           edgecolor=fs.EDGE, linewidth=0.6, alpha=0.92))

    cbar = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.02, aspect=16)
    cbar.outline.set_linewidth(0.7)
    cbar.outline.set_edgecolor(fs.EDGE)
    cbar.ax.tick_params(length=2.4, width=0.7)

    exp_fig_dir = os.path.join(FIG_DIR, 'exp1')
    os.makedirs(exp_fig_dir, exist_ok=True)
    plot_path = os.path.join(exp_fig_dir, f'eval_exp1_fidelity_K{K}.pdf')
    plt.savefig(plot_path)
    plt.close()
    print(f"  -> Saved figure to {plot_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Experiment 2: Inference Speedup
# ─────────────────────────────────────────────────────────────────────────────
def exp2_speedup(K_list, M_eval, n_trials=10, force=False):
    print(f"\n── Experiment 2: Inference Speedup (M={M_eval}) ──────────")
    print(f"  {'K':>4}   {'Lyap (ms)':>10}   {'Surr (ms)':>10}   {'Speedup':>8}")
    print("-" * 46)

    res_path = os.path.join(RESULTS_DIR, f"exp2_speedup_M{M_eval}.pt")
    
    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached speedup results from {res_path}...")
        # These caches are this project's own results and hold numpy arrays, which
        # torch 2.6+ refuses to unpickle under its weights_only default.
        data = torch.load(res_path, weights_only=False)
        lyap_times = data['lyap_times']
        surr_times = data['surr_times']
        eval_Ks = data['K_list']
        for K, t_lyap, t_surr in zip(eval_Ks, lyap_times, surr_times):
            speedup = t_lyap / t_surr if t_surr > 0 else 0
            print(f"  {K:>4}   {t_lyap:>10.1f}   {t_surr:>10.1f}   {speedup:>7.2f}x", flush=True)
    else:
        lyap_times = []
        surr_times = []
        eval_Ks = []

        for K in K_list:
            try:
                A, adj_t = get_graph(K)
                model = load_model(K)
            except Exception as e:
                continue
                
            t_test = torch.tensor([T_STAR], device=device)
            s_test = torch.tensor([1.0], device=device)

            # Time the Lyapunov ODE with the vectorized integrator that every placement
            # experiment uses (synthetic.integrate), on the same graph, flux and seeds.
            # ncov.lyapunov_covariance returns the same covariance but builds J and B with
            # Python loops over all pairs, so timing it would overstate the speedup about
            # 100-fold.
            from synthetic import integrate as lyapunov_integrate
            N_i = np.full(K, float(N_POP))
            F_np = np.asarray(A, dtype=np.float64) * 0.05 * N_POP
            X0 = np.zeros(K); X0[[0, min(3, K - 1)]] = 0.02
            l_ts = []
            for _ in range(n_trials):
                t0 = time.time()
                with contextlib.redirect_stdout(io.StringIO()):
                    lyapunov_integrate(K, N_i, F_np, BETA, GAMMA, X0, T_STAR)
                l_ts.append(time.time() - t0)
            t_lyap = np.median(l_ts) * 1000

            # Time Surrogate (Simulation + Forward Pass)
            s_ts = []
            with torch.no_grad():
                for _ in range(n_trials):
                    t0 = time.time()
                    X = simulate_cle_sir(M_eval, K, A, device, t_star=T_STAR)
                    model(X.unsqueeze(0), t_test, s_test, adj_t)
                    s_ts.append(time.time() - t0)
            t_surr = np.median(s_ts) * 1000

            lyap_times.append(t_lyap)
            surr_times.append(t_surr)
            eval_Ks.append(K)
            
            # Print row immediately so it doesnt look frozen
            speedup = t_lyap / t_surr if t_surr > 0 else 0
            print(f"  {K:>4}   {t_lyap:>10.1f}   {t_surr:>10.1f}   {speedup:>7.2f}x", flush=True)
            
        torch.save({'lyap_times': lyap_times, 'surr_times': surr_times, 'K_list': eval_Ks}, res_path)
        print(f"  -> Saved speedup metrics cache to {res_path}")

    # Plot
    if len(eval_Ks) > 1:
        # Two curves need two words, not a legend box parked over the data. Each
        # curve is labelled where it runs, and the gap between them carries the
        # number the experiment exists to report.
        fig, ax = plt.subplots(figsize=(fs.COL, 2.32))
        ax.plot(eval_Ks, lyap_times, **fs.line("lyapunov", label=None))
        ax.plot(eval_Ks, surr_times, **fs.line("gncove", label=None))

        ax.set_xlabel(r'Graph size $K$')
        ax.set_ylabel('Inference time (ms)')
        ax.set_yscale('log')
        ax.set_xlim(min(eval_Ks) - 3, max(eval_Ks) + 3)
        ax.set_ylim(min(surr_times) / 3.0, max(lyap_times) * 4.0)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10))

        # The curves cross, so each label sits beside the right end of its own curve,
        # clear of the speedup boxes between them.
        ax.annotate('Lyapunov ODE', xy=(eval_Ks[-2], lyap_times[-2]),
                    xytext=(-8, 6), textcoords='offset points',
                    ha='right', va='bottom', color=C_LYAP, fontweight='bold')
        ax.annotate('G-NCovE (ours)', xy=(eval_Ks[-1], surr_times[-1]),
                    xytext=(0, -8), textcoords='offset points',
                    ha='right', va='top', color=C_GREEDY, fontweight='bold')

        # The gap between the curves is shaded and the speedup is written at every K,
        # so the figure shows the factor growing with the network instead of stating
        # it once at K=50.
        ax.fill_between(eval_Ks, surr_times, lyap_times, color='#8C8C8C', alpha=0.10,
                        lw=0, zorder=1)
        for k, t_l, t_s in zip(eval_Ks, lyap_times, surr_times):
            if t_s <= 0:
                continue
            ax.plot([k, k], [t_s * 1.25, t_l / 1.25], color='#8C8C8C', lw=0.8,
                    ls=(0, (1.5, 1.5)), zorder=2)
            r = t_l / t_s
            # Where the curves cross the box would sit on them, so it goes above.
            y_box = np.sqrt(t_l * t_s) if not 0.75 < r < 1.33 else max(t_l, t_s) * 1.7
            ax.text(k, y_box, rf'$\times{r:.1f}$' if r < 10 else rf'$\times{r:.0f}$', ha='center',
                    va='center', fontsize=7.6, fontweight='bold', color='#2B2B2B', zorder=3,
                    bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                              edgecolor='#BDBDBD', linewidth=0.6))

        plt.tight_layout(pad=0.3)

        exp_fig_dir = os.path.join(FIG_DIR, 'exp2')
        os.makedirs(exp_fig_dir, exist_ok=True)
        plot_path = os.path.join(exp_fig_dir, 'eval_exp2_speedup.pdf')
        plt.savefig(plot_path)
        plt.close()
        print(f"  -> Saved figure to {plot_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Experiment 3: Mutual Information (GREEDY-CMI)
# ─────────────────────────────────────────────────────────────────────────────
def compute_mi(cov, A):
    r"""Computes Mutual Information I(Z_A ; Z_{V \ A}) assuming Gaussianity."""
    K = cov.shape[0]
    V_A = [i for i in range(K) if i not in A]
    if len(A) == 0 or len(V_A) == 0:
        return 0.0
        
    cov_A = cov[np.ix_(A, A)]
    cov_VA = cov[np.ix_(V_A, V_A)]
    
    # Add numerical nugget to prevent slogdet collapse
    nug = 1e-7
    cov_A_stab = cov_A + np.eye(len(A)) * nug
    cov_VA_stab = cov_VA + np.eye(len(V_A)) * nug
    cov_stab = cov + np.eye(K) * nug
    
    _, logdet_A = np.linalg.slogdet(cov_A_stab)
    _, logdet_VA = np.linalg.slogdet(cov_VA_stab)
    _, logdet_full = np.linalg.slogdet(cov_stab)
    
    return 0.5 * (logdet_A + logdet_VA - logdet_full)

def greedy_cmi(cov, budget):
    """Algorithm 2 from the paper (standard greedy submodular maximization)."""
    A = []
    V = list(range(cov.shape[0]))
    history = []
    
    for _ in range(budget):
        best_gain = -np.inf
        best_v = -1
        current_mi = compute_mi(cov, A)
        
        for v in V:
            if v in A: continue
            gain = compute_mi(cov, A + [v]) - current_mi
            if gain > best_gain:
                best_gain = gain
                best_v = v
                
        A.append(best_v)
        history.append(list(A))
    return history

def mi_target(cov, A, w):
    r"""I(X_A; Z) for Z = w^T X under a Gaussian with covariance `cov` (Eq. 9 of the paper):
    0.5 * log(Var(Z) / Var(Z | X_A))."""
    A = list(A)
    if not A:
        return 0.0
    vz = float(w @ cov @ w)
    u = cov[A] @ w                                   # Cov(X_A, Z)
    post = vz - float(u @ np.linalg.solve(cov[np.ix_(A, A)] + 1e-12 * np.eye(len(A)), u))
    return 0.5 * np.log(vz / max(post, 1e-20 * vz))


def exp3_end_to_end_mi(K, M_eval, B_max, n_inst=20, force=False,
                       t_range=(20.0, 40.0), flux_range=(0.8, 1.5), objective="itsnds"):
    """Downstream placement quality under each covariance estimator.

    objective="itsnds" (the paper's figure): every estimator's covariance is handed to
    Greedy-CMI (greedy_rank1, unit costs) for the ITSNDS objective I(X_A; Z), with Z the
    mean infected share (uniform weights: every patch has the same population), and each
    chosen set is scored by I(X_A; Z) under the oracle covariance. The sample covariance
    of the same M_eval trajectories that G-NCovE reads is a fourth estimator.
    objective="krause": the earlier version, which chose and scored the sets by the
    spatial mutual information I(X_A; X_{V \\ A}) of Krause et al.

    `t_range` and `flux_range` set the regime the instances are drawn from. Both
    default to the values the cached K=30/40/50 results were produced with, so the
    default call still reproduces them bit for bit; a non-default regime writes to
    its own cache file. Keep both inside the training support (t* in [10, 50],
    flux scale in [0.5, 2.0] per ncov.py), or this stops being an in-distribution
    comparison and turns into the OOD experiment.
    """
    print(f"\n── Experiment 3: End-to-End MI Quality / Greedy-CMI Gap ({objective}) ───────────")
    print(f"  K = {K},  n_inst = {n_inst},  B_max = {B_max}")
    print(f"  t* ~ U{t_range},  flux ~ U{flux_range}")

    tag = ""
    if (t_range, flux_range) != ((20.0, 40.0), (0.8, 1.5)):
        tag = f"_t{t_range[0]:g}-{t_range[1]:g}_f{flux_range[0]:g}-{flux_range[1]:g}"
    stem = "exp3_mi" if objective == "krause" else "exp3_itsnds"
    res_path = os.path.join(RESULTS_DIR, f"{stem}_K{K}_M{M_eval}_B{B_max}{tag}.pt")
    w = np.full(K, 1.0 / K)
    mi_samp_all = {b: [] for b in range(1, B_max + 1)}

    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached MI results from {res_path}...")
        # These caches are this project's own results and hold numpy arrays, which
        # torch 2.6+ refuses to unpickle under its weights_only default.
        data = torch.load(res_path, weights_only=False)
        mi_true_all = data['mi_true_all']
        mi_surr_all = data['mi_surr_all']
        mi_lyap_all = data.get('mi_lyap_all', {b: [] for b in range(1, B_max + 1)}) # Graceful fallback if old cache
        mi_samp_all = data.get('mi_samp_all', mi_samp_all)
    else:
        try:
            A, adj_t = get_graph(K)
            model = load_model(K)
        except Exception as e:
            print(f"Skipping Exp 3 for K={K}: {str(e)}")
            return

        np.random.seed(42)
        t_stars = np.random.uniform(t_range[0], t_range[1], size=n_inst)
        f_scales = np.random.uniform(flux_range[0], flux_range[1], size=n_inst)
        if objective == "itsnds":
            torch.manual_seed(42)       # the CLE trajectories; the krause runs left torch unseeded

        mi_true_all = {b: [] for b in range(1, B_max + 1)}
        mi_surr_all = {b: [] for b in range(1, B_max + 1)}
        mi_lyap_all = {b: [] for b in range(1, B_max + 1)}
        
        for idx in range(n_inst):
            t_b = t_stars[idx]
            s_b = f_scales[idx]
            
            # 1. ORACLE Covariance (M=5000)
            X_oracle = simulate_cle_sir(5000, K, A, device, t_star=t_b, flux_scale=s_b)
            Xc = X_oracle - X_oracle.mean(dim=0, keepdim=True)
            cov_oracle = (Xc.T @ Xc) / 4999.0
            cov_oracle = cov_oracle.cpu().numpy()
            
            # 2. SURROGATE Covariance (M=M_eval)
            X_surr = simulate_cle_sir(M_eval, K, A, device, t_star=t_b, flux_scale=s_b)
            with torch.no_grad():
                t_emb = torch.tensor([t_b], dtype=torch.float32, device=device)
                s_emb = torch.tensor([s_b], dtype=torch.float32, device=device)
                Sp_final, _ = model(X_surr.unsqueeze(0), t_emb, s_emb, adj_t)
                cov_surr = Sp_final.squeeze(0).cpu().numpy()

            # 3. LYAPUNOV Covariance
            # Temporarily apply the flux scale to A to match conditions for this trial
            A_scaled = A * s_b
            if objective == "itsnds":
                # The integrator of the placement experiments, as in Experiment 2. It returns
                # the covariance of ncov.lyapunov_covariance in a fraction of the time.
                from synthetic import integrate as lyapunov_integrate
                X0 = np.zeros(K); X0[[0, min(3, K - 1)]] = 0.02
                with contextlib.redirect_stdout(io.StringIO()):
                    _, _, cov_lyap, _, _ = lyapunov_integrate(
                        K, np.full(K, float(N_POP)), A_scaled * 0.05 * N_POP, BETA, GAMMA, X0, t_b)
                assert cov_lyap.shape == (K, K)
            else:
                cov_lyap = lyapunov_covariance(K, A_scaled, t_star=t_b)
                
            if objective == "krause":
                # 4. Greedy on the spatial MI under all three
                hist_true = greedy_cmi(cov_oracle, B_max)
                hist_surr = greedy_cmi(cov_surr, B_max)
                hist_lyap = greedy_cmi(cov_lyap, B_max)

                # 5. Evaluate ALL sets on the ORACLE ground truth
                for b in range(1, B_max + 1):
                    mi_true_all[b].append(compute_mi(cov_oracle, hist_true[b-1]))
                    mi_surr_all[b].append(compute_mi(cov_oracle, hist_surr[b-1]))
                    mi_lyap_all[b].append(compute_mi(cov_oracle, hist_lyap[b-1]))
            else:
                # 4. Greedy-CMI for I(X_A; Z) under all four estimators (Greedy-CMI
                # adds nodes in order, so the first b nodes are its set at budget b)
                cov_samp = np.cov(X_surr.double().cpu().numpy(), rowvar=False)
                order = {k: list(greedy_rank1(c, w, B_max)) for k, c in
                         (("true", cov_oracle), ("surr", cov_surr), ("lyap", cov_lyap), ("samp", cov_samp))}

                # 5. Score ALL sets by I(X_A; Z) under the ORACLE covariance
                for b in range(1, B_max + 1):
                    for k, store in (("true", mi_true_all), ("surr", mi_surr_all),
                                     ("lyap", mi_lyap_all), ("samp", mi_samp_all)):
                        store[b].append(mi_target(cov_oracle, order[k][:b], w))

            # UPDATED: Progress logging prints on every iteration now so it doesn't appear frozen
            avg_gap_surr = np.mean([mi_true_all[B_max][i] - mi_surr_all[B_max][i] for i in range(len(mi_true_all[B_max]))])
            avg_gap_lyap = np.mean([mi_true_all[B_max][i] - mi_lyap_all[B_max][i] for i in range(len(mi_true_all[B_max]))])
            print(f"    trial {idx+1:>2}/{n_inst} | mean ΔI_surr={avg_gap_surr:.4f} nats, ΔI_lyap={avg_gap_lyap:.4f} nats", flush=True)
                
        # Cache the results
        torch.save({'mi_true_all': mi_true_all, 'mi_surr_all': mi_surr_all, 'mi_lyap_all': mi_lyap_all,
                    'mi_samp_all': mi_samp_all, 'objective': objective,
                    't_stars': t_stars, 'f_scales': f_scales}, res_path)
        print(f"  -> Saved MI metrics cache to {res_path}")
            
    # Print Summary Table
    print(f"\n  K={K} — MI gap summary (mean ΔI in nats, lower is better):")
    print(f"     B     MI_true     MI_surr     ΔI_surr     MI_lyap     ΔI_lyap")
    print("-" * 62)
    
    plot_x = list(range(1, B_max + 1))
    plot_y_true = []
    plot_y_surr = []
    plot_y_lyap = []
    
    for b in range(1, B_max + 1):
        m_true = np.mean(mi_true_all[b])
        m_surr = np.mean(mi_surr_all[b])
        m_lyap = np.mean(mi_lyap_all[b]) if len(mi_lyap_all[b]) > 0 else 0
        
        d_surr = m_true - m_surr
        d_lyap = m_true - m_lyap
        
        plot_y_true.append(m_true)
        plot_y_surr.append(m_surr)
        plot_y_lyap.append(m_lyap)
        print(f"    {b:>2}      {m_true:.4f}      {m_surr:.4f}      {d_surr:.4f}      {m_lyap:.4f}      {d_lyap:.4f}"
              + (f"   sample {np.mean(mi_samp_all[b]):.4f}" if mi_samp_all[b] else ""))

    # Plot
    #
    # The three MI curves lie within a few hundredths of a nat of one another, so the
    # earlier two-panel version spent most of its area on curves drawn on top of each
    # other. The figure now plots what the experiment measures: the mutual information
    # of each estimator's sensor sets as a percentage of the oracle's. The line is the
    # ratio of the mean curves (the number the text quotes), and the band is a bootstrap
    # 95% interval over the instances. The time to compute one covariance at this K, from
    # Experiment 2's cache, goes in the legend so accuracy can be read against cost.
    has_lyap = sum(plot_y_lyap) > 0
    T = np.array([mi_true_all[b] for b in plot_x])
    boot = np.random.default_rng(0).integers(0, T.shape[1], size=(2000, T.shape[1]))

    def share(Mx):
        mean = Mx.mean(axis=1) / T.mean(axis=1) * 100
        bs = Mx[:, boot].mean(axis=2) / T[:, boot].mean(axis=2) * 100
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=1)
        return mean, lo, hi

    cost = {}
    sp_path = os.path.join(RESULTS_DIR, f"exp2_speedup_M{M_eval}.pt")
    if os.path.exists(sp_path):
        sp = torch.load(sp_path, weights_only=False)
        if K in list(sp['K_list']):
            i = list(sp['K_list']).index(K)
            cost = {"gncove": sp['surr_times'][i] / 1000.0, "lyapunov": sp['lyap_times'][i] / 1000.0}

    series = [("gncove", np.array([mi_surr_all[b] for b in plot_x]), rf"G-NCovE ($M{{=}}{M_eval}$)")]
    if has_lyap:
        series.append(("lyapunov", np.array([mi_lyap_all[b] for b in plot_x]), "Lyapunov ODE"))
    if all(mi_samp_all[b] for b in plot_x):
        series.append(("sample", np.array([mi_samp_all[b] for b in plot_x]), rf"sample cov. ($M{{=}}{M_eval}$)"))
    # one summary line per estimator, the numbers the appendix text quotes
    for key, Mx, lab in series:
        m = Mx.mean(axis=1) / T.mean(axis=1) * 100
        print(f"  {key}: {m.min():.1f}% to {m.max():.1f}% of the oracle MI (B=1..{B_max}), "
              f"{m[-1]:.1f}% at B={B_max}")

    fig, ax = plt.subplots(figsize=(fs.COL, 2.25))
    ax.axhline(100.0, color=fs.color("oracle"), lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.text(plot_x[-1], 100.25, r"oracle CLE ($M{=}5000$)", ha="right", va="bottom",
            fontsize=7.4, color=fs.color("oracle"))
    lows, highs = [], []
    for key, Mx, lab in series:
        if key in cost:
            sec = cost[key]
            lab += f", {sec:.2f} s" if sec < 1 else f", {sec:.0f} s"
        m, lo, hi = share(Mx)
        lows.append(lo.min())
        highs.append(hi.max())
        ax.fill_between(plot_x, lo, hi, color=fs.color(key), alpha=0.16, lw=0, zorder=1)
        ax.plot(plot_x, m, **fs.line(key, label=lab))
    ax.set_xlabel(r'Sensor budget $B$')
    ax.set_ylabel('MI of chosen sensors\n(% of oracle)' if objective == "krause"
                  else '$I(\\mathbf{X}_A; Z)$ of chosen\nsensors (% of oracle)')
    ax.set_xlim(plot_x[0] - 0.4, plot_x[-1] + 0.4)
    if objective == "krause":
        ax.set_ylim(np.floor(min(lows)) - 1.0, 101.6)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    else:
        lo_y = np.floor(min(lows)) - 1.0
        ax.set_ylim(lo_y, max(101.6, np.ceil(max(highs)) + 0.6))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5, integer=True))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(3))
    # Legend above the axes, as in the synthetic MI and MMSE figures. Inside the axes
    # it covered the lower edge of the G-NCovE band.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=2.0, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.2)

    plt.tight_layout(pad=0.3)

    exp_fig_dir = os.path.join(FIG_DIR, 'exp3')
    os.makedirs(exp_fig_dir, exist_ok=True)
    plot_path = os.path.join(exp_fig_dir, f'eval_exp3_mi_gap_K{K}.pdf' if objective == "krause"
                             else f'eval_exp3_itsnds_K{K}.pdf')
    plt.savefig(plot_path)
    plt.close()
    print(f"  -> Saved figure to {plot_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Experiment 4: Out-of-Distribution (OOD) Generalization
# ─────────────────────────────────────────────────────────────────────────────
def exp4_ood_generalization(K, M_eval, force=False):
    print(f"\n── Experiment 4: OOD Generalization (K={K}, M={M_eval}) ─────────")
    res_path = os.path.join(RESULTS_DIR, f"exp4_ood_K{K}_M{M_eval}.pt")

    # Define test ranges (bold values are inside the training distribution)
    flux_tests = [0.1, 0.5, 1.0, 2.0, 4.0, 6.0]      # Train: [0.5, 2.0]
    time_tests = [5.0, 10.0, 30.0, 50.0, 80.0,100.0] # Train: [10.0, 50.0]
    
    if os.path.exists(res_path) and not force:
        print(f"  -> Loading cached OOD results from {res_path}...")
        # These caches are this project's own results and hold numpy arrays, which
        # torch 2.6+ refuses to unpickle under its weights_only default.
        data = torch.load(res_path, weights_only=False)
        err_flux = data['err_flux']
        err_time = data['err_time']
        err_topo = data['err_topo']
    else:
        try:
            model = load_model(K)
            A_er, adj_er = get_graph(K) # Seen topology
        except Exception as e:
            print(f"Skipping Exp 4 for K={K}: {str(e)}")
            return

        def eval_surrogate(A_mat, adj_tensor, t_val, s_val):
            """Helper to compute Frobenius error vs 5000-sample Oracle CLE"""
            X_oracle = simulate_cle_sir(5000, K, A_mat, device, t_star=t_val, flux_scale=s_val)
            Xc = X_oracle - X_oracle.mean(dim=0, keepdim=True)
            cov_true = ((Xc.T @ Xc) / 4999.0).cpu().numpy()

            X_surr = simulate_cle_sir(M_eval, K, A_mat, device, t_star=t_val, flux_scale=s_val)
            with torch.no_grad():
                t_emb = torch.tensor([t_val], dtype=torch.float32, device=device)
                s_emb = torch.tensor([s_val], dtype=torch.float32, device=device)
                Sp_final, _ = model(X_surr.unsqueeze(0), t_emb, s_emb, adj_tensor)
                cov_surr = Sp_final.squeeze(0).cpu().numpy()

            return np.linalg.norm(cov_surr - cov_true, 'fro') / np.linalg.norm(cov_true, 'fro')

        print("  -> Testing Flux Extrapolation...")
        err_flux = [eval_surrogate(A_er, adj_er, T_STAR, s) for s in flux_tests]

        print("  -> Testing Time Extrapolation...")
        err_time = [eval_surrogate(A_er, adj_er, t, 1.0) for t in time_tests]

        print("  -> Testing Topology Transfer...")
        # Unseen Topology 1: Barabási-Albert (Scale-Free / Hubs)
        G_ba = nx.barabasi_albert_graph(K, m=min(3, K-1), seed=42)
        A_ba = nx.adjacency_matrix(G_ba).toarray().astype(float)
        A_hat_ba = A_ba + np.eye(K)
        D_inv_sqrt_ba = np.diag(1.0 / np.sqrt(A_hat_ba.sum(axis=1)))
        adj_ba = torch.tensor(D_inv_sqrt_ba @ A_hat_ba @ D_inv_sqrt_ba, dtype=torch.float32, device=device)

        # Unseen Topology 2: Watts-Strogatz (Small-World)
        G_ws = nx.watts_strogatz_graph(K, k=min(4, K-1), p=0.1, seed=42)
        A_ws = nx.adjacency_matrix(G_ws).toarray().astype(float)
        A_hat_ws = A_ws + np.eye(K)
        D_inv_sqrt_ws = np.diag(1.0 / np.sqrt(A_hat_ws.sum(axis=1)))
        adj_ws = torch.tensor(D_inv_sqrt_ws @ A_hat_ws @ D_inv_sqrt_ws, dtype=torch.float32, device=device)

        err_topo = {
            'ER (Seen)': eval_surrogate(A_er, adj_er, T_STAR, 1.0),
            'BA (Scale-Free)': eval_surrogate(A_ba, adj_ba, T_STAR, 1.0),
            'WS (Small-World)': eval_surrogate(A_ws, adj_ws, T_STAR, 1.0)
        }

        torch.save({'err_flux': err_flux, 'err_time': err_time, 'err_topo': err_topo}, res_path)

    # ── Console Output ───────────────────────────────────────────────────────
    print("\n   [1] Flux Scale Generalization (Train range: 0.5 - 2.0)")
    for s, err in zip(flux_tests, err_flux):
        marker = "*" if s < 0.5 or s > 2.0 else " "
        print(f"      Flux = {s:>3.1f} {marker} : {err*100:>6.2f}% error")

    print("\n   [2] Reference Time Generalization (Train range: 10.0 - 50.0)")
    for t, err in zip(time_tests, err_time):
        marker = "*" if t < 10.0 or t > 50.0 else " "
        print(f"      Time = {t:>4.1f} {marker} : {err*100:>6.2f}% error")

    print("\n   [3] Graph Topology Transfer")
    for name, err in err_topo.items():
        print(f"      {name:<17}: {err*100:>6.2f}% error")

    # ── Plotting ─────────────────────────────────────────────────────────────
    exp_fig_dir = os.path.join(FIG_DIR, 'exp4')
    os.makedirs(exp_fig_dir, exist_ok=True)

    # Plot 1: Flux Extrapolation
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(flux_tests, [e*100 for e in err_flux], 'o-', color=C_GREEDY, lw=2.5, markersize=9, markeredgecolor='white', markeredgewidth=1.2)
    ax.axvspan(0.5, 2.0, color='gray', alpha=0.15, label='Train Dist')
    ax.set_xlabel('Mobility Flux Scale')
    ax.set_ylabel('Frob Error (%)')
    ax.set_title(f'Flux Extrapolation (K={K})', fontweight='bold')
    ax.legend(frameon=True, edgecolor='none')
    plt.tight_layout()
    path_flux = os.path.join(exp_fig_dir, f'eval_exp4_ood_flux_K{K}.pdf')
    plt.savefig(path_flux)
    plt.close()

    # Plot 2: Time Extrapolation
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.plot(time_tests, [e*100 for e in err_time], 's-', color=C_LYAP, lw=2.5, markersize=9, markeredgecolor='white', markeredgewidth=1.2)
    ax.axvspan(10.0, 50.0, color='gray', alpha=0.15, label='Train Dist')
    ax.set_xlabel('Reference Time (t*)')
    ax.set_ylabel('Frob Error (%)')
    ax.set_title(f'Time Extrapolation (K={K})', fontweight='bold')
    ax.legend(frameon=True, edgecolor='none')
    plt.tight_layout()
    path_time = os.path.join(exp_fig_dir, f'eval_exp4_ood_time_K{K}.pdf')
    plt.savefig(path_time)
    plt.close()

    # Plot 3: Topology Transfer
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    ax.bar(list(err_topo.keys()), [e*100 for e in err_topo.values()], color=[C_GREEDY, C_RANDOM, C_LW], edgecolor='white', linewidth=1.5, width=0.65)
    ax.set_ylabel('Frob Error (%)')
    ax.set_title(f'Topology Transfer (K={K})', fontweight='bold')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha='right')
    plt.tight_layout()
    path_topo = os.path.join(exp_fig_dir, f'eval_exp4_ood_topo_K{K}.pdf')
    plt.savefig(path_topo)
    plt.close()

    print(f"\n  -> Saved OOD plots to:")
    print(f"     - {path_flux}")
    print(f"     - {path_time}")
    print(f"     - {path_topo}")

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, nargs="+", default=[10, 20, 30, 40, 50],
                        help="Graph sizes to evaluate")
    parser.add_argument("--M", type=int, default=50,
                        help="Number of CLE samples used for inference")
    parser.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3, 4],
                        help="Experiments to run (1, 2, 3, 4)")
    parser.add_argument("--budget", type=int, default=15,
                        help="B_max budget for GREEDY-CMI (Exp 3)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-evaluation (overwrite caches)")
    parser.add_argument("--t-range", type=float, nargs=2, default=[20.0, 40.0],
                        metavar=("TMIN", "TMAX"),
                        help="Exp 3: surveillance horizons to draw from (training support is 10 to 50)")
    parser.add_argument("--flux-range", type=float, nargs=2, default=[0.8, 1.5],
                        metavar=("FMIN", "FMAX"),
                        help="Exp 3: mobility scales to draw from (training support is 0.5 to 2.0)")
    parser.add_argument("--objective", choices=["itsnds", "krause"], default="itsnds",
                        help="Exp 3: itsnds = Greedy-CMI for I(X_A; Z) (the paper's figure); "
                             "krause = the earlier greedy on the spatial MI of Krause et al.")
    args = parser.parse_args()

    print(f"Running G-NCovE Evaluation Suite (M={args.M})")
    
    if 1 in args.exp:
        # Evaluate fidelity for all specified graph sizes K
        for k in args.K:
            try:
                exp1_fidelity(k, args.M, force=args.force)
            except Exception as e:
                print(f"Skipping Exp 1 for K={k}: {str(e)}")
        
    if 2 in args.exp:
        exp2_speedup(args.K, args.M, force=args.force)
        
    if 3 in args.exp:
        # We test MI quality on a reasonably sized graph (e.g. 30 if available)
        k_target = 30 if 30 in args.K else args.K[-1]
        exp3_end_to_end_mi(k_target, args.M, args.budget, force=args.force,
                           t_range=tuple(args.t_range), flux_range=tuple(args.flux_range),
                           objective=args.objective)
        
    if 4 in args.exp:
        for k in args.K:
            exp4_ood_generalization(k, args.M, force=args.force)