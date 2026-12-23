"""
synthetic.py: E1, sensor placement on the synthetic SIR metapopulation
=====================================================================

Builds the Erdos-Renyi metapopulation of E1 (K = 30 patches, log-uniform populations, daily flux
0.04 N_i times U[0.4, 2] per edge), seeds the outbreak in the lowest-degree patch, and integrates
the deterministic SIR ODE jointly with the 2K x 2K Lyapunov ODE of the Linear Noise Approximation.
Placement uses the K x K infected block of the covariance at t* = 30 days.

It then runs Greedy-CMI (Algorithm 1 with unit costs, greedy_rank1.py) and the baselines
(High-Variance, Degree, Betweenness, Population-Weighted, Random) for budgets 1 to K/2, and
writes into SYNTHETIC/SEIR/outputs/, next to this file:

  network.pdf              the metapopulation graph with the Greedy-CMI sensors at B = 4
  fig2a_sir.pdf .. fig2d_covariance.pdf   SIR trajectory, LNA variances, means, correlations
  mi_budget.pdf, mmse.pdf  I(X_A; Z) and Var(Z | X_A) / Var(Z) against the budget
  mi_mmse.pdf              both panels page-wide
  mi_mmse_col.pdf          both panels in one column (Figure 2 of the paper)
  placement.json           the sweeps that placement_table.py reads for Table 1

EPIDEMIC/real.py reuses the functions of this file for the county networks of E2.

Usage, from experiments/ (the outputs land next to this file from any folder):
    python SYNTHETIC/SEIR/synthetic.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
from scipy.integrate import solve_ivp
import json, warnings, os, sys

warnings.filterwarnings("ignore")

# The paper's figures all share one look; see experiments/figstyle.py for why.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import figstyle as fs
from greedy_rank1 import greedy_rank1

fs.use()

# SIR compartments
S_COLOR = fs.S_COLOR
I_COLOR = fs.I_COLOR
R_COLOR = fs.R_COLOR

# Algorithm lines (fig3, fig4) come from figstyle's series map, so the colours,
# dashes and markers match the G-NCovE evaluation and the appendix plots.
C_GREEDY  = fs.color("greedy")
C_HIGHVAR = fs.color("highvar")
C_DEGCENT = fs.color("degree")
C_BETWEEN = fs.color("between")
C_RANDOM  = fs.color("random")
C_POPW    = fs.color("popw")

# Network sensor ring (fig1)
C_SENSOR = fs.color("greedy")

# Legacy aliases used by fig2a
SKY  = S_COLOR
RED  = I_COLOR
SAGE = R_COLOR

# Outputs go next to this file, wherever the script is run from, so that
# placement_table.py reads what a re-run writes. EPIDEMIC/real.py overrides OUT.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. NETWORK MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build(K=30, seed=7, fbar=0.04):
    """
    Erdős–Rényi metapopulation with K patches.
    """
    rng = np.random.default_rng(seed)
    G   = nx.erdos_renyi_graph(K, p=0.20, seed=seed)
    if not nx.is_connected(G):
        cc = list(nx.connected_components(G))
        for i in range(len(cc) - 1):
            G.add_edge(list(cc[i])[0], list(cc[i+1])[0])
    G   = nx.convert_node_labels_to_integers(G)
    K   = G.number_of_nodes()
    N_i = np.exp(rng.uniform(np.log(50_000), np.log(1_000_000), K))
    
    F   = np.zeros((K, K))
    for u, v in G.edges():
        F[u, v] = fbar * rng.uniform(0.4, 2.0) * N_i[u]
        F[v, u] = fbar * rng.uniform(0.4, 2.0) * N_i[v]
        
    return G, K, N_i, F


# ══════════════════════════════════════════════════════════════════════════════
# 2. SIR + LYAPUNOV ODE
# ══════════════════════════════════════════════════════════════════════════════

def integrate(K, N_i, F, beta, gamma, X0, T, dt=0.2, S0=None):
    """
    Jointly integrate the deterministic SIR metapopulation ODE and the
    full-epidemic SIR Lyapunov ODE (Appendix B.2, eqs. 46–53, 67–70).

    State layout for the 2K-dim SIR system:
      Y[2i]   = s_i  (susceptible fraction of patch i)
      Y[2i+1] = ι_i  (infected   fraction of patch i)

    The covariance Σ ∈ ℝ^{2K×2K} evolves via:
      dΣ/dt = J Σ + Σ Jᵀ + B̃,  Σ(0) = 0
    where J = A(t) + M(t) (eqs. 51–53) and B̃ has 2×2 block structure
    (eqs. 67–70).

    Returns
    -------
    mu_iota : (K,)  deterministic infected fractions at t=T
    Sig_II  : (K,K) covariance sub-block for infected fractions (used by MI)
    Sig_full: (2K,2K) full covariance (for Lyapunov figures)
    sol     : ODE solution object (dense_output=True)
    """
    outf = F.sum(axis=1)   # total outgoing flux from each patch

    def rhs(t, yflat):
        # ── unpack ────────────────────────────────────────────────────────────
        Y    = yflat[:2*K]                       # deterministic mean (2K)
        Sig  = yflat[2*K:].reshape(2*K, 2*K)    # covariance (2K×2K)

        s  = np.clip(Y[0::2], 0., 1.)   # susceptible fractions
        io = np.clip(Y[1::2], 0., 1.)   # infected fractions

        # ── deterministic SIR drift (eq. 46) ─────────────────────────────────
        dY = np.zeros(2*K)
        # flux_in_s[i]  = Σ_{j≠i} f_ji * s_j / N_i
        # flux_in_io[i] = Σ_{j≠i} f_ji * ι_j / N_i
        flux_in_s  = (F.T @ s)  / N_i   # (K,)  — includes j=i term which is 0 (no self-loops)
        flux_in_io = (F.T @ io) / N_i
        dY[0::2] = -beta * s * io - (outf * s)  / N_i + flux_in_s
        dY[1::2] =  beta * s * io - gamma * io  - (outf * io) / N_i + flux_in_io

        # ── Jacobian J = A(t) + M(t) (eqs. 51–53, 67–68) ────────────────────
        J = np.zeros((2*K, 2*K))

        # Local epidemic blocks A_i − d_i I₂  (eq. 51–52, 67)
        for i in range(K):
            d_i = outf[i] / N_i[i]
            # 2×2 local block A_i (eq. 52)
            #   row s_i: [-β ῑ_i − d_i,  -β s̄_i       ]
            #   row ι_i: [ β ῑ_i,          β s̄_i − γ − d_i]
            r, c = 2*i, 2*i
            J[r,   c]   = -beta * io[i] - d_i
            J[r,   c+1] = -beta * s[i]
            J[r+1, c]   =  beta * io[i]
            J[r+1, c+1] =  beta * s[i] - gamma - d_i

        # Off-diagonal mobility blocks M_ij = (f_ji / N_i) I₂  (eq. 53, 68)
        for i in range(K):
            for j in range(K):
                if i != j:
                    m = F[j, i] / N_i[i]
                    J[2*i,   2*j]   = m
                    J[2*i+1, 2*j+1] = m

        # ── Diffusion matrix B̃ with 2×2 block structure (eqs. 69–70) ─────────
        B = np.zeros((2*K, 2*K))

        # Diagonal blocks B_ii (eq. 69) — vectorized
        sum_s_mob  = outf * s  + F.T @ s   # K: sum_j(f_ij*s_i + f_ji*s_j)
        sum_io_mob = outf * io + F.T @ io  # K: sum_j(f_ij*iota_i + f_ji*iota_j)
        c_inf_v = beta * s * io / N_i
        c_rec_v = gamma * io   / N_i
        
        # CORRECTED: Divide by N_i**2 for diagonal mobility contributions
        c_ms_v  = sum_s_mob    / (N_i**2)
        c_mi_v  = sum_io_mob   / (N_i**2)
        
        for i in range(K):
            r = 2*i
            B[r,   r]   = c_inf_v[i] + c_ms_v[i]
            B[r,   r+1] = -c_inf_v[i]
            B[r+1, r]   = -c_inf_v[i]
            B[r+1, r+1] = c_inf_v[i] + c_rec_v[i] + c_mi_v[i]

        # Off-diagonal blocks B_ij, i!=j (eq. 70) — vectorized
        # CORRECT: Outer product applies the proper N_i * N_j denominator
        Nin_outer = np.outer(N_i, N_i)
        c_s_mat  = -(F * s[:, None]  + F.T * s[None, :])  / Nin_outer
        c_io_mat = -(F * io[:, None] + F.T * io[None, :]) / Nin_outer
        np.fill_diagonal(c_s_mat,  0.)
        np.fill_diagonal(c_io_mat, 0.)
        for i in range(K):
            for j in range(K):
                if i != j:
                    B[2*i,   2*j]   = c_s_mat[i, j]
                    B[2*i+1, 2*j+1] = c_io_mat[i, j]
                    
        # ── Lyapunov ODE ─────────────────────────────────────────────────────
        dSig = J @ Sig + Sig @ J.T + B

        return np.concatenate([dY, dSig.ravel()])

    # ── initial conditions ────────────────────────────────────────────────────
    y0 = np.zeros(2*K + (2*K)**2)
    y0[:2*K] = 0.0
    for i in range(K):
        y0[2*i]   = 1.0 - X0[i] if S0 is None else S0[i]   # s_i(0)
        y0[2*i+1] = X0[i]          # ι_i(0)
    # Σ(0) = 0 already

    sol = solve_ivp(rhs, [0, T], y0, method="RK45",
                    max_step=dt, rtol=1e-5, atol=1e-8, dense_output=True)

    # ── extract results ───────────────────────────────────────────────────────
    Y_end   = sol.y[:2*K, -1]
    mu_iota = np.clip(Y_end[1::2], 0., 1.)   # infected fractions ι_i(T)
    mu_s    = np.clip(Y_end[0::2], 0., 1.)   # susceptible fractions s_i(T)

    Sig_full = sol.y[2*K:, -1].reshape(2*K, 2*K)
    Sig_full = 0.5 * (Sig_full + Sig_full.T)

    # Extract the K×K infected-fraction covariance block:
    #   rows/cols 1, 3, 5, ..., 2K-1  (index 2i+1 for i=0..K-1)
    ii_idx  = np.arange(1, 2*K, 2)
    Sig_II  = Sig_full[np.ix_(ii_idx, ii_idx)]
    Sig_II  = 0.5 * (Sig_II + Sig_II.T)
    ev = np.linalg.eigvalsh(Sig_II)
    if ev.min() < 1e-12:
        Sig_II += (1e-12 - ev.min()) * np.eye(K)

    return mu_iota, mu_s, Sig_II, Sig_full, sol


# ══════════════════════════════════════════════════════════════════════════════
# 3. MUTUAL INFORMATION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def schur_var(A, Sig, K, w):
    """Posterior variance Var(Z | X_A) via Schur complement."""
    Ai = sorted(A)
    Ui = [i for i in range(K) if i not in set(Ai)]
    if not Ui: return 1e-20
    wU = w[Ui]
    if not Ai: return float(wU @ Sig[np.ix_(Ui, Ui)] @ wU)
    Suu = Sig[np.ix_(Ui, Ui)]
    Sua = Sig[np.ix_(Ui, Ai)]
    Saa = Sig[np.ix_(Ai, Ai)]
    try:    Sinv = np.linalg.inv(Saa)
    except: Sinv = np.linalg.pinv(Saa)
    Sc = Suu - Sua @ Sinv @ Sua.T
    Sc = 0.5*(Sc + Sc.T)
    return float(wU @ Sc @ wU)


def mi(A, Sig, K, w, vZ):
    """I(X_A; Z)"""
    return 0.5 * np.log(vZ / max(schur_var(A, Sig, K, w), 1e-20))


# ══════════════════════════════════════════════════════════════════════════════
# 4. ALGORITHMS & BASELINES
# ══════════════════════════════════════════════════════════════════════════════

def greedy(K, Sig, w, B):
    """Algorithm 1: Greedy-CMI, with the O(K^2)-per-iteration rank-one update of Section 5."""
    vZ = float(w @ Sig @ w)
    order, post = greedy_rank1(Sig, w, int(B), return_variances=True)
    s = [vZ] + [max(p, 1e-20) for p in post]
    deltas = [0.5 * np.log(s[i] / s[i + 1]) for i in range(len(post))]
    A = set(order)
    return sorted(A), mi(A, Sig, K, w, vZ), order, deltas


def high_var_bl(K, Sig, w, B, vZ):
    """Baseline: Highest LNA variance σ_ii(t*)."""
    sig_diag = np.diag(Sig)
    order = sorted(range(K), key=lambda v: -sig_diag[v])
    A, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A.add(v); tc += 1
    return sorted(A), mi(A, Sig, K, w, vZ)




def degree_bl(G, K, Sig, w, B, vZ):
    """Baseline: Highest Degree Centrality."""
    deg = dict(G.degree())
    order = sorted(range(K), key=lambda v: -deg[v])
    A, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A.add(v); tc += 1
    return sorted(A), mi(A, Sig, K, w, vZ)


def betweenness_bl(G, K, Sig, w, B, vZ):
    """Baseline: Highest Betweenness Centrality."""
    betw = nx.betweenness_centrality(G)
    order = sorted(range(K), key=lambda v: -betw[v])
    A, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A.add(v); tc += 1
    return sorted(A), mi(A, Sig, K, w, vZ)


def rand_bl(K, Sig, w, B, vZ, n=400, seed=7):
    """Baseline: Random sensor placements."""
    rng  = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        A, tc = set(), 0.
        for v in rng.permutation(K):
            if tc + 1 <= B:
                A.add(v); tc += 1
        vals.append(mi(A, Sig, K, w, vZ))
    return float(np.mean(vals)), float(np.std(vals))


def pop_bl(K, N_i, Sig, w, B, vZ):
    """Baseline: Population-Weighted, the B most populous patches."""
    A = set(sorted(range(K), key=lambda v: -N_i[v])[:int(B)])
    return sorted(A), mi(A, Sig, K, w, vZ)


def save_placement(path, Bs, res_mi, res_cv, K, N_i, Sig, w):
    """Write the MI and posterior-variance sweeps as JSON, adding Population-Weighted.
    placement_table.py reads these files to build the appendix summary table."""
    vZ = float(w @ Sig @ w)
    pop = [pop_bl(K, N_i, Sig, w, B, vZ) for B in Bs]
    out = {"K": int(K), "budgets": [int(b) for b in Bs],
           "mi": {k: [float(x) for x in v] for k, v in res_mi.items()},
           "var_ratio": {k: [float(x) for x in v] for k, v in res_cv.items()}}
    out["mi"]["pop"] = [float(m) for _, m in pop]
    out["var_ratio"]["pop"] = [1.0] + [float(schur_var(A, Sig, K, w) / vZ) for A, _ in pop]
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  {path}")


def sweep_mi(G, K, N_i, Sig, w, Bs):
    """Run all algorithms across a budget range for MI."""
    vZ  = float(w @ Sig @ w)
    out = {k: [] for k in ["g", "d", "deg", "bet", "rm", "rs"]}
    for B in Bs:
        _, mg, _, _ = greedy(K, Sig, w, B)
        _, md       = high_var_bl(K, Sig, w, B, vZ)
        _, mdeg     = degree_bl(G, K, Sig, w, B, vZ)
        _, mbet     = betweenness_bl(G, K, Sig, w, B, vZ)
        rm, rs      = rand_bl(K, Sig, w, B, vZ)
        
        for k, v in zip(["g","d","deg","bet","rm","rs"], [mg,md,mdeg,mbet,rm,rs]):
            out[k].append(v)
            
        print(f"    B={B:2d} | greedy={mg:.3f} high-var={md:.3f} "
              f"deg={mdeg:.3f} bet={mbet:.3f} rand={rm:.3f}")
    return {k: np.array(v) for k, v in out.items()}


def sweep_mmse(G, K, N_i, Sig, w, Bs):
    """Run all algorithms across a budget range for MMSE."""
    vZ  = float(w @ Sig @ w)
    cv  = {k: [1.0] for k in ["g", "d", "deg", "bet", "r"]}   # B=0: no sensors
    for B in Bs:
        Ag, _, _, _ = greedy(K, Sig, w, B)
        Ad, _       = high_var_bl(K, Sig, w, B, vZ)
        Adeg, _     = degree_bl(G, K, Sig, w, B, vZ)
        Abet, _     = betweenness_bl(G, K, Sig, w, B, vZ)
        
        rng2 = np.random.default_rng(99)
        rvs  = []
        for _ in range(300):
            A, tc = set(), 0.
            for v in rng2.permutation(K):
                if tc + 1 <= B:
                    A.add(v); tc += 1
            rvs.append(schur_var(A, Sig, K, w) / vZ)
            
        cv["g"].append(schur_var(Ag, Sig, K, w) / vZ)
        cv["d"].append(schur_var(Ad, Sig, K, w) / vZ)
        cv["deg"].append(schur_var(Adeg, Sig, K, w) / vZ)
        cv["bet"].append(schur_var(Abet, Sig, K, w) / vZ)
        cv["r"].append(float(np.mean(rvs)))
    return {k: np.array(v) for k, v in cv.items()}


# ══════════════════════════════════════════════════════════════════════════════
# 5. FIGURES
# ══════════════════════════════════════════════════════════════════════════════

# ── Fig 1: Network ────────────────────────────────────────────────────────────

def fig1_network(G, K, N_i, mu, F, A_greedy, suffix="", order=None, seed=None):
    """The metapopulation network the synthetic experiment runs on.

    Node fill is the expected infected fraction at t* on a log scale. Half the patches
    sit below 1% while the hottest reach 14%, so the old linear Blues scale left most
    nodes white and made the hottest patch look like a sensor. Warm fills, grey edges and
    navy sensor rings now keep the three encodings apart. When `order` is given, each
    sensor carries a badge with the step at which Greedy-CMI chose it, and `seed` labels
    the patch where the outbreak started.
    """
    import matplotlib.colors as mcolors
    from matplotlib.lines import Line2D

    # Kamada-Kawai spreads the nodes evenly where the spring layout left a dense knot in
    # the middle. The pass after it only separates circles that would still touch.
    pos = {v: np.array(p, dtype=float) for v, p in nx.kamada_kawai_layout(G).items()}
    # Turn the layout so its longest extent runs along the column width.
    P = np.array([pos[v] for v in range(K)])
    P = P - P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P, full_matrices=False)
    P = P @ Vt.T
    pos = {v: P[v] for v in range(K)}
    min_dist = 0.21
    for _ in range(200):
        moved = False
        for i in range(K):
            for j in range(i + 1, K):
                d = np.linalg.norm(pos[i] - pos[j])
                if d < min_dist:
                    u = (pos[i] - pos[j]) / (d + 1e-9)
                    shift = (min_dist - d) / 2 + 0.005
                    pos[i] = pos[i] + u * shift
                    pos[j] = pos[j] - u * shift
                    moved = True
        if not moved:
            break

    # Drawn at the printed column width, so its text lands at the size set here.
    fig = plt.figure(figsize=(fs.COL, 2.70))
    ax = fig.add_axes([0.0, 0.165, 1.0, 0.76])
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)

    fmax = F.max() + 1e-12
    for u, v in G.edges():
        wf = max(F[u, v], F[v, u]) / fmax
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#9C9C9C",
                lw=0.4 + 2.0 * wf, alpha=0.35 + 0.45 * wf, solid_capstyle="round", zorder=1)

    # Green (little infection) through blue to vermillion (most infection), from the
    # Okabe-Ito colours used elsewhere in the paper. Sensor rings are near-black so they
    # stay distinct from the blue middle of the scale.
    # One hue, the same pale-beige-to-coral infection scale as the Figure 1 map, deepened
    # to dark red for the hottest patches. Pale nodes get a grey outline so they do not
    # vanish into the white page.
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "infection", ["#F7EFE8", "#EDB49A", "#D9734F", "#A8401F"])
    ring = "#1A1A1A"
    norm = mcolors.LogNorm(vmin=max(float(mu.min()), 1e-4), vmax=float(mu.max()))
    radius = 0.042 + 0.055 * np.sqrt(N_i / N_i.max())
    sensors = list(order) if order is not None else list(A_greedy)
    for v in range(K):
        sensor = v in sensors
        ax.add_patch(plt.Circle(pos[v], radius[v], facecolor=cmap(norm(mu[v])),
                                edgecolor=ring if sensor else "#9A9A9A",
                                linewidth=2.2 if sensor else 0.6,
                                zorder=4 if sensor else 3, clip_on=False))

    if order is not None:
        for k, v in enumerate(order, 1):
            b = pos[v] + 0.78 * radius[v] * np.array([1.0, 1.0])
            ax.add_patch(plt.Circle(b, 0.047, facecolor=ring, edgecolor="white",
                                    linewidth=0.8, zorder=6, clip_on=False))
            ax.text(b[0], b[1] - 0.003, str(k), color="white", fontsize=6.6,
                    fontweight="bold", ha="center", va="center", zorder=7)
    if seed is not None:
        ax.add_patch(plt.Circle(pos[seed], radius[seed] + 0.032, facecolor="none",
                                edgecolor="#2B2B2B", linewidth=1.0,
                                linestyle=(0, (2.4, 1.6)), zorder=5, clip_on=False))
        # Label under the node, clear of the dashed ring and of the network's edges.
        ax.text(pos[seed][0], pos[seed][1] - radius[seed] - 0.06, "outbreak\nseed",
                fontsize=7.2, color="#2B2B2B", ha="center", va="top",
                linespacing=0.95, zorder=7)

    xs = [pos[v][0] for v in range(K)]; ys = [pos[v][1] for v in range(K)]
    pad = 0.14
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)

    # Horizontal colourbar under the network, in percent, with a label in words.
    cax = fig.add_axes([0.17, 0.095, 0.66, 0.028])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    ticks = [t for t in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1) if norm.vmin <= t <= norm.vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t * 100:g}%" for t in ticks])
    cb.ax.minorticks_off()
    cb.set_label(r"Expected infected fraction at $t^*$", labelpad=2)
    cb.outline.set_linewidth(0.7)
    cb.outline.set_edgecolor(fs.EDGE)
    cb.ax.tick_params(length=2.4, width=0.7, pad=1.5)

    # One legend entry. Node area (population) and edge width (flux) are explained in
    # the caption, which keeps the legend inside the column.
    leg = [Line2D([0], [0], marker="o", ls="none", markersize=8.5, markerfacecolor=cmap(0.35),
                  markeredgecolor=ring, markeredgewidth=2.0,
                  label="Greedy-CMI sensor" + (", numbered in the order chosen"
                                               if order is not None else ""))]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1,
               frameon=False, handlelength=1.2, handletextpad=0.4)

    fig.savefig(f"{OUT}/network{suffix}.pdf"); plt.close(fig)
    print(f"  network{suffix}.pdf")


# ── Fig 2a: SIR trajectory ────────────────────────────────────────────────────

def fig2a_sir(T_plot=40):
    beta, gamma = 0.30, 0.10
    t = np.linspace(0, T_plot, 700)

    sol_s = solve_ivp(
        lambda t, y: [-beta*y[0]*y[1], beta*y[0]*y[1] - gamma*y[1], gamma*y[1]],
        [0, T_plot], [0.99, 0.01, 0.0],
        dense_output=True, method="RK45", max_step=0.1, rtol=1e-8, atol=1e-10)
    Ss, Is, Rs = sol_s.sol(t)

    import_rate = 0.003   
    def rhs_hub(t, y):
        Sh, Ih, Rh = y
        I_seed = float(sol_s.sol(t)[1])
        return [-beta*Sh*Ih - import_rate*Sh,
                 beta*Sh*Ih - gamma*Ih + import_rate*I_seed, gamma*Ih]

    sol_h = solve_ivp(rhs_hub, [0, T_plot], [1.0, 0.0, 0.0],
                      dense_output=True, method="RK45", max_step=0.1, rtol=1e-8, atol=1e-10)
    _, Ih, _ = sol_h.sol(t)

    t_star = 30.0   

    fig, ax = plt.subplots(figsize=(fs.COL, 2.42))
    ax.plot(t, Ss, color=S_COLOR, lw=fs.LW_LEAD, label=r"$S$ (seed patch $i_0$)")
    ax.plot(t, Is, color=I_COLOR, lw=fs.LW_LEAD, label=r"$I$ (seed patch $i_0$)")
    ax.plot(t, Rs, color=R_COLOR, lw=fs.LW_LEAD, label=r"$R$ (seed patch $i_0$)")
    ax.plot(t, Ih, color=I_COLOR, lw=fs.LW_BASE, ls=(0, (4, 1.6)),
            label=r"$I$ (hub, flux-driven)")

    ax.axvline(t_star, color="#4D4D4D", lw=0.9, ls=(0, (3, 2)), alpha=0.8, zorder=0)
    ax.text(t_star - 0.5, 0.97, r"$t^*$", ha="right", va="top",
            transform=ax.get_xaxis_transform())

    ax.set_xlim(0, T_plot)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Fraction of subpopulation")

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=2.0, columnspacing=1.2, handletextpad=0.5,
              labelspacing=0.25, borderaxespad=0.15)

    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig2a_sir.pdf")
    plt.close(fig)
    print("  fig2a_sir.pdf")


# ── shared helper: select representative nodes ────────────────────────────────

def _select_nodes(seed_p, G):
    deg  = dict(G.degree())
    srt  = sorted(deg.keys(), key=lambda x: deg[x], reverse=True)
    hub1, hub2, mid, leaf = srt[0], srt[1], srt[len(srt)//2], srt[-1]
    selection = []
    for v in [seed_p, hub1, hub2, mid, leaf]:
        if v not in selection: selection.append(v)
    roles = {}
    for v in selection:
        if v == seed_p: roles[v] = "seed"
        elif v == hub1: roles[v] = "hub 1"
        elif v == hub2: roles[v] = "hub 2"
        elif v == leaf: roles[v] = "leaf"
        else:           roles[v] = "mid-degree"
    return selection, roles, deg


def _node_palette(n):
    """Colours and dashes for the per-node trajectory panels.

    The five nodes form an ordered series from seed to leaf, so the colours come
    from a perceptually uniform ramp rather than five shades of the same green,
    the two lightest of which were indistinguishable in print. Each also carries
    its own dash, which is what separates them in a greyscale printout.
    """
    # The ramp stops at 0.72: viridis past that is a yellow-green that disappears
    # against a white page.
    cmap = plt.get_cmap(fs.CMAP_SEQ)
    pal = [cmap(x) for x in np.linspace(0.05, 0.72, n)]
    lss = ["-", (0, (5, 1.6)), (0, (3.2, 1.4)), (0, (1.6, 1.2)),
           (0, (4, 1.4, 1, 1.4))]
    return pal, lss[:n]


# ── Fig 2b: Lyapunov variance (σ_ii) ─────────────────────────────────────────

def fig2b_variance(K, sol, T, seed_p, G):
    t    = np.linspace(0, T, 700)
    yt   = sol.sol(t)
    ii_diag = 2*K + np.array([(2*i+1)*(2*K) + (2*i+1) for i in range(K)])
    Svar = np.clip(yt[ii_diag], 0, None)
    selection, roles, deg = _select_nodes(seed_p, G)

    pal, lss = _node_palette(len(selection))

    fig, ax = plt.subplots(figsize=(fs.COL, 2.42))
    for i, v in enumerate(selection):
        lbl = rf"$v_{{{v}}}$ ({roles[v]}, $d={deg[v]}$)"
        ax.plot(t, np.maximum(Svar[v] * 1e6, 1e-2), color=pal[i], ls=lss[i],
                lw=fs.LW_BASE + 0.3, label=lbl)

    ax.axvline(T, color="#4D4D4D", lw=0.9, ls=(0, (3, 2)), alpha=0.8, zorder=0)
    ax.text(T - 0.4, 0.99, r"$t^*$", ha="right", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, T)
    ax.set_xlabel("Time (days)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-2)
    ax.set_ylabel(r"$\sigma_{ii}(t)\times 10^{6}$ (log scale)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=2.0, columnspacing=1.2, handletextpad=0.5,
              labelspacing=0.25, borderaxespad=0.15)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig2b_variance.pdf")
    plt.close(fig)
    print("  fig2b_variance.pdf")

# ── Fig 2c: Infected fraction mean ῑ_i ───────────────────────────────────────

def fig2c_mean(K, sol, T, seed_p, G):
    t    = np.linspace(0, T, 700)
    yt   = sol.sol(t)
    Xbar = np.clip(yt[1::2, :], 0, 1)      # ῑ_i(t), shape (K, len(t))
    selection, roles, deg = _select_nodes(seed_p, G)

    pal, lss = _node_palette(len(selection))

    fig, ax = plt.subplots(figsize=(fs.COL, 2.42))
    for i, v in enumerate(selection):
        lbl = rf"$v_{{{v}}}$ ({roles[v]}, $d={deg[v]}$)"
        ax.plot(t, Xbar[v, :], color=pal[i], ls=lss[i], lw=fs.LW_BASE + 0.3, label=lbl)

    ax.axvline(T, color="#4D4D4D", lw=0.9, ls=(0, (3, 2)), alpha=0.8, zorder=0)
    ax.text(T - 0.4, 0.99, r"$t^*$", ha="right", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, T)
    ax.set_xlabel("Time (days)")
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"$\bar{X}_i(t)$ (infected fraction)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=2.0, columnspacing=1.2, handletextpad=0.5,
              labelspacing=0.25, borderaxespad=0.15)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig2c_mean.pdf")
    plt.close(fig)
    print("  fig2c_mean.pdf")


# ── Fig 2d: Covariance Heatmap ────────────────────────────────────────────────

def fig2d_covariance(Sig):
    d = np.sqrt(np.diag(Sig))
    Corr = Sig / (np.outer(d, d) + 1e-12)
    vmax_val = np.max(Corr)
    
    fig, ax = plt.subplots(figsize=(fs.COL, 2.62))
    im = ax.imshow(Corr, cmap=fs.CMAP_SEQ, vmin=0, vmax=vmax_val, origin="upper")
    ax.grid(False)

    ax.set_xlabel("Patch $j$")
    ax.set_ylabel("Patch $i$")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.7)
        s.set_edgecolor(fs.EDGE)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Correlation $\rho_{ij}(t^*)$", labelpad=3)
    cbar.outline.set_linewidth(0.7)
    cbar.outline.set_edgecolor(fs.EDGE)
    cbar.ax.tick_params(length=2.4, width=0.7)
    cbar.formatter = mticker.FormatStrFormatter('%.2f')
    cbar.locator = mticker.MaxNLocator(nbins=5)
    cbar.update_ticks()

    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig2d_covariance.pdf")
    plt.close(fig)
    print("  fig2d_covariance.pdf")


# ── Fig 3: MI vs Budget ───────────────────────────────────────────────────────

def fig3_mi_budget(Bs, res, tick_interval=1, suffix=""):
    B  = np.array(Bs)
    rm = res["rm"]; rs = res["rs"]

    fig, ax = plt.subplots(figsize=(fs.COL, 2.62))
    ax.fill_between(B, rm-rs, rm+rs, color=C_RANDOM, alpha=0.16, lw=0, zorder=1)

    ax.plot(B, res["deg"], **fs.line("degree", markevery=2))
    ax.plot(B, res["bet"], **fs.line("between", markevery=2))
    ax.plot(B, res["d"],   **fs.line("highvar", markevery=2))
    ax.plot(B, rm,         **fs.line("random", label=r"Random (mean$\pm$std)"))
    ax.plot(B, res["g"],   **fs.line("greedy", markevery=2))

    ax.set_xlabel(r"Budget $B$")
    ax.set_ylabel(r"$I(\mathbf{X}_A;\,Z \mid t^*)$ (nats)")
    ax.set_xlim(B[0], B[-1])
    # No headroom reserved for a legend any more, so the curves fill the panel and
    # the gap between Greedy-CMI and the heuristics is as wide as the data allows.
    ax.set_ylim(0, max(res["g"]) * 1.06)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_interval))

    # The legend sits above the axes: five series will not fit inside a
    # one-column panel without covering the curves they describe.
    handles, labels = ax.get_legend_handles_labels()
    order = [4, 2, 1, 0, 3]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, handlelength=2.0, columnspacing=1.2,
              handletextpad=0.5, labelspacing=0.25, borderaxespad=0.15)

    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/mi_budget{suffix}.pdf"); plt.close(fig)
    print(f"  mi_budget{suffix}.pdf")


# ── Fig 4: Posterior variance reduction ───────────────────────────────────────

def fig4_mmse(cv, tick_interval=1, suffix=""):
    B = np.arange(len(cv["g"]))

    fig, ax = plt.subplots(figsize=(fs.COL, 2.62))

    ax.plot(B, cv["deg"], **fs.line("degree", markevery=2))
    ax.plot(B, cv["bet"], **fs.line("between", markevery=2))
    ax.plot(B, cv["d"],   **fs.line("highvar", markevery=2))
    ax.plot(B, cv["r"],   **fs.line("random", label="Random (mean)"))
    ax.plot(B, cv["g"],   **fs.line("greedy", markevery=2))

    ax.axhline(1.0, color="#9A9A9A", lw=0.8, ls=(0, (4, 2)), alpha=0.7, zorder=0)

    ax.set_xlabel(r"Budget $B$")
    ax.set_ylabel(r"$\mathrm{Var}(Z\mid\mathbf{X}_A)\;/\;\mathrm{Var}(Z)$")
    ax.set_xlim(0, B[-1]); ax.set_ylim(-0.02, 1.06)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_interval))

    # Same legend geometry and the same series order as fig3, so the pair reads as
    # two views of one experiment.
    handles, labels = ax.get_legend_handles_labels()
    order = [4, 2, 1, 0, 3]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, handlelength=2.0, columnspacing=1.2,
              handletextpad=0.5, labelspacing=0.25, borderaxespad=0.15)

    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/mmse{suffix}.pdf"); plt.close(fig)
    print(f"  mmse{suffix}.pdf")


# ── Figs 3 and 4 side by side (the paper's page-wide figure) ─────────────────

def fig_mi_mmse(Bs, res, cv, pop_mi, pop_cv, tick_interval=3, suffix="", width=None, height=None,
                ncol=6, legend_y=0.87, top=0.86, wspace=0.22, name="mi_mmse", square=False):
    """Mutual information (left) and normalized posterior variance (right) against the
    budget, with one shared legend above both panels. Unlike fig3/fig4 it also draws
    the Population-weighted baseline, so it shows every baseline of the paper's Table 1.
    The defaults draw it page-wide; width=fs.COL draws the one-column Figure 2 of the paper."""
    width = fs.FULL if width is None else width
    height = fs.H_WIDE if height is None else height
    B, B0 = np.array(Bs), np.arange(len(cv["g"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(width, height),
                                 gridspec_kw=dict(wspace=wspace))
    rm, rs = res["rm"], res["rs"]
    a1.fill_between(B, rm - rs, rm + rs, color=C_RANDOM, alpha=0.16, lw=0, zorder=1)
    for key, sty, lab in (("d", "highvar", None), ("bet", "between", None), ("deg", "degree", "Degree")):
        a1.plot(B, res[key], **fs.line(sty, markevery=2, label=lab))
        a2.plot(B0, cv[key], **fs.line(sty, markevery=2, label=lab))
    a1.plot(B, pop_mi, **fs.line("popw", markevery=2))
    a2.plot(B0, pop_cv, **fs.line("popw", markevery=2))
    a1.plot(B, rm, **fs.line("random", label=r"Random (mean$\pm$std)"))
    a2.plot(B0, cv["r"], **fs.line("random", label="Random (mean)"))
    a1.plot(B, res["g"], **fs.line("greedy", markevery=2))
    a2.plot(B0, cv["g"], **fs.line("greedy", markevery=2))
    a2.axhline(1.0, color="#9A9A9A", lw=0.8, ls=(0, (4, 2)), alpha=0.7, zorder=0)
    if square:                       # square plot areas, as in the one-column Figure 2
        a1.set_box_aspect(1); a2.set_box_aspect(1)

    a1.set_ylabel(r"$I(\mathbf{X}_A;\,Z \mid t^*)$ (nats)")
    a1.set_xlim(B[0], B[-1]); a1.set_ylim(0, max(res["g"]) * 1.06)
    a2.set_ylabel(r"$\mathrm{Var}(Z\mid\mathbf{X}_A)\;/\;\mathrm{Var}(Z)$")
    a2.set_xlim(0, B[-1]); a2.set_ylim(-0.02, 1.06)
    for ax in (a1, a2):
        ax.set_xlabel(r"Budget $B$")
        ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_interval))

    h, l = a1.get_legend_handles_labels()
    order = [5, 0, 1, 2, 3, 4]            # Greedy-CMI first, then the baselines
    fig.subplots_adjust(top=top)
    if square:                       # use the whole column width for the two squares
        fig.subplots_adjust(left=0.155, right=0.985)
        # Square axes shrink inside the space subplots_adjust reserves, so a legend pinned to
        # that space floats well above them. Place it just above the squares instead.
        fig.canvas.draw()
        legend_y = max(a1.get_position().y1, a2.get_position().y1) + 0.015
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center",
               bbox_to_anchor=(0.5, legend_y), ncol=ncol, frameon=False, handlelength=1.5,
               columnspacing=0.8, handletextpad=0.35)
    fs.save(fig, f"{OUT}/{name}{suffix}.pdf")
    print(f"  {name}{suffix}.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    SEED   = 0       
    K_in   = 30      
    beta   = 0.30    
    gamma  = 0.10    
    T      = 30      
    fbar   = 0.04    

    np.random.seed(SEED)

    G, K, N_i, F = build(K=K_in, seed=SEED, fbar=fbar)
    deg    = dict(G.degree())
    seed_p = min(deg, key=deg.get)
    X0 = np.zeros(K); X0[seed_p] = 0.01
    w  = N_i / N_i.sum()

    print(f"Network: K={K}, edges={G.number_of_edges()}, "
          f"hub=v{max(deg,key=deg.get)}(d={max(deg.values())}), "
          f"seed=v{seed_p}(d={deg[seed_p]})")

    print("Integrating SIR + Lyapunov ODE (full 2K-dim system)...")
    mu, mu_s, Sig, Sig_full, sol = integrate(K, N_i, F, beta, gamma, X0, T)
    vZ = float(w @ Sig @ w)
    print(f"  I_bar in [{mu.min():.3f}, {mu.max():.3f}],  Var(Z) = {vZ:.2e}")

    print("Greedy (B=4 for fig1)...")
    A_demo, mi_demo, order_demo, _ = greedy(K, Sig, w, B=4)
    print(f"  A = {A_demo},  MI = {mi_demo:.4f}")
    
    Bs = list(range(1, K // 2 + 1))
    print(f"\nMI sweep B=1..{Bs[-1]}:")
    res_mi = sweep_mi(G, K, N_i, Sig, w, Bs)

    print(f"\nMMSE sweep B=0..{Bs[-1]}:")
    res_cv = sweep_mmse(G, K, N_i, Sig, w, Bs)

    print("\nRendering figures...")
    fig1_network(G, K, N_i, mu, F, A_demo, order=order_demo, seed=seed_p)
    fig2a_sir()
    fig2b_variance(K, sol, T, seed_p, G)
    fig2c_mean(K, sol, T, seed_p, G)
    fig2d_covariance(Sig)
    fig3_mi_budget(Bs, res_mi, tick_interval=3)
    fig4_mmse(res_cv, tick_interval=3)
    pop = [pop_bl(K, N_i, Sig, w, B, vZ) for B in Bs]
    pop_mi_curve = [m for _, m in pop]
    pop_cv_curve = [1.0] + [schur_var(A, Sig, K, w) / vZ for A, _ in pop]
    fig_mi_mmse(Bs, res_mi, res_cv, pop_mi_curve, pop_cv_curve, tick_interval=3)
    # The paper's Figure 2: the same two panels in one column, sized like the panels of Figure 3.
    fig_mi_mmse(Bs, res_mi, res_cv, pop_mi_curve, pop_cv_curve, tick_interval=5,
                width=fs.COL, height=2.5, ncol=2, legend_y=0.80, top=0.77, wspace=0.5, square=True,
                name="mi_mmse_col")
    save_placement(f"{OUT}/placement.json", Bs, res_mi, res_cv, K, N_i, Sig, w)
    print("All done. PDFs written to", OUT)


if __name__ == "__main__":
    main()