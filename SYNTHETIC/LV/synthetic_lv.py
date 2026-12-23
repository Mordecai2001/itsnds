"""
ITSMM — Publication figures (Lotka–Volterra)
Generates 7 PDFs, one per panel — LV analog of synthetic.py:

  lv_fig1_network.pdf        Metapopulation graph
  lv_fig2a_lv.pdf            Predator–prey trajectory (isolated + flux-coupled)
  lv_fig2b_variance.pdf      Sample variance of predator density σ²_i(t) (MC)
  lv_fig2c_mean.pdf          Predator density mean ȳ_i(t)
  lv_fig2d_covariance.pdf    Spatial covariance heatmap at t*
  lv_fig3_mi_budget.pdf      I(X_A; Z) vs budget — main result
  lv_fig4_mmse.pdf           Posterior variance reduction

Color specification  (mirrors synthetic.py palette):
  fig1  — Blues cmap for nodes, steel-blue edges, deep-blue sensor ring
  fig2a — prey:   bright blue  (#1565C0)
           predator: bright red (#D32F2F)
  fig2b — MC variance curves: green family
  fig3/4 — same algorithm palette as SEIR

Usage:
    python synthetic_lv.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import warnings
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from greedy_rank1 import greedy_rank1  # noqa: E402

warnings.filterwarnings("ignore")

try:
    import scienceplots
    plt.style.use(["science", "ieee"])
except Exception:
    pass

plt.rcParams.update({
    "text.usetex":        False,
    "mathtext.fontset":   "dejavuserif",
    "font.size":          9,
    "axes.labelsize":     9,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "legend.fontsize":    10,
    "figure.dpi":         400,
    "savefig.dpi":        400,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.06,
    "lines.linewidth":    1.6,
    "axes.grid":          True,
    "grid.alpha":         0.22,
    "grid.linewidth":     0.5,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.7,
})

# ── Color assignments ──────────────────────────────────────────────────────────
PREY_COLOR = "#1565C0"   # bright blue  — prey
PRED_COLOR = "#D32F2F"   # bright red   — predator

C_GREEDY  = "#1A237E"    # deep navy        — Greedy-CMI
C_POPW    = "#E65100"    # burnt orange     — Pop.-weighted
C_HIGHVAR = "#AD1457"    # raspberry        — High-variance
C_DEGCENT = "#8E24AA"    # purple           — Degree Centrality
C_BETWEEN = "#00897B"    # teal             — Betweenness Centrality
C_RANDOM  = "#757575"    # warm grey        — Random
C_SENSOR  = "#0D47A1"    # deep blue        — sensor ring

OUT = "outputs_lv"
os.makedirs(OUT, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LV PARAMETERS (matching ncov_lv.py Config defaults)
# ══════════════════════════════════════════════════════════════════════════════

PREY_GROWTH  = 1.2    # a
PRED_DEATH   = 0.7    # c
PREDATION    = 0.6    # b
CONVERSION   = 0.35   # d
BASE_MOB     = 0.035
NOISE_SCALE  = 0.06
X0_PREY      = 1.0
Y0_PRED      = 0.35
INIT_NOISE   = 0.05
STATE_CLIP   = 5.0
DT           = 0.05
T_STAR       = 30.0


# ══════════════════════════════════════════════════════════════════════════════
# 2. NETWORK MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build(K=30, seed=7, graph_p=0.25):
    """Erdős–Rényi metapopulation with K patches."""
    rng = np.random.default_rng(seed)
    G = nx.erdos_renyi_graph(K, p=graph_p, seed=seed)
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(K, p=graph_p, seed=seed + 1)
    G = nx.convert_node_labels_to_integers(G)
    K = G.number_of_nodes()
    # Heterogeneous patch "sizes" (used as population weights for MI target)
    N_i = np.exp(rng.uniform(np.log(50_000), np.log(1_000_000), K))
    A = nx.to_numpy_array(G, dtype=np.float64)
    return G, K, N_i, A


# ══════════════════════════════════════════════════════════════════════════════
# 3. STOCHASTIC LV SIMULATOR (CLE-style, vectorised over num_samples)
# ══════════════════════════════════════════════════════════════════════════════

def simulate_lv(num_samples, K, A, t_star=T_STAR, flux_scale=1.0,
                dt=DT, record_path=False, n_path_nodes=5, seed=42):
    """
    Run a CLE Lotka–Volterra simulation on a K-patch network.

    Parameters
    ----------
    num_samples : int
        Number of independent trajectories.
    K : int
        Number of patches.
    A : (K, K) array
        Unweighted adjacency.
    t_star : float
        Endpoint time.
    flux_scale : float
        Scales all mobility fluxes.
    dt : float
        Integration step.
    record_path : bool
        If True, also return a dict of full time-series arrays for selected nodes.
    n_path_nodes : int
        How many nodes to record (highest/lowest degree + seed patch).

    Returns
    -------
    Y_final : (num_samples, K)  predator snapshots at t_star
    X_final : (num_samples, K)  prey snapshots at t_star
    path_data : dict or None    {t_arr, X_mean, Y_mean, X_std, Y_std, node_ids}
    """
    steps   = max(1, int(np.ceil(t_star / dt)))
    actual_dt = t_star / steps
    sqrt_dt = np.sqrt(actual_dt)

    deg   = A.sum(axis=1).clip(min=1.0)
    W     = A / deg[:, None]          # row-normalised for diffusion
    mob   = BASE_MOB * flux_scale

    # Initialise
    x = np.full((num_samples, K), X0_PREY)
    y = np.full((num_samples, K), Y0_PRED)
    rng_np = np.random.default_rng(seed)    # 42 in every reported run except lv_holdout.py
    x += INIT_NOISE * rng_np.standard_normal((num_samples, K))
    y += INIT_NOISE * rng_np.standard_normal((num_samples, K))
    x = x.clip(1e-4, STATE_CLIP)
    y = y.clip(1e-4, STATE_CLIP)

    # Storage for path recording
    if record_path:
        t_arr  = np.linspace(0, t_star, steps + 1)
        X_hist = np.zeros((steps + 1, K))
        Y_hist = np.zeros((steps + 1, K))
        Xs_hist = np.zeros((steps + 1, K))
        Ys_hist = np.zeros((steps + 1, K))
        X_hist[0] = x.mean(0)
        Y_hist[0] = y.mean(0)
        Xs_hist[0] = x.std(0)
        Ys_hist[0] = y.std(0)

    for step in range(steps):
        xy = x * y
        dx_local = PREY_GROWTH * x - PREDATION * xy
        dy_local = CONVERSION * xy - PRED_DEATH * y
        dx_mob   = mob * (x @ W.T - x)
        dy_mob   = mob * (y @ W.T - y)

        sx = NOISE_SCALE * np.sqrt(np.abs(x) + np.abs(xy) + 1e-8)
        sy = NOISE_SCALE * np.sqrt(np.abs(y) + np.abs(xy) + 1e-8)

        x = x + (dx_local + dx_mob) * actual_dt + sx * rng_np.standard_normal((num_samples, K)) * sqrt_dt
        y = y + (dy_local + dy_mob) * actual_dt + sy * rng_np.standard_normal((num_samples, K)) * sqrt_dt
        x = x.clip(1e-5, STATE_CLIP)
        y = y.clip(1e-5, STATE_CLIP)

        if record_path:
            X_hist[step + 1] = x.mean(0)
            Y_hist[step + 1] = y.mean(0)
            Xs_hist[step + 1] = x.std(0)
            Ys_hist[step + 1] = y.std(0)

    path_data = None
    if record_path:
        path_data = dict(t=t_arr, X_mean=X_hist, Y_mean=Y_hist,
                         X_std=Xs_hist, Y_std=Ys_hist)

    return y.copy(), x.copy(), path_data


def empirical_cov(Y_samples):
    """Unbiased empirical covariance of (N, K) sample matrix."""
    Yc = Y_samples - Y_samples.mean(0, keepdims=True)
    return (Yc.T @ Yc) / max(len(Y_samples) - 1, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 4. MUTUAL INFORMATION UTILITIES  (identical to synthetic.py)
# ══════════════════════════════════════════════════════════════════════════════

def schur_var(A_set, Sig, K, w):
    """Posterior variance Var(Z | X_A) via Schur complement."""
    Ai = sorted(A_set)
    Ui = [i for i in range(K) if i not in set(Ai)]
    if not Ui:
        return 1e-20
    wU = w[Ui]
    if not Ai:
        return float(wU @ Sig[np.ix_(Ui, Ui)] @ wU)
    Suu = Sig[np.ix_(Ui, Ui)]
    Sua = Sig[np.ix_(Ui, Ai)]
    Saa = Sig[np.ix_(Ai, Ai)]
    try:
        Sinv = np.linalg.inv(Saa)
    except Exception:
        Sinv = np.linalg.pinv(Saa)
    Sc = Suu - Sua @ Sinv @ Sua.T
    Sc = 0.5 * (Sc + Sc.T)
    return float(wU @ Sc @ wU)


def mi(A_set, Sig, K, w, vZ):
    """I(X_A; Z)"""
    return 0.5 * np.log(vZ / max(schur_var(A_set, Sig, K, w), 1e-20))


# ══════════════════════════════════════════════════════════════════════════════
# 5. ALGORITHMS & BASELINES  (identical to synthetic.py, topology-agnostic)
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
    sig_diag = np.diag(Sig)
    order = sorted(range(K), key=lambda v: -sig_diag[v])
    A_set, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A_set.add(v); tc += 1
    return sorted(A_set), mi(A_set, Sig, K, w, vZ)




def degree_bl(G, K, Sig, w, B, vZ):
    deg = dict(G.degree())
    order = sorted(range(K), key=lambda v: -deg[v])
    A_set, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A_set.add(v); tc += 1
    return sorted(A_set), mi(A_set, Sig, K, w, vZ)


def betweenness_bl(G, K, Sig, w, B, vZ):
    betw = nx.betweenness_centrality(G)
    order = sorted(range(K), key=lambda v: -betw[v])
    A_set, tc = set(), 0.
    for v in order:
        if tc + 1 <= B:
            A_set.add(v); tc += 1
    return sorted(A_set), mi(A_set, Sig, K, w, vZ)


def rand_bl(K, Sig, w, B, vZ, n=400, seed=7):
    rng2 = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        A_set, tc = set(), 0.
        for v in rng2.permutation(K):
            if tc + 1 <= B:
                A_set.add(v); tc += 1
        vals.append(mi(A_set, Sig, K, w, vZ))
    return float(np.mean(vals)), float(np.std(vals))


def sweep_mi(G, K, N_i, Sig, w, Bs):
    vZ  = float(w @ Sig @ w)
    out = {k: [] for k in ["g", "d", "deg", "bet", "rm", "rs"]}
    for B in Bs:
        _, mg, _, _ = greedy(K, Sig, w, B)
        _, md       = high_var_bl(K, Sig, w, B, vZ)
        _, mdeg     = degree_bl(G, K, Sig, w, B, vZ)
        _, mbet     = betweenness_bl(G, K, Sig, w, B, vZ)
        rm, rs      = rand_bl(K, Sig, w, B, vZ)
        for k, v in zip(["g","d","deg","bet","rm","rs"],
                        [mg,md,mdeg,mbet,rm,rs]):
            out[k].append(v)
        print(f"    B={B:2d} | greedy={mg:.3f} high-var={md:.3f} "
              f"deg={mdeg:.3f} bet={mbet:.3f} rand={rm:.3f}")
    return {k: np.array(v) for k, v in out.items()}


def sweep_mmse(G, K, N_i, Sig, w, Bs):
    vZ  = float(w @ Sig @ w)
    cv  = {k: [1.0] for k in ["g", "d", "deg", "bet", "r"]}
    for B in Bs:
        Ag, _, _, _ = greedy(K, Sig, w, B)
        Ad, _       = high_var_bl(K, Sig, w, B, vZ)
        Adeg, _     = degree_bl(G, K, Sig, w, B, vZ)
        Abet, _     = betweenness_bl(G, K, Sig, w, B, vZ)
        rng2 = np.random.default_rng(99)
        rvs  = []
        for _ in range(300):
            A_set, tc = set(), 0.
            for v in rng2.permutation(K):
                if tc + 1 <= B:
                    A_set.add(v); tc += 1
            rvs.append(schur_var(A_set, Sig, K, w) / vZ)
        cv["g"].append(schur_var(Ag, Sig, K, w) / vZ)
        cv["d"].append(schur_var(Ad, Sig, K, w) / vZ)
        cv["deg"].append(schur_var(Adeg, Sig, K, w) / vZ)
        cv["bet"].append(schur_var(Abet, Sig, K, w) / vZ)
        cv["r"].append(float(np.mean(rvs)))
    return {k: np.array(v) for k, v in cv.items()}


# ══════════════════════════════════════════════════════════════════════════════
# 6. FIGURES
# ══════════════════════════════════════════════════════════════════════════════

# ── Fig 1: Network ────────────────────────────────────────────────────────────

def fig1_network(G, K, N_i, mu_y, A, A_greedy, suffix=""):
    """
    mu_y : (K,) mean predator density at t* — used for node colour.
    A    : adjacency matrix — edge weight proxy is raw count (binary here).
    """
    pos = nx.spring_layout(G, seed=7, k=3.5, iterations=400)
    min_dist = 0.22
    for _ in range(120):
        moved = False
        for i in range(K):
            for j in range(i + 1, K):
                pi, pj = np.array(pos[i]), np.array(pos[j])
                d = np.linalg.norm(pi - pj)
                if d < min_dist:
                    direction = (pi - pj) / (d + 1e-9)
                    shift = (min_dist - d) / 2 + 0.01
                    pos[i] = pi + direction * shift
                    pos[j] = pj - direction * shift
                    moved = True
        if not moved:
            break

    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    fig.patch.set_facecolor("white")

    for u, v in G.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="#5C9BD6", lw=1.2, alpha=0.45,
                solid_capstyle="round", zorder=1)

    cmap   = plt.cm.Blues
    norm   = plt.Normalize(vmin=0, vmax=mu_y.max() + 1e-9)
    radius = 0.055 + 0.07 * (N_i / N_i.max())**0.5

    for v in range(K):
        x, y = pos[v]
        circ = plt.Circle(
            (x, y), radius[v],
            facecolor=cmap(norm(mu_y[v])),
            edgecolor=C_SENSOR if v in A_greedy else "#999999",
            linewidth=2.8 if v in A_greedy else 0.9,
            zorder=4 if v in A_greedy else 3, clip_on=False,
        )
        ax.add_patch(circ)

    sm  = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cax = fig.add_axes([0.90, 0.28, 0.022, 0.45])
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\bar{y}_i(t^*)$", fontsize=11, labelpad=5)
    cb.ax.tick_params(labelsize=11)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    leg = [
        Line2D([0],[0], color="#5C9BD6", lw=2.5, label=r"mobility edge"),
        Patch(facecolor="#BBDEFB", edgecolor=C_SENSOR, lw=2.8, label="sensor (Greedy-CMI)"),
        Patch(facecolor="#BBDEFB", edgecolor="#5C9BD6", lw=0.9, label="unmonitored"),
    ]
    ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.44, -0.18), ncol=3,
              frameon=True, framealpha=0.95, edgecolor="#dddddd",
              fontsize=13, handlelength=3.0, columnspacing=1.5)

    xs = [pos[v][0] for v in range(K)]; ys = [pos[v][1] for v in range(K)]
    pad = 0.22
    ax.set_xlim(min(xs)-pad, max(xs)+pad)
    ax.set_ylim(min(ys)-pad, max(ys)+pad)
    fig.subplots_adjust(right=0.88, bottom=0.22)
    fig.savefig(f"{OUT}/lv_network{suffix}.pdf"); plt.close(fig)
    print(f"  lv_network{suffix}.pdf")


# ── Fig 2a: LV trajectory ─────────────────────────────────────────────────────

def fig2a_lv(T_plot=60.0, n_samples=2000):
    """
    Show predator–prey mean trajectories for:
      - an isolated single patch
      - a hub patch coupled to seed patch via flux
    """
    dt_fine = 0.02
    steps   = int(T_plot / dt_fine)
    t_arr   = np.linspace(0, T_plot, steps + 1)

    # ── isolated single-patch (no mobility) ──────────────────────────────────
    x_iso = np.full(n_samples, X0_PREY)
    y_iso = np.full(n_samples, Y0_PRED)
    x_iso += INIT_NOISE * np.random.default_rng(0).standard_normal(n_samples)
    y_iso += INIT_NOISE * np.random.default_rng(1).standard_normal(n_samples)
    x_iso = x_iso.clip(1e-4, STATE_CLIP)
    y_iso = y_iso.clip(1e-4, STATE_CLIP)

    rng0 = np.random.default_rng(42)
    sqrt_dt = np.sqrt(dt_fine)
    Xiso_hist = np.zeros(steps + 1); Xiso_hist[0] = x_iso.mean()
    Yiso_hist = np.zeros(steps + 1); Yiso_hist[0] = y_iso.mean()
    for s in range(steps):
        xy  = x_iso * y_iso
        dx  = (PREY_GROWTH * x_iso - PREDATION * xy) * dt_fine
        dy  = (CONVERSION * xy - PRED_DEATH * y_iso) * dt_fine
        sx  = NOISE_SCALE * np.sqrt(np.abs(x_iso) + np.abs(xy) + 1e-8)
        sy  = NOISE_SCALE * np.sqrt(np.abs(y_iso) + np.abs(xy) + 1e-8)
        x_iso = (x_iso + dx + sx * rng0.standard_normal(n_samples) * sqrt_dt).clip(1e-5, STATE_CLIP)
        y_iso = (y_iso + dy + sy * rng0.standard_normal(n_samples) * sqrt_dt).clip(1e-5, STATE_CLIP)
        Xiso_hist[s+1] = x_iso.mean()
        Yiso_hist[s+1] = y_iso.mean()

    # ── flux-driven hub patch ─────────────────────────────────────────────────
    # Hub starts at low predator density; receives immigration from seed patch.
    x_hub = np.full(n_samples, X0_PREY)
    y_hub = np.full(n_samples, 0.05)           # nearly predator-free hub
    rng1  = np.random.default_rng(99)
    import_rate = BASE_MOB * 0.8               # fraction of seed predator arriving
    Xhub_hist = np.zeros(steps + 1); Xhub_hist[0] = x_hub.mean()
    Yhub_hist = np.zeros(steps + 1); Yhub_hist[0] = y_hub.mean()
    for s in range(steps):
        xy   = x_hub * y_hub
        seed_y = Yiso_hist[s]                  # seed-patch mean acts as driver
        dx   = (PREY_GROWTH * x_hub - PREDATION * xy - import_rate * x_hub) * dt_fine
        dy   = (CONVERSION * xy - PRED_DEATH * y_hub
                + import_rate * seed_y) * dt_fine
        sx   = NOISE_SCALE * np.sqrt(np.abs(x_hub) + np.abs(xy) + 1e-8)
        sy   = NOISE_SCALE * np.sqrt(np.abs(y_hub) + np.abs(xy) + 1e-8)
        x_hub = (x_hub + dx + sx * rng1.standard_normal(n_samples) * sqrt_dt).clip(1e-5, STATE_CLIP)
        y_hub = (y_hub + dy + sy * rng1.standard_normal(n_samples) * sqrt_dt).clip(1e-5, STATE_CLIP)
        Xhub_hist[s+1] = x_hub.mean()
        Yhub_hist[s+1] = y_hub.mean()

    t_star = T_STAR

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(t_arr, Xiso_hist, color=PREY_COLOR,  lw=1.9, label=r"Prey $x$ (seed patch)")
    ax.plot(t_arr, Yiso_hist, color=PRED_COLOR,  lw=1.9, label=r"Predator $y$ (seed patch)")
    ax.plot(t_arr, Yhub_hist, color=PRED_COLOR,  lw=1.2, ls="--", alpha=0.6,
            label=r"Predator $y$ (hub, flux-driven)")

    ax.axvspan(t_star * 0.97, t_star * 1.03, alpha=0.10, color="black", lw=0)
    ax.axvline(t_star, color="black", lw=0.9, ls="--", alpha=0.45)
    ax.text(t_star - 0.8, 0.97, r"$t^*$", fontsize=9, ha="right", va="top",
            transform=ax.get_xaxis_transform())

    ax.set_xlim(0, T_plot)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time")
    ax.set_ylabel("Population density")
    ax.legend(frameon=True, framealpha=0.2, edgecolor="none",
              fontsize=9, loc="upper right", ncol=1)
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_fig2a_lv.pdf"); plt.close(fig)
    print("  lv_fig2a_lv.pdf")


# ── shared helper: select representative nodes ────────────────────────────────

def _select_nodes(seed_p, G):
    deg  = dict(G.degree())
    srt  = sorted(deg.keys(), key=lambda x: deg[x], reverse=True)
    hub1, hub2, mid, leaf = srt[0], srt[1], srt[len(srt)//2], srt[-1]
    selection = []
    for v in [seed_p, hub1, hub2, mid, leaf]:
        if v not in selection:
            selection.append(v)
    roles = {}
    for v in selection:
        if v == seed_p:   roles[v] = "seed"
        elif v == hub1:   roles[v] = "hub 1"
        elif v == hub2:   roles[v] = "hub 2"
        elif v == leaf:   roles[v] = "leaf"
        else:             roles[v] = "mid-degree"
    return selection, roles, deg


# ── Fig 2b: MC variance σ²_i(t) ──────────────────────────────────────────────

def fig2b_variance(K, path_data, seed_p, G):
    """
    path_data : dict with keys t, X_mean, Y_mean, X_std, Y_std (from simulate_lv)
    Plots variance (std²) of predator density over time for selected nodes.
    """
    t    = path_data["t"]
    Ystd = path_data["Y_std"]   # (steps+1, K)
    Yvar = Ystd**2

    selection, roles, deg = _select_nodes(seed_p, G)
    pal = ["#004D40", "#1B5E20", "#388E3C", "#66BB6A", "#9CCC65"]
    lss = ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1))]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for i, v in enumerate(selection):
        lbl = rf"$v_{{{v}}}$ ({roles[v]}, $d={deg[v]}$)"
        c, ls = pal[i % len(pal)], lss[i % len(lss)]
        ax.plot(t, np.maximum(Yvar[:, v] * 1e4, 1e-4), color=c, ls=ls, lw=1.7, label=lbl)

    T = t[-1]
    ax.axvspan(T * 0.95, T, alpha=0.10, color="black", lw=0)
    ax.axvline(T, color="black", lw=0.9, ls="--", alpha=0.45)
    ax.text(T - 0.5, 0.99, r"$t^*$", fontsize=9, ha="right", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, T)
    ax.set_xlabel("Time")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-4)
    ax.set_ylabel(r"$\hat{\sigma}^2_i(t)\times10^{4}$ (log)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_fig2b_variance.pdf"); plt.close(fig)
    print("  lv_fig2b_variance.pdf")


# ── Fig 2c: Predator density mean ȳ_i(t) ─────────────────────────────────────

def fig2c_mean(K, path_data, seed_p, G):
    t    = path_data["t"]
    Ymean = path_data["Y_mean"]   # (steps+1, K)

    selection, roles, deg = _select_nodes(seed_p, G)
    pal = ["#004D40", "#1B5E20", "#388E3C", "#66BB6A", "#9CCC65"]
    lss = ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1))]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for i, v in enumerate(selection):
        lbl = rf"$v_{{{v}}}$ ({roles[v]}, $d={deg[v]}$)"
        c, ls = pal[i % len(pal)], lss[i % len(lss)]
        ax.plot(t, Ymean[:, v], color=c, ls=ls, lw=1.7, label=lbl)

    T = t[-1]
    ax.axvspan(T * 0.95, T, alpha=0.10, color="black", lw=0)
    ax.axvline(T, color="black", lw=0.9, ls="--", alpha=0.45)
    ax.text(T - 0.5, 0.99, r"$t^*$", fontsize=9, ha="right", va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, T)
    ax.set_xlabel("Time")
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"$\bar{y}_i(t)$ (predator density)")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_fig2c_mean.pdf"); plt.close(fig)
    print("  lv_fig2c_mean.pdf")


# ── Fig 2d: Covariance heatmap ────────────────────────────────────────────────

def fig2d_covariance(Sig):
    d = np.sqrt(np.diag(Sig).clip(0))
    Corr = Sig / (np.outer(d, d) + 1e-12)
    vmax_val = np.max(Corr)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    cmap = plt.cm.Blues.copy()
    im = ax.imshow(Corr, cmap=cmap, vmin=0, vmax=vmax_val, origin="upper")
    ax.set_xlabel("Patch $j$")
    ax.set_ylabel("Patch $i$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Correlation $\rho_{ij}(t^*)$", fontsize=9)
    cbar.ax.tick_params(labelsize=10)
    cbar.formatter = mticker.FormatStrFormatter("%.2f")
    cbar.update_ticks()
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_fig2d_covariance.pdf"); plt.close(fig)
    print("  lv_fig2d_covariance.pdf")


# ── Fig 3: MI vs Budget ───────────────────────────────────────────────────────

def fig3_mi_budget(Bs, res, tick_interval=1, suffix=""):
    B  = np.array(Bs)
    rm = res["rm"]; rs = res["rs"]

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.fill_between(B, rm-rs, rm+rs, color=C_RANDOM, alpha=0.13, lw=0, zorder=1)
    ax.plot(B, rm,         color=C_RANDOM,  lw=1.2, zorder=2, label=r"Random (mean$\pm$std)")
    ax.plot(B, res["deg"], color=C_DEGCENT, lw=1.5, ls="-",   alpha=0.8, zorder=3, label="Degree Cent.")
    ax.plot(B, res["bet"], color=C_BETWEEN, lw=1.5, ls="--",  alpha=0.8, zorder=3, label="Betweenness")
    ax.plot(B, res["d"],   color=C_HIGHVAR, lw=1.5, ls="-.",  zorder=4, label="High-variance")
    ax.plot(B, res["g"],   color=C_GREEDY,  lw=2.2, zorder=6, label="Greedy-CMI")

    ax.set_xlabel(r"Budget $B$")
    ax.set_ylabel(r"$I(\mathbf{Y}_A;\,Z \mid t^*)$ (nats)")
    ax.set_xlim(B[0], B[-1])
    max_y = max(res["g"])
    ax.set_ylim(0, max_y * 1.45)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_interval))
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8.5,
              loc="upper left", handlelength=2.2, handletextpad=0.5)
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_mi_budget{suffix}.pdf"); plt.close(fig)
    print(f"  lv_mi_budget{suffix}.pdf")


# ── Fig 4: Posterior variance reduction ───────────────────────────────────────

def fig4_mmse(cv, tick_interval=1, suffix=""):
    B = np.arange(len(cv["g"]))

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.plot(B, cv["r"],   color=C_RANDOM,  lw=1.2, label="Random (mean)")
    ax.plot(B, cv["deg"], color=C_DEGCENT, lw=1.5, ls="-",  alpha=0.8, label="Degree Cent.")
    ax.plot(B, cv["bet"], color=C_BETWEEN, lw=1.5, ls="--", alpha=0.8, label="Betweenness")
    ax.plot(B, cv["d"],   color=C_HIGHVAR, lw=1.5, ls="-.", label="High-variance")
    ax.plot(B, cv["g"],   color=C_GREEDY,  lw=2.2, label="Greedy-CMI")

    ax.axhline(1.0, color="#999999", lw=0.8, ls="--", alpha=0.55)


    ax.set_xlabel(r"Budget $B$")
    ax.set_ylabel(r"$\mathrm{Var}(Z\mid\mathbf{Y}_A)\;/\;\mathrm{Var}(Z)$")
    ax.set_xlim(0, B[-1]); ax.set_ylim(-0.02, 1.08)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_interval))
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8.5,
              loc="upper right", handlelength=2.2)
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{OUT}/lv_mmse{suffix}.pdf"); plt.close(fig)
    print(f"  lv_mmse{suffix}.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    SEED      = 0
    K_in      = 30
    N_SAMPLES = 3000   # MC samples for covariance estimation

    np.random.seed(SEED)

    G, K, N_i, A = build(K=K_in, seed=SEED)
    deg    = dict(G.degree())
    seed_p = min(deg, key=deg.get)    # lowest-degree node as seed (sparse region)
    w      = N_i / N_i.sum()

    print(f"Network: K={K}, edges={G.number_of_edges()}, "
          f"hub=v{max(deg,key=deg.get)}(d={max(deg.values())}), "
          f"seed=v{seed_p}(d={deg[seed_p]})")

    # ── Run LV simulation ─────────────────────────────────────────────────────
    print(f"Simulating LV ({N_SAMPLES} trajectories to t*={T_STAR}) ...")
    Y_final, X_final, path_data = simulate_lv(
        N_SAMPLES, K, A, t_star=T_STAR, record_path=True)
    mu_y = Y_final.mean(0)
    Sig  = empirical_cov(Y_final)

    # Regularise for numerical stability
    ev = np.linalg.eigvalsh(Sig)
    if ev.min() < 1e-12:
        Sig += (1e-12 - ev.min()) * np.eye(K)

    vZ = float(w @ Sig @ w)
    print(f"  ȳ in [{mu_y.min():.3f}, {mu_y.max():.3f}],  Var(Z) = {vZ:.2e}")

    # ── Greedy for fig1 demo ──────────────────────────────────────────────────
    print("Greedy (B=4 for fig1) ...")
    A_demo, mi_demo, _, _ = greedy(K, Sig, w, B=4)
    print(f"  A = {A_demo},  MI = {mi_demo:.4f}")

    Bs = list(range(1, K // 2 + 1))
    print(f"\nMI sweep B=1..{Bs[-1]}:")
    res_mi = sweep_mi(G, K, N_i, Sig, w, Bs)

    print(f"\nMMSE sweep B=0..{Bs[-1]}:")
    res_cv = sweep_mmse(G, K, N_i, Sig, w, Bs)

    # ── Render figures ────────────────────────────────────────────────────────
    print("\nRendering figures ...")
    fig1_network(G, K, N_i, mu_y, A, A_demo)
    fig2a_lv()
    fig2b_variance(K, path_data, seed_p, G)
    fig2c_mean(K, path_data, seed_p, G)
    fig2d_covariance(Sig)
    fig3_mi_budget(Bs, res_mi, tick_interval=3)
    fig4_mmse(res_cv, tick_interval=3)
    print(f"All done. PDFs written to {OUT}/")


if __name__ == "__main__":
    main()