"""
Neural Covariance Estimator for Epidemic Surveillance (FIXED)
======================================================

Key Fixes applied to this version:
----------------------------------
1. EXPLICIT CONDITIONING: Added Gaussian Fourier Projections for t* and flux scale,
   and Graph Convolutional Networks (GCN) to process the cross-patch structure.
2. VARIABLE-M TRAINING: The training loop dynamically slices the M dimension
   between 25 and M_TRAIN to prevent M-Shift distribution collapse at inference.
3. STABLE CHOLESKY INIT: Zeroed decoder weights and set a log_diag_scale of -4.6
   to ensure the covariance prior matches the scale of the infected fractions (~1e-4).
4. NEURAL SHRINKAGE PRIOR (v2): The network predicts a blending weight alpha. 
   Uses a Double Loss mechanism to prevent Shortcut Collapse, forcing the 
   neural prior to learn the physics rather than lazily setting alpha=1.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import networkx as nx
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.covariance import LedoitWolf

# ─────────────────────────────────────────────────────────────────────────────
# Publication-Ready Plot Styling
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "text.usetex":        False,
    "mathtext.fontset":   "dejavuserif",
    "font.size":          9,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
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

C_GREEDY = "#1A237E"
C_RANDOM = "#757575"
C_LW     = "#B71C1C"
C_LYAP   = "#1B5E20"

# ---------------------------------------------------------
# 0. Hardware Setup
# ---------------------------------------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"--- 0. Hardware Initialization ---")
print(f"Executing on: {device.type.upper()}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

OUTPUT_DIR = "output_ncov"
DATA_DIR   = os.path.join(OUTPUT_DIR, "data")
MODEL_DIR  = os.path.join(OUTPUT_DIR, "models")
FIG_DIR    = os.path.join(OUTPUT_DIR, "figures")
COV_DIR    = os.path.join(OUTPUT_DIR, "covariances")
for d in [DATA_DIR, MODEL_DIR, FIG_DIR, COV_DIR]:
    os.makedirs(d, exist_ok=True)
print(f"Output directories structured under: ./{OUTPUT_DIR}/\n")

# ---------------------------------------------------------
# 1. Hyperparameters
# ---------------------------------------------------------
K_VALUES       = [10, 20, 30, 40, 50]
BETA           = 0.4
GAMMA          = 0.1
N_POP          = 100_000.0
DT_CLE         = 0.1
T_STAR         = 30.0

M_TRAIN        = 100       # max sample count at inference / input during training
M_LARGE        = 5_000     # large sample count for supervision target
NUM_TRAIN_INST = 10_000
NUM_VAL_INST   = 1_000

T_MIN          = 10.0
T_MAX          = 50.0
SCALE_MIN      = 0.5
SCALE_MAX      = 2.0

BATCH_SIZE = 128
EPOCHS     = 5000
LR         = 3e-4
LR_MIN     = 1e-5

GEN_CHUNK_SIZE = 50

M_EVAL_LIST   = [25, 50, 100, 200, 500]
N_EVAL_TRIALS = 20


# ---------------------------------------------------------
# 2. Lyapunov ODE (eval reference only — called once per K)
# ---------------------------------------------------------
@torch.no_grad()
def _build_J_B_batched(s, i, F_batch, N_vec):
    N_inst, K = s.shape
    dev  = s.device
    TwoK = 2 * K
    J = torch.zeros(N_inst, TwoK, TwoK, device=dev, dtype=s.dtype)
    B = torch.zeros(N_inst, TwoK, TwoK, device=dev, dtype=s.dtype)
    d = F_batch.sum(dim=2) / N_vec[None, :]

    for idx in range(K):
        si = s[:, idx]; ii = i[:, idx]
        ri = 2 * idx;   ci = 2 * idx
        J[:, ri,   ci]   = -BETA * ii - d[:, idx]
        J[:, ri,   ci+1] = -BETA * si
        J[:, ri+1, ci]   =  BETA * ii
        J[:, ri+1, ci+1] =  BETA * si - GAMMA - d[:, idx]
        for jdx in range(K):
            if jdx != idx:
                rj = 2 * jdx
                sc = F_batch[:, jdx, idx] / N_vec[idx]
                J[:, ri,   rj]   = sc
                J[:, ri+1, rj+1] = sc
        mob_s = sum((F_batch[:, idx, jdx]*si + F_batch[:, jdx, idx]*s[:, jdx])
                    / N_vec[idx]**2 for jdx in range(K) if jdx != idx)
        mob_i = sum((F_batch[:, idx, jdx]*ii + F_batch[:, jdx, idx]*i[:, jdx])
                    / N_vec[idx]**2 for jdx in range(K) if jdx != idx)
        bsi = BETA * si * ii / N_vec[idx]
        gi  = GAMMA * ii / N_vec[idx]
        B[:, ri,   ci]   =  bsi + mob_s
        B[:, ri,   ci+1] = -bsi
        B[:, ri+1, ci]   = -bsi
        B[:, ri+1, ci+1] =  bsi + gi + mob_i
        for jdx in range(K):
            if jdx != idx:
                rj   = 2 * jdx
                NiNj = N_vec[idx] * N_vec[jdx]
                cs   = (F_batch[:, idx, jdx]*si + F_batch[:, jdx, idx]*s[:, jdx]) / NiNj
                ci2  = (F_batch[:, idx, jdx]*ii + F_batch[:, jdx, idx]*i[:, jdx]) / NiNj
                B[:, ri,   rj]   += -cs
                B[:, ri+1, rj+1] += -ci2
    return J, B

@torch.no_grad()
def _sir_mean_rhs_batched(s, i, F_batch, N_vec):
    S_in = torch.bmm(s.unsqueeze(1), F_batch).squeeze(1) / N_vec[None, :]
    I_in = torch.bmm(i.unsqueeze(1), F_batch).squeeze(1) / N_vec[None, :]
    d    = F_batch.sum(dim=2) / N_vec[None, :]
    return -BETA*s*i + S_in - d*s, BETA*s*i - GAMMA*i + I_in - d*i

@torch.no_grad()
def lyapunov_covariance_batched(K, A_batch, t_stars, dev, dt=0.5):
    N_inst = len(t_stars)
    TwoK   = 2 * K
    N_vec  = torch.full((K,), N_POP, device=dev, dtype=torch.float32)
    F_b    = A_batch.to(dev) * 0.05 * N_POP
    seed   = [0, min(3, K-1)]
    s      = torch.ones(N_inst, K, device=dev)
    i      = torch.zeros(N_inst, K, device=dev)
    s[:, seed] = 0.98; i[:, seed] = 0.02
    Sigma  = torch.zeros(N_inst, TwoK, TwoK, device=dev)
    t_sd   = t_stars.to(dev)
    sv_S   = Sigma.clone()
    saved  = torch.zeros(N_inst, dtype=torch.bool, device=dev)
    t_cur  = 0.0
    n_steps = int(np.ceil(float(t_stars.max()) / dt))

    def rhs(s_, i_, Sig_):
        ds, di = _sir_mean_rhs_batched(s_, i_, F_b, N_vec)
        J, B   = _build_J_B_batched(s_, i_, F_b, N_vec)
        return ds, di, torch.bmm(J, Sig_) + torch.bmm(Sig_, J.transpose(1,2)) + B

    for _ in range(n_steps):
        k1s,k1i,k1S = rhs(s,i,Sigma)
        k2s,k2i,k2S = rhs(s+.5*dt*k1s, i+.5*dt*k1i, Sigma+.5*dt*k1S)
        k3s,k3i,k3S = rhs(s+.5*dt*k2s, i+.5*dt*k2i, Sigma+.5*dt*k2S)
        k4s,k4i,k4S = rhs(s+dt*k3s,    i+dt*k3i,    Sigma+dt*k3S)
        s     += (dt/6.)*(k1s+2*k2s+2*k3s+k4s)
        i     += (dt/6.)*(k1i+2*k2i+2*k3i+k4i)
        Sigma += (dt/6.)*(k1S+2*k2S+2*k3S+k4S)
        t_cur += dt
        jp = (~saved) & (t_cur >= t_sd - 1e-4)
        if jp.any():
            sv_S[jp] = Sigma[jp]; saved[jp] = True
    sv_S[~saved] = Sigma[~saved]
    idx_i = torch.arange(1, TwoK, 2, device=dev)
    return sv_S[:, idx_i, :][:, :, idx_i]

def lyapunov_covariance(K, A, t_star=T_STAR):
    A_t = torch.tensor(A, dtype=torch.float32).unsqueeze(0)
    t_t = torch.tensor([t_star], dtype=torch.float32)
    return lyapunov_covariance_batched(K, A_t, t_t, device)[0].cpu().numpy()


# ---------------------------------------------------------
# 3. CLE Simulator (vectorized over num_samples)
# ---------------------------------------------------------
@torch.no_grad()
def simulate_cle_sir(num_samples, K, A, dev,
                     dt=DT_CLE, t_star=T_STAR, flux_scale=1.0):
    steps = int(t_star / dt)
    F     = torch.tensor(A * 0.05 * N_POP * flux_scale,
                         dtype=torch.float32, device=dev)
    f_out = F.sum(dim=1)
    seed  = [0, min(3, K-1)]
    S = torch.ones(num_samples, K, device=dev)
    I = torch.zeros(num_samples, K, device=dev)
    S[:, seed] = 0.98; I[:, seed] = 0.02
    sdt = np.sqrt(dt)
    for _ in range(steps):
        a_inf = BETA * S * I * N_POP
        a_rec = GAMMA * I * N_POP
        dS = (-BETA*S*I + (torch.mm(S,F) - S*f_out)/N_POP) * dt
        dI = ( BETA*S*I - GAMMA*I + (torch.mm(I,F) - I*f_out)/N_POP) * dt
        n_inf = torch.sqrt(a_inf.clamp(0)) * torch.randn_like(S) * sdt / N_POP
        n_rec = torch.sqrt(a_rec.clamp(0)) * torch.randn_like(I) * sdt / N_POP
        rs = F[None] * S.unsqueeze(2); ri = F[None] * I.unsqueeze(2)
        ns = torch.sqrt(rs.clamp(0)) * torch.randn_like(rs) * sdt / N_POP
        ni = torch.sqrt(ri.clamp(0)) * torch.randn_like(ri) * sdt / N_POP
        S = (S + dS - n_inf + ns.sum(1) - ns.sum(2)).clamp(0, 1)
        I = (I + dI + n_inf - n_rec + ni.sum(1) - ni.sum(2)).clamp(0, 1)
    return I


# ---------------------------------------------------------
# 4. Data Generation (With Explicit Cond Variables)
# ---------------------------------------------------------
@torch.no_grad()
def generate_training_dataset_cle(K, A, n_instances, m_small, m_large,
                                   data_path, chunk_size=GEN_CHUNK_SIZE):
    if os.path.exists(data_path):
        d = torch.load(data_path, map_location='cpu')
        if 'T_cond' in d and 'S_cond' in d:
            print(f"   -> Loading cached conditioned data from {data_path}")
            return d['X_small'], d['S_large'], d['T_cond'], d['S_cond']

    legacy_path = data_path.replace('ncov_cond_', 'ncov_cle_')
    if os.path.exists(legacy_path):
        print(f"   -> Legacy cache detected at {legacy_path}. Upgrading to include conditionals...")
        d = torch.load(legacy_path, map_location='cpu')
        np.random.seed(0)
        t_stars     = np.random.uniform(T_MIN, T_MAX, size=n_instances).astype(np.float32)
        flux_scales = np.exp(np.random.uniform(np.log(SCALE_MIN), np.log(SCALE_MAX), size=n_instances)).astype(np.float32)
        
        T_cond = torch.tensor(t_stars)
        S_cond = torch.tensor(flux_scales)
        
        torch.save({'X_small': d['X_small'], 'S_large': d['S_large'], 
                    'T_cond': T_cond, 'S_cond': S_cond}, data_path)
        print(f"   -> Upgrade complete. Saved new cache to {data_path}")
        return d['X_small'], d['S_large'], T_cond, S_cond

    total_samples = m_small + m_large
    print(f"   -> Generating {n_instances} instances on {device} ...")
    t0 = time.time()
    np.random.seed(0)
    t_stars     = np.random.uniform(T_MIN, T_MAX, size=n_instances).astype(np.float32)
    flux_scales = np.exp(np.random.uniform(np.log(SCALE_MIN), np.log(SCALE_MAX), size=n_instances)).astype(np.float32)

    X_small_list = []
    S_large_list = []

    n_chunks = int(np.ceil(n_instances / chunk_size))
    for c in range(n_chunks):
        start = c * chunk_size
        end   = min(start + chunk_size, n_instances)

        for b in range(start, end):
            t_b   = float(t_stars[b])
            s_b   = float(flux_scales[b])
            X_all = simulate_cle_sir(total_samples, K, A, device, t_star=t_b, flux_scale=s_b)
            X_s = X_all[:m_small]
            X_l  = X_all[m_small:]
            Xlc  = X_l - X_l.mean(0, keepdim=True)
            S_l  = (Xlc.T @ Xlc) / (m_large - 1)
            X_small_list.append(X_s.cpu())
            S_large_list.append(S_l.cpu())

        elapsed = time.time() - t0
        rate    = end / elapsed if elapsed > 0 else float('inf')
        eta     = (n_instances - end) / rate if rate > 0 else 0
        if end % (chunk_size * 10) == 0 or end == n_instances:
            print(f"   -> [{end}/{n_instances}] | {elapsed:6.1f}s | ETA {eta:5.1f}s", flush=True)

    X_small = torch.stack(X_small_list, dim=0)   
    S_large = torch.stack(S_large_list, dim=0)   
    T_cond  = torch.tensor(t_stars)
    S_cond  = torch.tensor(flux_scales)

    torch.save({'X_small': X_small, 'S_large': S_large, 
                'T_cond': T_cond, 'S_cond': S_cond}, data_path)
    return X_small, S_large, T_cond, S_cond


# ---------------------------------------------------------
# 5. Architecture: Graph-Conditioned Deep Sets (Shrinkage)
# ---------------------------------------------------------
class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim, scale=1.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)
    def forward(self, x):
        proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.neigh = nn.Linear(in_features, out_features, bias=False)
        self.self_ = nn.Linear(in_features, out_features)
        self.norm  = nn.LayerNorm(out_features)
    def forward(self, x, adj):
        msg = torch.einsum('ij,bjd->bid', adj, self.neigh(x))
        return self.norm(msg + self.self_(x))

def make_mlp(in_dim, hidden_dim, out_dim, n_layers, activation=nn.SiLU):
    layers = [nn.Linear(in_dim, hidden_dim), activation()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), activation()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)

class NeuralCovEstimator(nn.Module):
    def __init__(self, K, embed_dim=128, hidden_dim=256, gcn_dim=128,
                 n_encoder_layers=3, n_decoder_layers=3):
        super().__init__()
        self.K = K
        self.t_proj = GaussianFourierProjection(embed_dim)
        self.s_proj = GaussianFourierProjection(embed_dim)
        self.encoder = make_mlp(1 + embed_dim, hidden_dim, hidden_dim, n_encoder_layers)
        self.gcn1 = GCNLayer(hidden_dim * 3, gcn_dim)
        self.gcn2 = GCNLayer(gcn_dim, gcn_dim)
        
        chol_dim = K * (K + 1) // 2
        self.decoder = make_mlp(K * gcn_dim, hidden_dim, chol_dim + 1, n_decoder_layers)
        
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.decoder[-1].bias.data[-1] = -2.0
        self.log_diag_scale = nn.Parameter(torch.full((K,), -4.6))
        self.register_buffer('tril_row', torch.tril_indices(K, K)[0])
        self.register_buffer('tril_col', torch.tril_indices(K, K)[1])

    def forward(self, X, t_star, flux_scale, adj):
        B, M, K = X.shape
        t_emb = self.t_proj(t_star)   
        s_emb = self.s_proj(flux_scale) 
        cond = t_emb + s_emb          
        c_in = cond.view(B, 1, 1, -1).expand(B, M, K, -1)
        x_in = X.unsqueeze(-1)        
        h_in = torch.cat([x_in, c_in], dim=-1) 
        H = self.encoder(h_in.reshape(B*M*K, -1)).view(B, M, K, -1)
        
        h_mean = H.mean(dim=1)
        h_max  = H.max(dim=1).values
        h_std  = H.std(dim=1, unbiased=False).clamp(min=1e-6)
        h_agg  = torch.cat([h_mean, h_max, h_std], dim=-1) 
        
        g1 = F.silu(self.gcn1(h_agg, adj))
        g2 = F.silu(self.gcn2(g1, adj)) + g1               
        
        flat_g = g2.view(B, -1)                            
        dec_out = self.decoder(flat_g)
        
        l_vec = dec_out[:, :-1]
        alpha_logit = dec_out[:, -1].view(B, 1, 1)
        alpha = torch.sigmoid(alpha_logit)                 
        
        L = torch.zeros(B, self.K, self.K, device=X.device, dtype=X.dtype)
        L[:, self.tril_row, self.tril_col] = l_vec
        diag = torch.arange(self.K, device=X.device)
        L[:, diag, diag] = F.softplus(L[:, diag, diag] + self.log_diag_scale)
        Sigma_neural = torch.bmm(L, L.transpose(1, 2))
        
        Xc = X - X.mean(dim=1, keepdim=True)
        Sigma_empirical = torch.bmm(Xc.transpose(1, 2), Xc) / max(M - 1, 1)
        
        Sigma_final = (1 - alpha) * Sigma_neural + alpha * Sigma_empirical
        
        # We return BOTH the final and neural to apply Double Loss
        return Sigma_final, Sigma_neural


# ---------------------------------------------------------
# 6. Loss & Baselines
# ---------------------------------------------------------
def frobenius_loss(pred, true):
    diff = pred - true
    num  = torch.norm(diff.reshape(diff.shape[0], -1), dim=1)
    den  = torch.norm(true.reshape(true.shape[0], -1), dim=1).clamp(1e-8)
    return (num / den).mean()

def empirical_cov(X_np):
    Xc = X_np - X_np.mean(0, keepdims=True)
    return (Xc.T @ Xc) / max(len(X_np) - 1, 1)

def ledoit_wolf_cov(X_np):
    lw = LedoitWolf(assume_centered=False)
    lw.fit(X_np)
    return lw.covariance_

def frob_error(pred, true):
    return np.linalg.norm(pred - true, 'fro') / np.linalg.norm(true, 'fro')


# ---------------------------------------------------------
# 7. Main Experiment Loop
# ---------------------------------------------------------
if __name__ == '__main__':

    frob_errors_model = {k: [] for k in K_VALUES}
    frob_errors_emp   = {k: [] for k in K_VALUES}
    frob_errors_lw    = {k: [] for k in K_VALUES}
    timing_train_all  = []
    timing_infer_all  = []

    for NUM_NODES in K_VALUES:
        print(f"\n{'='*68}")
        print(f"  EXPERIMENT: K = {NUM_NODES}")
        print(f"{'='*68}")

        # ── Graph Preparation ────────────────────────────────────────────────
        p_er = min(0.4, 10.0 / NUM_NODES)
        G = nx.erdos_renyi_graph(NUM_NODES, p=p_er, seed=42)
        while not nx.is_connected(G):
            G = nx.erdos_renyi_graph(NUM_NODES, p=p_er)
        A = nx.adjacency_matrix(G).toarray().astype(float)
        
        # Normalized Adjacency for GCN
        A_hat      = A + np.eye(NUM_NODES)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(A_hat.sum(axis=1)))
        norm_adj   = D_inv_sqrt @ A_hat @ D_inv_sqrt
        adj_t      = torch.tensor(norm_adj, dtype=torch.float32, device=device)

        # ── Reference Lyapunov covariance (eval only) ────────────────────────
        LYA_PATH = os.path.join(COV_DIR, f"lyapunov_cov_K{NUM_NODES}.npy")
        if os.path.exists(LYA_PATH):
            true_cov = np.load(LYA_PATH)
        else:
            print(f"   -> Integrating Lyapunov ODE (eval reference only)...")
            t0 = time.time()
            true_cov = lyapunov_covariance(NUM_NODES, A)
            np.save(LYA_PATH, true_cov)

        # ── LNA approximation gap (CLE ground truth) ─────────────────────────
        GT_PATH = os.path.join(COV_DIR, f"gt_cov_K{NUM_NODES}.npy")
        if os.path.exists(GT_PATH):
            cle_cov_large = np.load(GT_PATH)
        else:
            print(f"   -> Generating reference CLE covariance (20 000 samples)...")
            x_gt = simulate_cle_sir(20_000, NUM_NODES, A, device)
            cle_cov_large = np.cov(x_gt.cpu().numpy(), rowvar=False)
            np.save(GT_PATH, cle_cov_large)
            del x_gt
        lna_gap = frob_error(cle_cov_large, true_cov)
        print(f"   -> LNA approximation gap: {lna_gap*100:.2f}%")

        # ── CLE-supervised conditioned data ──────────────────────────────────
        TRAIN_PATH = os.path.join(DATA_DIR, f"ncov_cond_train_K{NUM_NODES}_N{NUM_TRAIN_INST}_Ms{M_TRAIN}_Ml{M_LARGE}.pt")
        VAL_PATH   = os.path.join(DATA_DIR, f"ncov_cond_val_K{NUM_NODES}_N{NUM_VAL_INST}_Ms{M_TRAIN}_Ml{M_LARGE}.pt")

        X_train, S_train, T_train, S_train_cond = generate_training_dataset_cle(NUM_NODES, A, NUM_TRAIN_INST, M_TRAIN, M_LARGE, TRAIN_PATH)
        X_val,   S_val,   T_val,   S_val_cond   = generate_training_dataset_cle(NUM_NODES, A, NUM_VAL_INST, M_TRAIN, M_LARGE, VAL_PATH)

        X_train = X_train.to(device); S_train = S_train.to(device)
        T_train = T_train.to(device); S_train_cond = S_train_cond.to(device)
        X_val = X_val.to(device); S_val = S_val.to(device)
        T_val = T_val.to(device); S_val_cond = S_val_cond.to(device)
        
        n_tr = len(X_train)
        print(f"   -> Train: {n_tr}  |  Val: {len(X_val)}  |  K={NUM_NODES}")

        # ── Model ─────────────────────────────────────────────────────────────
        model = NeuralCovEstimator(NUM_NODES).to(device)
        # Bumped model name so we don't load the collapsed alpha=1 checkpoint
        MODEL_PATH = os.path.join(MODEL_DIR, f"ncov_shrinkage_v2_K{NUM_NODES}_N{NUM_TRAIN_INST}_Ms{M_TRAIN}.pt")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   -> Model parameters: {n_params:,}")

        t_elapsed = 0.0
        if os.path.exists(MODEL_PATH):
            print(f"   -> Loading trained model from cache...")
            ckpt = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(ckpt['model'])
            loss_history     = ckpt['train_loss']
            val_loss_history = ckpt['val_loss']
            t_elapsed        = ckpt.get('train_time', 0.0)
        else:
            optimizer = optim.Adam(model.parameters(), lr=LR)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR_MIN)

            print(f"   -> Training ({EPOCHS} epochs, batch={BATCH_SIZE}) with Dynamic M...")
            loss_history = []; val_loss_history = []
            t0 = time.time()

            for epoch in range(EPOCHS):
                model.train()
                optimizer.zero_grad()
                
                m_batch = torch.randint(25, M_TRAIN + 1, (1,)).item()
                idx     = torch.randint(0, n_tr, (BATCH_SIZE,), device=device)
                
                X_batch = X_train[idx, :m_batch]
                S_final, S_neural = model(X_batch, T_train[idx], S_train_cond[idx], adj_t)
                
                # DOUBLE LOSS: Forces neural prior to learn physics while alpha learns to blend
                loss_final  = frobenius_loss(S_final, S_train[idx])
                loss_neural = frobenius_loss(S_neural, S_train[idx])
                loss = loss_final + loss_neural

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                # Log only the final blended loss for the graph
                loss_history.append(loss_final.item())

                if (epoch + 1) % 100 == 0:
                    model.eval()
                    with torch.no_grad():
                        vi = torch.randint(0, len(X_val), (BATCH_SIZE,), device=device)
                        vl_final, _ = model(X_val[vi], T_val[vi], S_val_cond[vi], adj_t)
                        vl = frobenius_loss(vl_final, S_val[vi])
                    val_loss_history.append(vl.item())

                if (epoch + 1) % 500 == 0:
                    vs = (f"  Val: {val_loss_history[-1]:.5f}" if val_loss_history else "")
                    print(f"      Epoch {epoch+1:5d}/{EPOCHS} | Train Final: {loss_final.item():.5f}{vs}")

            t_elapsed = time.time() - t0
            print(f"   -> Training done in {t_elapsed:.2f}s")
            torch.save({'model': model.state_dict(),
                        'train_loss': loss_history,
                        'val_loss': val_loss_history,
                        'train_time': t_elapsed},
                       MODEL_PATH)

        timing_train_all.append(t_elapsed)

        # ── Evaluation: M-sweep vs True CLE reference ─────────────────────────
        print(f"\n   Evaluation (K={NUM_NODES}, {N_EVAL_TRIALS} trials):")
        print(f"   {'M':>6}  {'NeuralCov':>10}  {'Empirical':>10}  {'Ledoit-Wolf':>12}  {'LNA gap':>9}")
        print(f"   {'-'*56}")

        model.eval()
        model_errs_by_M = []; emp_errs_by_M = []; lw_errs_by_M = []

        t_test = torch.tensor([T_STAR], device=device)
        s_test = torch.tensor([1.0], device=device)

        for M_eval in M_EVAL_LIST:
            me = []; ee = []; le = []
            for _ in range(N_EVAL_TRIALS):
                Xe  = simulate_cle_sir(M_eval, NUM_NODES, A, device, t_star=T_STAR, flux_scale=1.0)
                Xnp = Xe.cpu().numpy()
                with torch.no_grad():
                    # We only care about the Final blended output during evaluation
                    Sp_final, _ = model(Xe.unsqueeze(0), t_test, s_test, adj_t)
                    Sp = Sp_final.squeeze(0).cpu().numpy()
                
                me.append(frob_error(Sp, cle_cov_large))
                ee.append(frob_error(empirical_cov(Xnp), cle_cov_large))
                le.append(frob_error(ledoit_wolf_cov(Xnp), cle_cov_large))
            
            model_errs_by_M.append(np.mean(me))
            emp_errs_by_M.append(np.mean(ee))
            lw_errs_by_M.append(np.mean(le))
            print(f"   {M_eval:>6}  {np.mean(me)*100:>9.2f}%  {np.mean(ee)*100:>9.2f}%  {np.mean(le)*100:>11.2f}%  {lna_gap*100:>8.2f}%")

        frob_errors_model[NUM_NODES] = model_errs_by_M
        frob_errors_emp[NUM_NODES]   = emp_errs_by_M
        frob_errors_lw[NUM_NODES]    = lw_errs_by_M

        # ── Inference timing ──────────────────────────────────────────────────
        t_runs = []
        with torch.no_grad():
            for _ in range(20):
                Xt = simulate_cle_sir(M_TRAIN, NUM_NODES, A, device)
                t0 = time.time()
                model(Xt.unsqueeze(0), t_test, s_test, adj_t)
                t_runs.append(time.time() - t0)
        ti = float(np.median(t_runs))
        timing_infer_all.append(ti)
        print(f"\n   Inference (M={M_TRAIN}): {ti*1000:.1f} ms median")

        # ── Figures ───────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.semilogy(loss_history, color=C_GREEDY, alpha=0.85, lw=2, label='Train')
        if val_loss_history:
            ve = list(range(99, len(loss_history), 100))[:len(val_loss_history)]
            ax.semilogy(ve, val_loss_history, color=C_RANDOM, lw=1.6, ls='--', label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Relative Frob Loss (log)')
        ax.set_title(f'NeuralCov Loss', fontweight='bold')
        ax.legend(frameon=True, framealpha=0.9, edgecolor='none')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'ncov_loss_shrinkage_K{NUM_NODES}.pdf'))
        plt.close()

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.plot(M_EVAL_LIST, [e*100 for e in model_errs_by_M], 'o-', color=C_GREEDY, lw=1.8, label='NeuralCov')
        ax.plot(M_EVAL_LIST, [e*100 for e in emp_errs_by_M], 's--', color=C_RANDOM, lw=1.8, label='Empirical')
        ax.plot(M_EVAL_LIST, [e*100 for e in lw_errs_by_M], '^--', color=C_LW, lw=1.8, label='Ledoit-Wolf')
        ax.axhline(lna_gap*100, color=C_LYAP, lw=1.4, ls=':', label='LNA gap')
        ax.set_xlabel('CLE samples M')
        ax.set_ylabel('Relative Frobenius Error (%)')
        ax.set_title(f'Covariance Estimation', fontweight='bold')
        ax.legend(frameon=True, framealpha=0.9, edgecolor='none')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'ncov_msweep_shrinkage_K{NUM_NODES}.pdf'))
        plt.close()

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"  SUMMARY  (M={M_TRAIN} CLE samples at inference)")
    print(f"{'='*68}")
    idx_m = (M_EVAL_LIST.index(M_TRAIN) if M_TRAIN in M_EVAL_LIST else 0)
    print(f"  {'K':>5}  {'NeuralCov':>10}  {'Empirical':>10}  {'Ledoit-Wolf':>12}  {'Infer ms':>9}  {'Train s':>8}")
    print(f"  {'-'*64}")
    for k, tt, ti in zip(K_VALUES, timing_train_all, timing_infer_all):
        print(f"  {k:>5}  "
              f"{frob_errors_model[k][idx_m]*100:>9.2f}%  "
              f"{frob_errors_emp[k][idx_m]*100:>9.2f}%  "
              f"{frob_errors_lw[k][idx_m]*100:>11.2f}%  "
              f"{ti*1000:>8.1f}  {tt:>8.1f}")
    print(f"\nAll experiments complete. Figures saved to: {FIG_DIR}/")