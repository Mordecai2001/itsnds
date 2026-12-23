import numpy as np
import pandas as pd
import requests, os
import networkx as nx
import argparse
import torch
import sys
import os

# Add the repository root to sys.path so we can import SYNTHETIC
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import all needed functions from synthetic
from SYNTHETIC.SEIR.synthetic import (
    integrate, greedy, sweep_mi, sweep_mmse,
    fig1_network, fig3_mi_budget, fig4_mmse
)
import SYNTHETIC.SEIR.synthetic as synthetic

CENSUS_URL = ("https://www2.census.gov/programs-surveys/popest/datasets/2010-2019/counties/totals/"
              "co-est2019-alldata.csv")
CENSUS_FILE = "co-est2019-alldata.csv"


def census_counties(data_dir="data"):
    """County population estimates of the U.S. Census Bureau (2010 to 2019).

    Downloaded once into data_dir/co-est2019-alldata.csv and read from there afterwards."""
    path = os.path.join(data_dir, CENSUS_FILE)
    if not os.path.exists(path):
        print(f"Downloading county populations from the U.S. Census Bureau into {path}...")
        r = requests.get(CENSUS_URL, timeout=60)
        r.raise_for_status()
        os.makedirs(data_dir, exist_ok=True)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, path)
    return pd.read_csv(path, encoding="latin-1")


def _load_mobility(state_abbr, source, counties, data_dir):
    """County-by-county mobility matrix of one source, aligned to `counties`, zero diagonal."""
    filepath = os.path.join(data_dir, f"{state_abbr.lower()}_{source}_mobility.csv")
    df_mob = pd.read_csv(filepath, index_col=0)
    clean_func = lambda x: str(x).replace(" County", "").replace(" Parish", "") \
                                 .replace(" city", "").replace(" Borough", "") \
                                 .replace(" Census Area", "").replace(" Municipality", "")
    df_mob.index = df_mob.index.map(clean_func)
    df_mob.columns = df_mob.columns.map(clean_func)
    aligned_df = pd.DataFrame(0.0, index=counties, columns=counties)
    common_idx = df_mob.index.intersection(counties)
    common_col = df_mob.columns.intersection(counties)
    if not common_idx.empty and not common_col.empty:
        aligned_df.loc[common_idx, common_col] = df_mob.loc[common_idx, common_col]
    raw = aligned_df.values.astype(float)
    np.fill_diagonal(raw, 0)
    return raw


def build_real(state_abbr="IA", source="fred", scaling=0.05, data_dir="data", limit_k=None,
               facebook_flux="match_fred"):
    """County metapopulation of one state and one flux source.

    The Facebook Social Connectedness Index is a relative friendship index, not a count of
    travellers, so its raw magnitude means nothing as a flux. With facebook_flux="match_fred"
    (the default, used in the paper) the Facebook matrix is rescaled so that its total flux equals
    that of the FRED commuting matrix of the same state and counties: it keeps the pattern of
    social connectedness at the magnitude of real commuting. facebook_flux="raw" reproduces the
    earlier networks, whose median county sends out 0.5 to 23 times its population per day.
    """
    print(f"Loading '{state_abbr}' from {source}...")

    us_state_to_abbrev = {
        "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
        "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
        "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
        "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
        "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
        "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
        "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
        "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
        "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
        "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
        "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC"
    }
    abbrev_to_us_state = {v: k for k, v in us_state_to_abbrev.items()}
    full_name = abbrev_to_us_state.get(state_abbr.upper())
    
    df = census_counties(data_dir)
    df_state = df[df['STNAME'] == full_name].copy()
    
    df_state['clean_name'] = df_state['CTYNAME'].str.replace(" County", "", regex=False) \
                                                .str.replace(" Parish", "", regex=False) \
                                                .str.replace(" city", "", regex=False) \
                                                .str.replace(" Borough", "", regex=False) \
                                                .str.replace(" Census Area", "", regex=False) \
                                                .str.replace(" Municipality", "", regex=False)
    
    df_state = df_state[df_state['CTYNAME'] != df_state['STNAME']]
    
    if limit_k is not None and limit_k < len(df_state):
        df_state = df_state.sort_values('POPESTIMATE2019', ascending=False).head(limit_k)
        
    df_state = df_state.sort_values('clean_name')
    
    N_i = df_state['POPESTIMATE2019'].values
    counties = df_state['clean_name'].values
    K = len(counties)
    
    raw_matrix = _load_mobility(state_abbr, source, counties, data_dir)
    if source == "facebook" and facebook_flux == "match_fred":
        fred = _load_mobility(state_abbr, "fred", counties, data_dir)
        raw_matrix = raw_matrix * (fred.sum() / raw_matrix.sum())
    elif source == "facebook" and facebook_flux != "raw":
        raise ValueError(f"unknown facebook_flux {facebook_flux!r}")

    F = raw_matrix * scaling
    
    G = nx.from_numpy_array((F + F.T) > 0)
    if not nx.is_connected(G):
        print("Warning: Graph is disconnected. Bridging components...")
        cc = list(nx.connected_components(G))
        for i in range(len(cc) - 1):
            u = list(cc[i])[0]
            v = list(cc[i+1])[0]
            G.add_edge(u, v)
            F[u, v] = 1.0 * scaling
            F[v, u] = 1.0 * scaling
            
    return G, K, N_i, F


def simulate_cle_real(num_samples, K, N_i, F_matrix, seed_p, beta=0.30, gamma=0.10, dt=0.1, t_star=30.0):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    steps = int(t_star / dt)
    
    F = torch.tensor(F_matrix, dtype=torch.float32, device=device)
    N_vec = torch.tensor(N_i, dtype=torch.float32, device=device)
    f_out = F.sum(dim=1)
    
    S = torch.ones(num_samples, K, device=device)
    I = torch.zeros(num_samples, K, device=device)
    
    # Initialize seed
    S[:, seed_p] = 1.0 - 0.01
    I[:, seed_p] = 0.01
    sdt = np.sqrt(dt)
    
    for _ in range(steps):
        a_inf = beta * S * I * N_vec
        a_rec = gamma * I * N_vec
        
        dS = (-beta * S * I + (torch.mm(S, F) - S * f_out) / N_vec) * dt
        dI = ( beta * S * I - gamma * I + (torch.mm(I, F) - I * f_out) / N_vec) * dt
        
        n_inf = torch.sqrt(a_inf.clamp(0)) * torch.randn_like(S) * sdt / N_vec
        n_rec = torch.sqrt(a_rec.clamp(0)) * torch.randn_like(I) * sdt / N_vec
        
        rs = F[None] * S.unsqueeze(2)
        ri = F[None] * I.unsqueeze(2)

        # Noise in the number of movers on each edge i -> j, in people. A mover changes
        # the fraction of its destination j by 1/N_j and of its origin i by 1/N_i. (An
        # earlier version divided both by N_j, which mis-scales departures whenever
        # populations differ.)
        ns = torch.sqrt(rs.clamp(0)) * torch.randn_like(rs) * sdt
        ni = torch.sqrt(ri.clamp(0)) * torch.randn_like(ri) * sdt

        S = (S + dS - n_inf + ns.sum(1) / N_vec - ns.sum(2) / N_vec).clamp(0, 1)
        I = (I + dI + n_inf - n_rec + ni.sum(1) / N_vec - ni.sum(2) / N_vec).clamp(0, 1)
        
    return I

def main():
    parser = argparse.ArgumentParser(description="Real mobility network simulation.")
    parser.add_argument("--state", type=str, default="IA", help="State abbreviation (e.g., IA, TX)")
    parser.add_argument("--source", type=str, default="facebook", help="Data source (e.g., fred, facebook)")
    parser.add_argument("--k", type=int, default=50, help="Limit graph to top K counties by population to match models")
    parser.add_argument("--cov", type=str, default="lyapunov", choices=["lyapunov", "gncove"],
                        help="covariance used to place and score sensors. The paper uses the Lyapunov ODE, "
                             "as in the synthetic experiment. G-NCovE was trained on synthetic graphs with "
                             "equal populations and does not transfer to these county networks.")
    args = parser.parse_args()

    SEED   = 4       
    beta   = 0.30    
    gamma  = 0.10    
    T      = 30      
    
    np.random.seed(SEED)
    torch.manual_seed(SEED)   # the CLE input samples for G-NCovE

    G, K, N_i, F = build_real(state_abbr=args.state, source=args.source, scaling=0.05, data_dir="data", limit_k=args.k)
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
    print(f"  I_bar in [{mu.min():.3f}, {mu.max():.3f}],  Var(Z)_lyap = {vZ:.2e}")

    # ===== G-NCovE Covariance Estimation (only with --cov gncove) =====
    if args.cov == "gncove":
        Sig = gncove_covariance(G, K, N_i, F, seed_p, beta, gamma, T, Sig)
    vZ = float(w @ Sig @ w)
    print(f"  Var(Z) = {vZ:.2e} ({args.cov})\n")

    print("Greedy (B=4 for fig1)...")
    A_demo, mi_demo, _, _ = greedy(K, Sig, w, B=4)
    print(f"  A = {A_demo},  MI = {mi_demo:.4f}")

    Bs = list(range(1, K // 2 + 1))
    print(f"\nMI sweep B=1..{Bs[-1]}:")
    res_mi = sweep_mi(G, K, N_i, Sig, w, Bs)

    print(f"\nMMSE sweep B=0..{Bs[-1]}:")
    res_cv = sweep_mmse(G, K, N_i, Sig, w, Bs)

    print("\nRendering figures...")
    synthetic.OUT = "EPIDEMIC/outputs_real"
    os.makedirs(synthetic.OUT, exist_ok=True)

    suffix = f"_{args.source}_{args.state.lower()}"
    fig1_network(G, K, N_i, mu, F, A_demo, suffix=suffix)
    fig3_mi_budget(Bs, res_mi, tick_interval=5, suffix=suffix)
    fig4_mmse(res_cv, tick_interval=5, suffix=suffix)
    synthetic.save_placement(os.path.join(synthetic.OUT, f"placement{suffix}.json"),
                             Bs, res_mi, res_cv, K, N_i, Sig, w)
    print("All done. PDFs written to", synthetic.OUT)


def gncove_covariance(G, K, N_i, F, seed_p, beta, gamma, T, Sig_fallback):
    """The G-NCovE covariance from M = 50 CLE samples (the earlier pipeline)."""
    print("\nEstimating Covariance with G-NCovE...")
    M_eval = 50
    X_cle = simulate_cle_real(M_eval, K, N_i, F, seed_p, beta, gamma, dt=0.1, t_star=T)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    A = nx.adjacency_matrix(G).toarray().astype(float)
    A_hat = A + np.eye(K)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(A_hat.sum(axis=1)))
    norm_adj = D_inv_sqrt @ A_hat @ D_inv_sqrt
    adj_t = torch.tensor(norm_adj, dtype=torch.float32, device=device)
    
    model_path = os.path.join("SYNTHETIC", "SEIR", "output_ncov", "models", f"ncov_shrinkage_v2_K{K}_N10000_Ms100.pt")
    if os.path.exists(model_path):
        from SYNTHETIC.SEIR.ncov import NeuralCovEstimator
        model = NeuralCovEstimator(K).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False)['model'])
        model.eval()
        
        with torch.no_grad():
            t_test = torch.tensor([float(T)], device=device)
            s_test = torch.tensor([1.0], device=device)
            Sp_final, _ = model(X_cle.unsqueeze(0), t_test, s_test, adj_t)
            Sig = Sp_final.squeeze(0).cpu().numpy()
        print(" -> Successfully used pre-trained NeuralCovEstimator.")
    else:
        print(f" -> WARNING: NeuralCovEstimator weights for K={K} not found at {model_path}.")
        print(" -> Proceeding with empirical CLE covariance as fallback.")
        X_np = X_cle.cpu().numpy()
        Xc = X_np - X_np.mean(axis=0, keepdims=True)
        Sig = (Xc.T @ Xc) / max(M_eval - 1, 1)
    return Sig


if __name__ == "__main__":
    main()
