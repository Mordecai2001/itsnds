"""Sensor placement on reported COVID-19 cases (Section 7, E5).

Data: the JHU CSSE county time series of confirmed cases (time_series_covid19_confirmed_US.csv,
github.com/CSSEGISandData/COVID-19), restricted to the 50 most populous counties of Georgia, Iowa
and Texas, the counties of E2. Daily new cases are the clipped first differences of the cumulative
counts, smoothed by a 7-day mean and divided by the 2019 county population, so X_i(t) is the
daily reported incidence per resident of county i and Z(t) = sum_i w_i X_i(t) with w_i = N_i / sum N.

Protocol, as in the lake experiment (E4): the covariance of X over one year of reports
(the training year, 1 June 2020 to 31 May 2021) is the only input of Greedy-CMI, Krause and
High-Variance. Every sensor set is scored on the following year (1 June 2021 to 31 May 2022) by
(a) the mutual information I(X_A; Z) under the covariance of that year, and
(b) the fraction of Var(Z) in that year left unexplained by the linear predictor of Z from the
sensors fitted on the training year.
Degree and Betweenness use the FRED commuting graph of E2. Greedy-CMI (model) is the set chosen
under the Lyapunov covariance of the E2 metapopulation model with commuting flux, which sees no
case data at all.

    python EPIDEMIC/covid_cases.py --data data/jhu_covid/time_series_covid19_confirmed_US.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs_table"
import validation_cle as vc

STATES = {"GA": "Georgia", "IA": "Iowa", "TX": "Texas"}
TRAIN = ("2020-06-01", "2021-05-31")
TEST = ("2021-06-01", "2022-05-31")
BUDGETS = (4, 8)


def incidence(df_state, counties, N_i):
    rows = []
    for c in counties:
        m = df_state[df_state["Admin2"] == c]
        assert len(m) == 1, f"county {c!r} matched {len(m)} rows"
        rows.append(m.iloc[0])
    date_cols = [c for c in df_state.columns if c.count("/") == 2]
    cum = np.array([[r[d] for d in date_cols] for r in rows], dtype=np.float64)   # (K, T)
    dates = pd.to_datetime(date_cols, format="%m/%d/%y")
    new = np.clip(np.diff(cum, axis=1), 0, None)
    new = pd.DataFrame(new.T, index=dates[1:]).rolling(7).mean()
    return new / np.asarray(N_i, dtype=np.float64)[None, :], pd.DataFrame(cum.T, index=dates)


def r2(A, S, w):
    A = list(A)
    c = S @ w
    return float(c[A] @ np.linalg.solve(S[np.ix_(A, A)], c[A]) / (w @ S @ w))


def mi(A, S, w):
    return -0.5 * np.log(max(1 - r2(A, S, w), 1e-20))


def refit(A, w, Xtr, Xte):
    A = list(A)
    D = lambda X: np.c_[np.ones(len(X)), X[:, A]]
    coef, *_ = np.linalg.lstsq(D(Xtr), Xtr @ w, rcond=None)
    Zt = Xte @ w
    return float(np.mean((Zt - D(Xte) @ coef) ** 2) / np.var(Zt))


def state_row(st, jhu):
    G, K, N_i, F, seed_p, mu, S_model = vc.real_network(st, "fred")
    import contextlib, io
    from EPIDEMIC.real import census_counties
    df = census_counties(str(HERE / "data"))      # the Census file build_real uses, cached in data/
    d = df[(df["STNAME"] == STATES[st]) & (df["CTYNAME"] != STATES[st])].copy()
    d["clean_name"] = d["CTYNAME"].str.replace(" County", "", regex=False)
    d = d.sort_values("POPESTIMATE2019", ascending=False).head(50).sort_values("clean_name")
    counties = d["clean_name"].values
    assert np.allclose(d["POPESTIMATE2019"].values, N_i), "county order differs from build_real"
    X, cum = incidence(jhu[jhu["Province_State"] == STATES[st]], counties, N_i)
    Xtr = X.loc[TRAIN[0]:TRAIN[1]].to_numpy()
    Xte = X.loc[TEST[0]:TEST[1]].to_numpy()
    w = N_i / N_i.sum()
    S_tr, S_te = np.cov(Xtr, rowvar=False), np.cov(Xte, rowvar=False)
    res = {"K": K, "train_days": len(Xtr), "test_days": len(Xte), "mi": {}, "nmse_refit": {}}
    rng = np.random.default_rng(7)
    for B in BUDGETS:
        sets = vc.method_sets(G, S_tr, w, N_i, B)            # greedy, krause, highvar on S_tr
        sets["greedy_model"] = vc.greedy_cmi(S_model, w, B)  # Lyapunov covariance, no case data
        res["mi"][B] = {m: mi(A, S_te, w) for m, A in sets.items()}
        res["nmse_refit"][B] = {m: refit(A, w, Xtr, Xte) for m, A in sets.items()}
        rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
        res["mi"][B]["random"] = float(np.mean([mi(A, S_te, w) for A in rs]))
        res["nmse_refit"][B]["random"] = float(np.mean([refit(A, w, Xtr, Xte) for A in rs]))
        res.setdefault("sets", {})[B] = {m: [str(counties[i]) for i in A] for m, A in sets.items()}
    # Rolling protocol, as an agency would run it: every 14 days from 1 Oct 2020 to 1 May 2022,
    # the covariance of the previous 120 days chooses the sensors, and they are scored on the
    # next 60 days (mutual information under that window's covariance).
    roll = {B: {} for B in BUDGETS}
    rref = {B: {} for B in BUDGETS}
    queries = pd.date_range("2020-10-01", "2022-05-01", freq="14D")
    import SYNTHETIC.SEIR.synthetic as syn
    for q in queries:
        tr = X.loc[q - pd.Timedelta(days=120): q - pd.Timedelta(days=1)].to_numpy()
        te = X.loc[q: q + pd.Timedelta(days=59)].to_numpy()
        Str, Ste = np.cov(tr, rowvar=False), np.cov(te, rowvar=False)
        # The same model started from the state reported on the query day, as an agency
        # would run it: infected share = reported cases of the last 10 days (one infectious
        # period 1/gamma) per resident, susceptible share = 1 - cumulative cases per resident.
        # Parameters and horizon are the paper's (beta = 0.3, gamma = 0.1, t* = 30).
        x_now = np.clip(X.loc[q - pd.Timedelta(days=9): q].to_numpy().sum(0), 1e-7, 0.5)
        s_now = np.clip(1.0 - cum.loc[q].to_numpy() / N_i, 0.05, 1.0)
        with contextlib.redirect_stdout(io.StringIO()):
            S_now = syn.integrate(K, N_i, F, vc.BETA, vc.GAMMA, x_now, vc.T_STAR, S0=s_now)[2]
        for B in BUDGETS:
            sets = vc.method_sets(G, Str, w, N_i, B)
            sets["greedy_model"] = vc.greedy_cmi(S_model, w, B)
            sets["greedy_model_now"] = vc.greedy_cmi(S_now, w, B)
            for m, A in sets.items():
                roll[B].setdefault(m, []).append(mi(A, Ste, w))
                rref[B].setdefault(m, []).append(refit(A, w, tr, te))
            rs = [list(rng.permutation(K)[:B]) for _ in range(100)]
            roll[B].setdefault("random", []).append(float(np.mean([mi(A, Ste, w) for A in rs])))
            rref[B].setdefault("random", []).append(float(np.mean([refit(A, w, tr, te) for A in rs])))
    res["rolling"] = {"queries": len(queries),
                      "mi_mean": {B: {m: float(np.mean(v)) for m, v in d.items()} for B, d in roll.items()},
                      "mi_median": {B: {m: float(np.median(v)) for m, v in d.items()} for B, d in roll.items()},
                      "nmse_refit_mean": {B: {m: float(np.mean(v)) for m, v in d.items()} for B, d in rref.items()},
                      "nmse_refit_median": {B: {m: float(np.median(v)) for m, v in d.items()} for B, d in rref.items()},
                      # share of queries on which the model-only Greedy-CMI set predicts the next
                      # 60 days better (lower refit error) than each other method's set
                      "model_win_share_refit": {B: {m: float(np.mean(np.array(d["greedy_model"]) < np.array(v)))
                                                    for m, v in d.items() if m != "greedy_model"}
                                                for B, d in rref.items()},
                      "greedy_best_share": {B: float(np.mean([
                          max(d[m][i] for m in d) - d["greedy"][i] <= 1e-9 for i in range(len(queries))]))
                          for B, d in roll.items()}}
    print(st, json.dumps({k: res[k] for k in ("mi", "nmse_refit", "rolling")})[:1500], flush=True)
    return res


def write_tex(res):
    names = [("greedy", r"\textsc{Greedy-CMI}, sample cov."), ("krause", r"\textsc{Krause}"),
             ("highvar", r"\textsc{High-Var.}"), ("degree", r"\textsc{Degree}"),
             ("between", r"\textsc{Betweenness}"), ("pop", r"\textsc{Pop.-Weighted}"),
             ("random", r"\textsc{Random}")]
    q = res["GA"]["rolling"]["queries"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Reported COVID-19 cases. Share of the " + str(q) + r" queries on which the sensors "
             r"that \textsc{Greedy-CMI} chooses from the commuting model alone, without case data, predict "
             r"the statewide incidence of the next 60 days better than the sensors of each other method. "
             r"Each predictor is fitted on the previous 120 days. \textsc{Greedy-CMI}, sample cov.\ runs "
             r"\textsc{Greedy-CMI} on the sample covariance of those 120 days.}",
             r"\label{tab:covid}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Georgia} & \multicolumn{2}{c}{Iowa} & \multicolumn{2}{c}{Texas} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             r"Versus & $B{=}4$ & $B{=}8$ & $B{=}4$ & $B{=}8$ & $B{=}4$ & $B{=}8$ \\", r"\midrule"]
    for key, lab in names:
        vals = [res[st]["rolling"]["model_win_share_refit"][B][key] for st in STATES for B in ("4", "8")]
        lines.append(lab + " & " + " & ".join(f"{100 * v:.0f}\\%" for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "covid_cases.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if "--tex" in sys.argv:
        write_tex(json.load(open(OUT / "covid_cases.json")))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    jhu = pd.read_csv(args.data)
    res = {st: state_row(st, jhu) for st in STATES}
    OUT.mkdir(exist_ok=True)
    with open(OUT / "covid_cases.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    write_tex(json.load(open(OUT / "covid_cases.json")))


if __name__ == "__main__":
    main()
