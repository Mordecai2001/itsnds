"""Appendix summary table: Greedy-CMI against every baseline on every system.

Reads the placement results that the experiment scripts save and writes one LaTeX
table with a row per system. Each cell is the mutual information I(X_A; Z), in nats,
of a method's sensors at budget B = 4 or B = 8.

    python placement_table.py         # from experiments/, writes outputs_table/

Inputs (run these first):
    SYNTHETIC/SEIR/synthetic.py        -> SYNTHETIC/SEIR/outputs/placement.json
    EPIDEMIC/run_real_all.py           -> EPIDEMIC/outputs_real/placement_<source>_<state>.json
    SYNTHETIC/LV/lv_placement_paper.py -> SYNTHETIC/LV/outputs_lv/paper/lv_placement.json
    LAKES/heldout/lake_heldout_eval.py -> LAKES/heldout/results/heldout_results.json
    validation_cle.py                  -> outputs_table/validation_cle.json (the Krause baseline)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_table"
BUDGETS = (4, 8)              # 8 is the lake experiment's budget, the smallest maximum of any system
METHODS = ["greedy", "krause", "highvar", "degree", "between", "pop", "random"]
HEAD = [r"\textsc{Greedy-CMI}", r"\textsc{Krause}", r"\textsc{High-Var.}", r"\textsc{Degree}",
        r"\textsc{Betweenness}", r"\textsc{Pop.-Weighted}", r"\textsc{Random}"]
MODEL_KEY = {"greedy": "g", "highvar": "d", "degree": "deg", "between": "bet",
             "pop": "pop", "random": "rm"}
LAKE_KEY = {"greedy": "empirical", "highvar": "high_variance", "degree": "degree",
            "between": "betweenness", "random": "random"}


def model_row(path):
    """A model-based system: every set is scored under the covariance Greedy-CMI optimises.
    Returns K and {budget: {method: MI in nats}}."""
    d = json.load(open(path))
    Bs, mi = d["budgets"], d["mi"]
    return d["K"], {B: {m: mi[k][Bs.index(B)] for m, k in MODEL_KEY.items()} for B in BUDGETS}


def lake_row(path):
    """Lakes: every set is scored under the covariance of the held-out days, and the
    value is the mean over the 50 query days. Greedy-CMI is given only the sample
    covariance of 50 held-out days. The mean curves start at B = 0."""
    d = json.load(open(path))
    curves = d["placement"]["mean_curves"]
    return d["K"], {B: {m: curves[k][B] for m, k in LAKE_KEY.items()} for B in BUDGETS}


def with_krause(row, key):
    """Add the Krause baseline from validation_cle.py to a row's values."""
    K, vals = row
    kr = json.load(open(OUT / "validation_cle.json"))[key]["mi"]
    for B in BUDGETS:
        vals[B]["krause"] = kr[str(B)]["krause"]
    return K, vals


def rows():
    """(group, system, (K, values)); a new group starts a rule."""
    out = [("sir", "SIR, synthetic",
            with_krause(model_row(HERE / "SYNTHETIC/SEIR/outputs/placement.json"), "SIR synthetic"))]
    names = {"ga": "Georgia", "ia": "Iowa", "tx": "Texas"}
    for st in ("ga", "ia", "tx"):
        for src, lab in (("facebook", "Facebook"), ("fred", "FRED")):
            out.append(("sir", f"SIR, {names[st]} ({lab})",
                        with_krause(model_row(HERE / f"EPIDEMIC/outputs_real/placement_{src}_{st}.json"),
                                    f"SIR {st.upper()} {src}")))
    out.append(("lv", "Lotka-Volterra, synthetic",
                with_krause(model_row(HERE / "SYNTHETIC/LV/outputs_lv/paper/lv_placement.json"), "Lotka-Volterra")))
    out.append(("lake", "Lakes, held-out years",
                with_krause(lake_row(HERE / "LAKES/heldout/results/heldout_results.json"), "Lakes")))
    return out


def cells(vals):
    """Nats to three decimals, with the best method of the row in bold (ties too)."""
    best = max(round(v, 3) for v in vals.values())
    s = []
    for m in METHODS:
        if m not in vals:
            s.append("n/a")
            continue
        v = round(vals[m], 3)
        s.append(rf"\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}")
    return s


def average_ranks(systems):
    """Mean rank of each method across systems, rank 1 = highest MI, ties averaged."""
    ranks = {m: [] for m in METHODS}
    for vals in systems:
        v = {m: round(x, 3) for m, x in vals.items()}
        for m, x in v.items():
            above = sum(1 for y in v.values() if y > x)
            tied = sum(1 for y in v.values() if y == x)
            ranks[m].append(above + (tied + 1) / 2)
    return {m: sum(r) / len(r) for m, r in ranks.items()}


def main():
    R = rows()
    # One row per system. Each method gets a column pair, B = 4 then B = 8, so the
    # table spans the page width with half as many rows.
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in HEAD)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(METHODS)))
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Sensor placement on every system. Each entry is the mutual "
             r"information $I(\mathbf{X}_A; Z)$, in nats, of a method's sensors at budget "
             r"$B=4$ and $B=8$. \textsc{Krause} greedily maximizes the spatial mutual information "
             r"$I(\mathbf{X}_A; \mathbf{X}_{V \setminus A})$ of Krause et al.~\cite{Krause2008}. "
             r"Within a row, every method is scored under the same "
             r"covariance: the Lyapunov ODE for the SIR networks, "
             r"$3000$ simulated trajectories for Lotka-Volterra, and the "
             r"held-out days for the lakes. The lake values are means over $50$ query days, "
             r"and there \textsc{Greedy-CMI} and \textsc{Krause} only see the sample covariance of $50$ days. "
             r"The target $Z$ differs between systems, so values should be compared within a "
             r"row. The best method at each budget is in bold, ties included. "
             r"\textsc{Population-Weighted} does not apply to the lakes, whose target weights "
             r"every lake equally. The last row is each method's average rank over the "
             r"systems where it applies, where 1 is best and tied methods share the mean rank.}",
             r"\label{tab:placement_summary}",
             r"\footnotesize",
             r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{lr" + "rr" * len(METHODS) + "}",
             r"\toprule",
             r"& & " + head + r" \\",
             rules,
             r"System & $K$ & " + " & ".join(["$B{=}4$ & $B{=}8$"] * len(METHODS)) + r" \\",
             r"\midrule"]
    prev = None
    for grp, name, (K, vals) in R:
        if prev is not None and grp != prev:
            lines.append(r"\midrule")
        prev = grp
        c4, c8 = cells(vals[4]), cells(vals[8])
        lines.append(f"{name} & {K} & " + " & ".join(f"{a} & {b}" for a, b in zip(c4, c8)) + r" \\")
    # Average rank of each method over the systems where it applies (1 is best). Values
    # are ranked as printed, to three decimals, so printed ties share the mean rank.
    avg = {B: average_ranks([vals[B] for _, _, (_, vals) in R]) for B in BUDGETS}
    best = {B: min(avg[B].values()) for B in BUDGETS}
    fmt = lambda B, m: (rf"\textbf{{{avg[B][m]:.2f}}}" if abs(avg[B][m] - best[B]) < 1e-9
                        else f"{avg[B][m]:.2f}")
    lines += [r"\midrule",
              r"Average rank & & " + " & ".join(f"{fmt(4, m)} & {fmt(8, m)}" for m in METHODS) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    OUT.mkdir(exist_ok=True)
    (OUT / "placement_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for grp, name, (K, vals) in R:
        for B in BUDGETS:
            print(f"{name[:34]:<34} K={K:<3} B={B} "
                  + " ".join(f"{m}={vals[B].get(m, float('nan')):.3f}" for m in METHODS))
    print(f"wrote {OUT / 'placement_table.tex'}")


if __name__ == "__main__":
    main()
