"""Write the four camera-ready appendix tables: Table 12 (sample-based baselines on the CLE and
agent-based checks, Appendix L),
Table 15 (running time, Appendix Q), Table 16 (unknown seed and parameters, Appendix R) and
Table 17 (other horizons, Appendix S).

Reads outputs_table/rebuttal_{baselines,uncertainty,horizons,runtime}.json and
outputs_table/agent_baselines.json, and writes
tab_samplebased.tex, tab_runtime.tex, tab_uncertainty.tex and tab_horizons.tex into the folder
given on the command line (default outputs_table/). Only formats numbers, so it is a document
build, not an experiment.

    python rebuttal_tables.py [output folder]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "outputs_table"
NETS = [("SIR synthetic", "SIR, synthetic"),
        ("SIR GA facebook", "SIR, Georgia (Facebook)"), ("SIR GA fred", "SIR, Georgia (FRED)"),
        ("SIR IA facebook", "SIR, Iowa (Facebook)"), ("SIR IA fred", "SIR, Iowa (FRED)"),
        ("SIR TX facebook", "SIR, Texas (Facebook)"), ("SIR TX fred", "SIR, Texas (FRED)")]
BS = ("4", "8")
TOL = 0.005


def bold_min(vals, digits=3):
    best = min(round(v, digits) for v in vals)
    return [rf"\textbf{{{v:.{digits}f}}}" if round(v, digits) == best else f"{v:.{digits}f}" for v in vals]


def header(groups, sub="$B{=}4$ & $B{=}8$"):
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{g}}}" for g in groups)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(groups)))
    return head, rules, " & ".join([sub] * len(groups))


def tab_samplebased(out):
    r = json.load(open(SRC / "rebuttal_baselines.json"))
    a = json.load(open(SRC / "agent_baselines.json"))
    cols = [("Greedy-CMI", None, None), ("Sample, $M{=}50$", "n1", "50"), ("Sample, $M{=}200$", "n1", "200"),
            ("Sample, $M{=}1000$", "n1", "1000"), ("Sample, $M{=}10^4$", "n1", "10000"),
            ("GreedyMI, $T{=}1000$", "n2", "T1000_b2_q10"), ("GreedyMI, $T{=}10^4$", "n2", "T10000_b2_q10")]
    head, rules, sub = header([c[0] for c in cols])
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Selecting sensors from simulated trajectories instead of the Lyapunov covariance, on both out-of-model "
             r"checks. Each entry is the fraction of $\mathrm{Var}(Z)$ left unexplained by the best linear predictor of $Z$ "
             r"from a method's sensors, fitted on $10{,}000$ simulations of the check and scored on $10{,}000$ independent "
             r"ones. \textsc{Greedy-CMI} uses the Lyapunov covariance. Sample runs \textsc{Greedy-CMI} on the sample "
             r"covariance of $M$ simulated CLE trajectories. GreedyMI is the algorithm of Mishra et "
             r"al.~\cite{mishra2026information} on node states split at their medians, with $Z$ in 10 bins, from $T$ CLE "
             r"trajectories. The sampled columns are means over 2 to 20 independent draws of the trajectories, and both "
             r"halves score the same sensor sets. The \textsc{Greedy-CMI} columns are rescored on the same simulations as the "
             r"others and differ from Tables~\ref{tab:validation_cle_full} and~\ref{tab:validation_abm} by simulation noise "
             r"of at most 0.01 (CLE) and 0.02 (agents). Lower is better, and the best entry at each budget is in bold, ties "
             r"included.}",
             r"\label{tab:samplebased}", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{lr" + "rr" * len(cols) + "}", r"\toprule",
             r"& & " + head + r" \\", rules, r"System & $K$ & " + sub + r" \\", r"\midrule"]
    span = 2 + 2 * len(cols)
    for panel, data, sampled in (("CLE check", r, lambda n: n), ("Agent-based check", a, lambda n: n["cle_selected"])):
        if panel != "CLE check":
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{span}}}{{l}}{{\textit{{{panel}}}}} \\")
        for key, name in NETS:
            n = data[key]
            per_b = {}
            for B in BS:
                vals = [n["paper_methods"][B]["greedy"]["nmse_refit"] if kind is None
                        else sampled(n)[kind][k][B]["nmse_refit"]["mean"] for _, kind, k in cols]
                per_b[B] = bold_min(vals)
            cells = [f"{x} & {y}" for x, y in zip(per_b["4"], per_b["8"])]
            lines.append(f"{name} & {n['K']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out / "tab_samplebased.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_uncertainty(out):
    r = json.load(open(SRC / "rebuttal_uncertainty.json"))
    base = ["krause_mixture", "highvar_mixture", "degree", "between", "pop", "random"]
    groups = ["Mixture", "Known seed", "Best baseline", "Sample, $M{=}1000$"]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{g}}}" for g in groups)
    rules = " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(groups)))
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Sensor placement when the seed county and the infection rate are unknown. The seed county is "
             r"uniform over the network and $\beta$ is uniform on $[0.25, 0.35]$. Each entry is the fraction of "
             r"$\mathrm{Var}(Z)$ left unexplained by the best linear predictor of $Z$ from a method's sensors, fitted on "
             r"$10{,}000$ CLE trajectories drawn from this prior and scored on $10{,}000$ independent ones. Mixture runs "
             r"\textsc{Greedy-CMI} on the covariance of the mixture, Eq.~\eqref{eq:mixture}. Known seed is the set of "
             r"\textsc{Greedy-CMI} in Table~\ref{tab:placement_summary}, chosen for the lowest-degree seed county and "
             r"$\beta = 0.3$. Best baseline is the best of \textsc{Krause} and \textsc{High-Variance} on the mixture "
             r"covariance, \textsc{Degree}, \textsc{Betweenness}, \textsc{Population-Weighted} and the mean of 100 random "
             r"sets, and it is \textsc{Population-Weighted} on every county network. Sample runs \textsc{Greedy-CMI} on the "
             r"sample covariance of $1000$ trajectories from the prior. Scenario share is the fraction of $\mathrm{Var}(Z)$ "
             r"due to the unknown seed and rate. Lower is better, and the best entry at each budget is in bold, ties "
             r"included.}",
             r"\label{tab:uncertainty}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{lrr" + "rr" * len(groups) + "}", r"\toprule",
             r"& & & " + head + r" \\", rules,
             r"System & $K$ & Scenario share & " + " & ".join(["$B{=}4$ & $B{=}8$"] * len(groups)) + r" \\",
             r"\midrule"]
    for key, name in NETS:
        n = r[key]
        per_b = {}
        for B in BS:
            sc = n["scores"][B]
            bv = min(sc[m]["nmse_refit"] for m in base)
            vals = [sc["greedy_mixture"]["nmse_refit"], sc["greedy_nominal"]["nmse_refit"], bv,
                    sc["greedy_sample_1000"]["nmse_refit"]]
            per_b[B] = bold_min(vals)
        cells = [f"{a} & {b}" for a, b in zip(per_b["4"], per_b["8"])]
        lines.append(f"{name} & {n['K']} & {n['var_share_between_scenarios']:.3f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out / "tab_uncertainty.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_horizons(out):
    r = json.load(open(SRC / "rebuttal_horizons.json"))
    base = ["krause", "highvar", "degree", "between", "pop", "random"]
    rows = []
    for t in ("20.0", "25.0", "30.0", "35.0", "40.0"):
        ext = {"greedy": [], "greedy_multi": []}
        cnt = {"greedy": [0, 0, 0], "greedy_multi": [0, 0, 0]}
        for key, _ in NETS:
            for B in BS:
                sc = r[key]["scores"][t][B]
                rc = sc["greedy_rechosen"]["nmse_refit"]
                bv = min(sc[m]["nmse_refit"] for m in base)
                for m in ext:
                    v = sc[m]["nmse_refit"]
                    ext[m].append(100 * (v - rc) / rc)
                    d = v - bv
                    cnt[m][0 if d < -TOL else (1 if d <= TOL else 2)] += 1
        rows.append((int(float(t)), ext, cnt))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Sensor sets read at other horizons $t$, on the seven SIR networks at $B=4$ and $B=8$ (14 cases per "
             r"row). Fixed is the set of \textsc{Greedy-CMI} chosen for $t^* = 30$. Multi is chosen once for all five "
             r"horizons by Eq.~\eqref{eq:multi}. Extra error is the mean increase, with the maximum in brackets, of the "
             r"unexplained fraction of $\mathrm{Var}(Z)$ over \textsc{Greedy-CMI} re-chosen for each $t$, scored on CLE "
             r"trajectories simulated to $t$. The last columns count the cases in which the set is better than, within "
             r"0.005 of, or worse than the best baseline chosen for $t^* = 30$.}",
             r"\label{tab:horizons}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{rrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Extra error (\%)} & \multicolumn{2}{c}{Vs.\ best baseline} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"$t$ & Fixed & Multi & Fixed & Multi \\", r"\midrule"]
    for t, ext, cnt in rows:
        f = f"{np.mean(ext['greedy']):.0f} ({max(ext['greedy']):.0f})"
        m = f"{np.mean(ext['greedy_multi']):.0f} ({max(ext['greedy_multi']):.0f})"
        lines.append(f"{t} & {f} & {m} & {'/'.join(map(str, cnt['greedy']))} & "
                     f"{'/'.join(map(str, cnt['greedy_multi']))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_horizons.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_runtime(out):
    r = json.load(open(SRC / "rebuttal_runtime.json"))
    threads = r.get("threads") or "the default number of"
    # rebuttal_runtime.py records the GPU model, or null when it ran without a CUDA GPU. The JSON of
    # the paper's run predates that field, and the paper reports an NVIDIA A40 for it.
    gpu = r.get("gpu", "NVIDIA A40")
    hw = f"with {threads} CPU threads and one {gpu} GPU" if gpu else f"with {threads} CPU threads and no GPU"
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Wall-clock time in seconds on synthetic networks of mean degree about 6, " + hw + r". "
             r"The Lyapunov ODE is solved with a dense or a sparse Jacobian, and \textsc{Greedy-CMI} "
             r"selects $\min(50, K/2)$ sensors. The last column simulates the $1000$ CLE trajectories whose sample "
             r"covariance Table~\ref{tab:samplebased} evaluates" + ("" if gpu else r", and is n/a without a GPU") + r".}",
             r"\label{tab:runtime}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
             r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"& & \multicolumn{2}{c}{Lyapunov ODE} & & \\", r"\cmidrule(lr){3-4}",
             r"$K$ & Edges & Dense & Sparse & \textsc{Greedy-CMI} & CLE, GPU \\", r"\midrule"]

    def s(x):
        return f"{x:.2f}" if x < 10 else f"{x:.0f}"
    for row in r["rows"]:
        cle = row.get("cle_1000_gpu_s")          # absent (or null) when the run had no GPU
        lines.append(f"{row['K']} & {row['edges']} & {s(row['lyap_fast_s'])} & {s(row['lyap_sparse_s'])} & "
                     f"{row['greedy_s']:.3f} & {s(cle) if cle is not None else 'n/a'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "tab_runtime.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    out.mkdir(parents=True, exist_ok=True)
    for f in (tab_samplebased, tab_uncertainty, tab_horizons, tab_runtime):
        f(out)
    print("wrote", ", ".join(p.name for p in sorted(out.glob("tab_*.tex"))), "to", out)


if __name__ == "__main__":
    main()
