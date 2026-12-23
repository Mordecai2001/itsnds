"""Summarize outputs_table/rebuttal_baselines.json (Table 12) into the numbers that Appendix L
and E2 quote: the mean extra error of each sample-based method over Greedy-CMI on the Lyapunov
covariance, and how often each one beats the best baseline. Writes
outputs_table/rebuttal_baselines_summary.md.

    python rebuttal_baselines_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_table"
NETS = ["SIR synthetic", "SIR GA facebook", "SIR GA fred", "SIR IA facebook", "SIR IA fred",
        "SIR TX facebook", "SIR TX fred"]
BASE = ["krause", "highvar", "degree", "between", "pop"]


def main():
    r = json.load(open(OUT / "rebuttal_baselines.json"))
    variants = [("Sample M=50", "n1", "50"), ("Sample M=200", "n1", "200"), ("Sample M=1000", "n1", "1000"),
                ("Sample M=10000", "n1", "10000"),
                ("GreedyMI T=1000 b=2 q=10", "n2", "T1000_b2_q10"), ("GreedyMI T=10000 b=2 q=10", "n2", "T10000_b2_q10"),
                ("GreedyMI T=10000 b=2 q=20", "n2", "T10000_b2_q20"), ("GreedyMI T=1000 b=4 q=10", "n2", "T1000_b4_q10"),
                ("GreedyMI T=10000 b=4 q=10", "n2", "T10000_b4_q10")]
    lines = ["# Table 12, sample-based baselines: share of Var(Z) unexplained on 10,000 test CLE trajectories (lower is better)", "",
             "Greedy-CMI = the paper's method on the Lyapunov covariance, rescored on the same trajectories. "
             "Best baseline = the best of Krause, High-Var, Degree, Betweenness, Pop-Weighted and the random mean. "
             "Sample and GreedyMI cells are means over draws (min to max in brackets).", ""]
    hdr = "| Network | B | Greedy-CMI | paper value | best baseline | " + " | ".join(v[0] for v in variants) + " |"
    lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    rel = {v[0]: [] for v in variants}
    wins = {v[0]: [0, 0, 0] for v in variants}   # GCMI better by >0.005, within 0.005, worse by >0.005
    beats_base = {v[0]: 0 for v in variants}
    gbase = 0
    for net in NETS:
        n = r[net]
        for B in ("4", "8"):
            pm = n["paper_methods"][B]
            g = pm["greedy"]["nmse_refit"]
            base = min([pm[m]["nmse_refit"] for m in BASE if m in pm] + [pm["random"]["nmse_refit"]["mean"]])
            gbase += g < base
            paper = n["check"][B]["paper_greedy_nmse_refit"] if n.get("check") else float("nan")
            cells = []
            for name, kind, key in variants:
                s = n[kind][key][B]["nmse_refit"]
                cells.append(f"{s['mean']:.3f} [{s['min']:.3f} to {s['max']:.3f}]")
                rel[name].append((s["mean"] - g) / g)
                d = s["mean"] - g
                wins[name][0 if d > 0.005 else (1 if d >= -0.005 else 2)] += 1
                beats_base[name] += s["mean"] < base
            lines.append(f"| {net} | {B} | {g:.3f} | {paper:.3f} | {base:.3f} | " + " | ".join(cells) + " |")
    lines += ["", f"Greedy-CMI beats the best baseline in {gbase} of 14 cases.", "",
              "| Variant | mean relative error vs Greedy-CMI | Greedy-CMI better / within 0.005 / worse | beats best baseline |",
              "|---|---|---|---|"]
    for name, _, _ in variants:
        w = wins[name]
        lines.append(f"| {name} | {100 * np.mean(rel[name]):+.1f}% (range {100 * min(rel[name]):+.1f}% to "
                     f"{100 * max(rel[name]):+.1f}%) | {w[0]} / {w[1]} / {w[2]} | {beats_base[name]} of 14 |")
    (OUT / "rebuttal_baselines_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
