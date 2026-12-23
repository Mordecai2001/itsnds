"""Summarize outputs_table/rebuttal_uncertainty.json (Table 16) and
outputs_table/rebuttal_horizons.json (Table 17) into the numbers that Appendices R and S and
the E2 paragraph quote. Writes outputs_table/rebuttal_n3n5_summary.md.

    python rebuttal_n3n5_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs_table"
NETS = ["SIR synthetic", "SIR GA facebook", "SIR GA fred", "SIR IA facebook", "SIR IA fred",
        "SIR TX facebook", "SIR TX fred"]
TOL = 0.005


def n3(lines):
    r = json.load(open(OUT / "rebuttal_uncertainty.json"))
    base = ["krause_mixture", "highvar_mixture", "degree", "between", "pop", "random"]
    lines += ["## Table 16: unknown seed county and beta (Table 2 metric on prior trajectories, lower is better)", "",
              "| Network | between-scenario share of Var(Z) | B | mixture | nominal | best baseline (which) | "
              "sample 1000 | sample 10000 |", "|---|---|---|---|---|---|---|---|"]
    cnt = {"mix_vs_nominal_better": 0, "mix_vs_base": [0, 0, 0], "mix_vs_s1000": [0, 0, 0],
           "mix_vs_s10000": [0, 0, 0], "cases": 0}
    rel_nom, rel_base = [], []
    for net in NETS:
        n = r[net]
        for B in ("4", "8"):
            sc = n["scores"][B]
            g = sc["greedy_mixture"]["nmse_refit"]; nom = sc["greedy_nominal"]["nmse_refit"]
            bname = min(base, key=lambda m: sc[m]["nmse_refit"]); bv = sc[bname]["nmse_refit"]
            s1, s10 = sc["greedy_sample_1000"]["nmse_refit"], sc["greedy_sample_10000"]["nmse_refit"]
            lines.append(f"| {net} | {n['var_share_between_scenarios']:.3f} | {B} | {g:.3f} | {nom:.3f} | "
                         f"{bv:.3f} ({bname}) | {s1:.3f} | {s10:.3f} |")
            if net == "SIR synthetic":
                continue          # every method is below 0.01 there: not informative
            cnt["cases"] += 1
            cnt["mix_vs_nominal_better"] += g < nom - TOL
            for key, other in (("mix_vs_base", bv), ("mix_vs_s1000", s1), ("mix_vs_s10000", s10)):
                d = g - other
                cnt[key][0 if d < -TOL else (1 if d <= TOL else 2)] += 1
            rel_nom.append((nom - g) / nom)
            rel_base.append((bv - g) / bv)
    lines += ["", f"County networks only ({cnt['cases']} cases; on the synthetic network every method leaves "
              f"less than 1% unexplained):",
              f"- mixture better than nominal by more than {TOL}: {cnt['mix_vs_nominal_better']} of {cnt['cases']}; "
              f"error reduction vs nominal: mean {100 * np.mean(rel_nom):.0f}%, range "
              f"{100 * min(rel_nom):.0f}% to {100 * max(rel_nom):.0f}%",
              f"- mixture vs best baseline (better / within {TOL} / worse): {cnt['mix_vs_base']}; "
              f"error reduction mean {100 * np.mean(rel_base):.0f}%, range {100 * min(rel_base):.0f}% to "
              f"{100 * max(rel_base):.0f}%",
              f"- mixture vs greedy on 1,000 prior trajectories: {cnt['mix_vs_s1000']}",
              f"- mixture vs greedy on 10,000 prior trajectories: {cnt['mix_vs_s10000']}", ""]


def n5(lines):
    r = json.load(open(OUT / "rebuttal_horizons.json"))
    base = ["krause", "highvar", "degree", "between", "pop", "random"]
    lines += ["## Table 17: sets chosen at t*=30, read at other horizons (Table 2 metric at each t, lower is better)", "",
              "| Network | t | B | fixed (t*=30) | re-chosen at t | multi-horizon | best baseline (which) |",
              "|---|---|---|---|---|---|---|"]
    stats = {"fixed_vs_base": [0, 0, 0], "multi_vs_base": [0, 0, 0], "cases": 0}
    loss_fixed, loss_multi = [], []
    per_t = {}
    for net in NETS:
        n = r[net]
        for t, byB in n["scores"].items():
            for B, sc in byB.items():
                f, rc, mu = (sc[m]["nmse_refit"] for m in ("greedy", "greedy_rechosen", "greedy_multi"))
                bname = min(base, key=lambda m: sc[m]["nmse_refit"]); bv = sc[bname]["nmse_refit"]
                lines.append(f"| {net} | {float(t):.0f} | {B} | {f:.3f} | {rc:.3f} | {mu:.3f} | {bv:.3f} ({bname}) |")
                if float(t) == 30.0:
                    continue
                stats["cases"] += 1
                for key, val in (("fixed_vs_base", f), ("multi_vs_base", mu)):
                    d = val - bv
                    stats[key][0 if d < -TOL else (1 if d <= TOL else 2)] += 1
                loss_fixed.append((f - rc) / rc); loss_multi.append((mu - rc) / rc)
                per_t.setdefault(float(t), {"fixed": [], "multi": []})
                per_t[float(t)]["fixed"].append((f - rc) / rc); per_t[float(t)]["multi"].append((mu - rc) / rc)
    lines += ["", f"Horizons 20, 25, 35, 40 on all seven networks ({stats['cases']} cases):",
              f"- fixed vs best baseline (better / within {TOL} / worse): {stats['fixed_vs_base']}",
              f"- multi-horizon vs best baseline (better / within {TOL} / worse): {stats['multi_vs_base']}",
              f"- extra error vs re-chosen: fixed mean {100 * np.mean(loss_fixed):.0f}% "
              f"(max {100 * max(loss_fixed):.0f}%), multi-horizon mean {100 * np.mean(loss_multi):.0f}% "
              f"(max {100 * max(loss_multi):.0f}%)"]
    for t in sorted(per_t):
        lines.append(f"- t={t:.0f}: fixed +{100 * np.mean(per_t[t]['fixed']):.0f}% (max "
                     f"{100 * max(per_t[t]['fixed']):.0f}%), multi +{100 * np.mean(per_t[t]['multi']):.0f}% "
                     f"(max {100 * max(per_t[t]['multi']):.0f}%)")
    # cost of the multi-horizon set at t = 30 itself
    c30 = [(r[n_]["scores"]["30.0"][B]["greedy_multi"]["nmse_refit"] - r[n_]["scores"]["30.0"][B]["greedy"]["nmse_refit"])
           / r[n_]["scores"]["30.0"][B]["greedy"]["nmse_refit"] for n_ in NETS for B in ("4", "8")]
    lines.append(f"- at t=30 the multi-horizon set costs {100 * np.mean(c30):.1f}% on average (max {100 * max(c30):.0f}%)")


def main():
    lines = ["# Tables 16 and 17: unknown seed and parameters, other horizons", ""]
    n3(lines)
    n5(lines)
    (OUT / "rebuttal_n3n5_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
