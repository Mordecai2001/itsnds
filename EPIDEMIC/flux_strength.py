"""
flux_strength.py: how strong the scaled mobility flux of each real network is
============================================================================

E2 scales both flux sources by 0.05. The commuting flows (FRED) are counts of workers, so the
scaled flux moves about 1% of a county's population per day. The Facebook Social Connectedness
Index is a relative friendship index rather than a count, so the same scaling gives a far
stronger coupling. This script reports, for each network, the daily outflow of every county
divided by its population, and how dense the mobility graph is.

    python EPIDEMIC/flux_strength.py      # from experiments/, writes outputs_table/flux_strength.json
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from EPIDEMIC.real import build_real  # noqa: E402


def main():
    os.chdir(ROOT)
    out = {}
    for src, mode in (("fred", "match_fred"), ("facebook", "match_fred"), ("facebook", "raw")):
        for st in ("GA", "IA", "TX"):
            with contextlib.redirect_stdout(io.StringIO()):
                G, K, N, F = build_real(st, src, scaling=0.05, data_dir="data", limit_k=50,
                                        facebook_flux=mode)
            ratio = F.sum(axis=1) / N
            key = f"{src}_{st.lower()}" + ("_raw_sci" if mode == "raw" else "")
            out[key] = {
                "K": int(K),
                "median_daily_outflow_over_N": float(np.median(ratio)),
                "max_daily_outflow_over_N": float(ratio.max()),
                "edges": int(G.number_of_edges()),
                "density": float(G.number_of_edges() / (K * (K - 1) / 2)),
            }
            r = out[key]
            print(f"{key:12s} median outflow/N per day {r['median_daily_outflow_over_N']:8.4f}  "
                  f"max {r['max_daily_outflow_over_N']:8.3f}  edges {r['edges']}  density {r['density']:.3f}")
    os.makedirs("outputs_table", exist_ok=True)
    with open(os.path.join("outputs_table", "flux_strength.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote outputs_table/flux_strength.json")


if __name__ == "__main__":
    main()
