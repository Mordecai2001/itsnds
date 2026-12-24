# Fast Information-Theoretic Surveillance in Continuous Network Dynamical Systems

Rares-Mihail Neagu and Bijaya Adhikari, University of Iowa

Code and results for the AAMAS 2027 paper of the same title. The full version of the paper, with
all appendices, is [`itsnds_full_version.pdf`](itsnds_full_version.pdf). The appendix letters and
table numbers below refer to it.

The code needs Python 3.10+, with numpy, scipy,
pandas, networkx, matplotlib, scikit-learn, requests and PyTorch. `SYNTHETIC/LV/synthetic_lv.py`
also imports `scienceplots`, and `LAKES/make_lake_csv_from_lakebed.py` needs `pyarrow`.

## Layout

| Path | What it does | Paper |
| --- | --- | --- |
| `SYNTHETIC/SEIR/synthetic.py` | synthetic metapopulation network, SIR + Lyapunov ODE, Greedy-CMI and baselines. Writes Figure 2 (`SYNTHETIC/SEIR/outputs/mi_mmse_col.pdf`, one column with square panels) and the E1 sweeps of Table 1 (`SYNTHETIC/SEIR/outputs/placement.json`) next to itself, wherever it is run from | E1 |
| `EPIDEMIC/real.py`, `EPIDEMIC/run_real_all.py` | Facebook and FRED county mobility for GA, IA and TX, Lyapunov covariance, MI and MMSE sweeps. The Facebook matrix is rescaled to the total flux of the FRED matrix of the same state (`build_real(..., facebook_flux="match_fred")`, the default) | E2 |
| `greedy_rank1.py` | Greedy-CMI: Algorithm 1 with unit costs, the setting of every experiment, with the O(K^2)-per-iteration rank-one update of Section 5. It returns fewer than B nodes only if every remaining node has zero posterior variance. Used by `SYNTHETIC/SEIR/synthetic.py` (and through it `EPIDEMIC/real.py`), `SYNTHETIC/LV/synthetic_lv.py`, `validation_cle.py`, `theory_gamma.py`, `runtime.py`, `LAKES/heldout/lake_heldout_eval.py`, the `rebuttal_*.py` scripts, and every script that takes its greedy from one of these. `SYNTHETIC/SEIR/ncov_eval.py` uses it for the downstream-MI figure of Appendix F. Two scripts keep their own greedy loop, `LAKES/ncov_eval_lakes.py` and `LAKES/lake_paper.py`, in the per-candidate Schur-complement form of Appendix D (the same choices with unit costs) | all |
| `SYNTHETIC/SEIR/ncov.py` | G-NCovE model and training. Its evaluation block prints the numbers of the estimator comparison in Appendix F (Table 5): for each K, the relative Frobenius error of G-NCovE, the sample covariance and Ledoit-Wolf for M in {25, 50, 100, 200, 500} samples, against a CLE reference covariance from 20,000 trajectories (`output_ncov/covariances/gt_cov_K*.npy`) | Appendix F |
| `SYNTHETIC/SEIR/ncov_eval.py` | covariance fidelity, inference time and downstream MI of the covariance estimators (the figures of Appendix F), from the cached results in `output_ncov/results/`. The downstream figure runs Greedy-CMI for I(X_A; Z) with each estimate (`exp3_itsnds_*.pt`). `--objective krause` gives an earlier version on the spatial MI of Krause et al. (`exp3_mi_*.pt`) | Appendix F |
| `SYNTHETIC/SEIR/diag_structure_vs_frobenius.py` | diagnostic: splits each estimator's error into raw, correlation-matrix and off-diagonal parts, to explain why lower Frobenius error need not give better placements | not in the paper |
| `EPIDEMIC/robustness_real.py` | E2 repeated with five seed counties and three horizons on all six county networks (`outputs_table/robustness_real.json`, about five minutes) | E2, appendix |
| `SYNTHETIC/LV/lv_holdout.py` | Lotka-Volterra sensors rescored on 10,000 fresh trajectories (`outputs_lv/paper/lv_holdout.json`) | E3, appendix |
| `EPIDEMIC/flux_strength.py` | daily outflow over population and graph density of the six real networks (`outputs_table/flux_strength.json`) | E2, appendix |
| `LAKES/heldout/between_year_share.py` | share of a window's anomaly variance explained by the per-year means (`results/between_year_share.json`) | E4, appendix |
| `SYNTHETIC/LV/lv_placement_paper.py` | Greedy-CMI on the Lotka-Volterra metapopulation | E3, appendix |
| `SYNTHETIC/LV/` (other files) | Lotka-Volterra simulator and its G-NCovE (appendix tables) | E3, appendix |
| `LAKES/heldout/make_heldout_split.py` | held-out-years split (every third year from 1983) | E4, appendix |
| `LAKES/heldout/lake_heldout_eval.py` | held-out covariance errors and sensor placement | E4, appendix |
| `LAKES/heldout/lake_heldout_figs.py` | held-out placement figure | appendix |
| `LAKES/lake_paper.py` | same-record comparison quoted in the appendix | appendix |
| `LAKES/` (other files) | LakeBeD-US preprocessing and lake G-NCovE training | E4, appendix |
| `code/metapop_map.py` | the metapopulation map of five Iowa counties (needs `shapely`) | Figure 1 |
| `placement_table.py` | Table 1, every placement result, from the JSON files the scripts above save | E1 to E4 |
| `validation_cle.py` | the Krause baseline of Table 1, and the out-of-model check on independent CLE trajectories (Table 2, CLE columns, and the full appendix table) | E2 |
| `EPIDEMIC/agent_based.py` | the agent-based out-of-model check: every person has a home and a work county and commutes daily (Table 2, Agents columns, and the full appendix table; `outputs_table/agent_based.json`, GPU recommended, about a minute) | E2, appendix |
| `EPIDEMIC/covid_cases.py` | placements tested on reported COVID-19 cases (`outputs_table/covid_cases.json`). Needs the JHU CSSE county file, which is not included: download `time_series_covid19_confirmed_US.csv` from github.com/CSSEGISandData/COVID-19 (folder csse_covid_19_data/csse_covid_19_time_series) and pass it with `--data` | E5, appendix |
| `swap_check.py` | single-swap check of the Greedy-CMI sets at B = 8 (`outputs_table/swap_check.json`) | Section 6, appendix |
| `convex_baseline.py` | the convex relaxation of Joshi and Boyd adapted to ITSNDS, rounded to B sensors (`outputs_table/convex_baseline.json`) | Section 6, appendix |
| `synthetic_instances.py` | E1 repeated on 10 random synthetic networks at three horizons (appendix table) | E1, appendix |
| `theory_gamma.py` | the eigenvalue bound of Theorem 6.2 and Greedy-CMI against the exhaustive optimum (appendix table) | Section 6, appendix |
| `runtime.py` | wall-clock time of the Lyapunov ODE and of Greedy-CMI quoted in the complexity paragraph (`outputs_table/runtime.json`, machine-dependent) | Section 5 |
| `theory_eps.py` | the relative spectral error eps of Section 6.3 for the Lyapunov covariance against 10,000 CLE trajectories and for the 50-day lake samples (`outputs_table/theory_eps.json`) | Section 6 |
| `rebuttal_baselines.py` | Table 12, CLE check: sensors chosen from simulated trajectories, by Greedy-CMI on the sample covariance of M CLE trajectories and by the GreedyMI algorithm of Mishra et al. (plug-in entropy on discretized states), scored like Table 2 (`outputs_table/rebuttal_baselines.json`, GPU) | Appendix L |
| `agent_baselines.py` | Table 12, agent-based check: the sensor sets of `rebuttal_baselines.json` scored on the agent simulation of Table 11, and the same two algorithms run on agent simulations (`outputs_table/agent_baselines.json`, GPU, under a minute). `--summary` prints the averages that Appendix L quotes | Appendix L |
| `rebuttal_baselines_summary.py` | the averages that Appendix L and E2 quote, from `rebuttal_baselines.json` | Appendix L |
| `rebuttal_runtime.py` | Table 15: end-to-end time of the Lyapunov ODE (dense and sparse Jacobian) and Greedy-CMI for K = 50 to 2000, and of 1,000 CLE trajectories on a GPU (`outputs_table/rebuttal_runtime.json`, machine-dependent) | Appendix Q |
| `rebuttal_uncertainty.py` | Table 16: unknown seed county and infection rate, with Greedy-CMI on the mixture covariance of the law of total covariance (`outputs_table/rebuttal_uncertainty.json`, GPU) | Appendix R |
| `rebuttal_horizons.py` | Table 17: sets chosen at t* = 30 and read at t = 20 to 40, and the multi-horizon greedy (`outputs_table/rebuttal_horizons.json`, GPU) | Appendix S |
| `rebuttal_n3n5_summary.py` | the numbers that Appendices R and S quote, from `rebuttal_uncertainty.json` and `rebuttal_horizons.json` | Appendices R and S |
| `rebuttal_tables.py` | Tables 12, 15, 16 and 17 as LaTeX, from the four `rebuttal_*.json` files and `agent_baselines.json` | Appendices L, Q, R and S |
| `fig_systems.py` | Figure 3, from the placement JSON files of E2 (Texas, Facebook), E3 and E4 (`outputs_fig/fig_systems.pdf`) | E2 to E4 |
| `figstyle.py` | shared figure style | all |
| `data/` | county-level mobility matrices, and Iowa county shapes with 2019 populations (U.S. Census Bureau) | E2, Figure 1 |

The `rebuttal_*.py` scripts hold the experiments added for the camera-ready version (Appendices L, Q, R and S).

## Included outputs

- `SYNTHETIC/SEIR/output_ncov/results/*.pt` are the evaluation results behind the
  covariance-estimator figures of Appendix F, so `ncov_eval.py` can redraw them without retraining.
- `SYNTHETIC/SEIR/output_ncov/covariances/*.npy` are the Lyapunov and high-sample CLE reference
  covariances for K = 10 to 50.
- `SYNTHETIC/SEIR/output_ncov/models/` holds the trained G-NCovE checkpoints for K = 30 (the
  downstream-MI experiment) and K = 50 (the real networks). The K = 10, 20 and 40 checkpoints
  are left out to keep the archive small. `ncov.py` retrains them.
- `LAKES/output_lakes/data/processed_lakes.npz` is the processed daily lake panel, and
  `make_heldout_split.py` builds the held-out-years split from it in seconds. `LAKES/heldout/out/models/`
  holds the lake G-NCovE trained on the training years only, so `lake_heldout_eval.py`
  reproduces the E4 numbers without the raw data.
- The same-record lake model used by `lake_paper.py` is not included. Retrain it with
  `python ncov_lakes.py --data output_lakes/data/processed_lakes.npz --epochs 1500
  --train-instances 3000 --val-instances 500 --m-small 100 --m-large 1000` from `LAKES/`.
- `SYNTHETIC/SEIR/outputs/placement.json`, `EPIDEMIC/outputs_real/placement_*.json` and
  `SYNTHETIC/LV/outputs_lv/paper/lv_placement.json` are the placement sweeps behind the appendix
  summary table, so `placement_table.py` runs without rerunning them.
- `outputs_table/rebuttal_*.json` are the runs behind Tables 12, 15, 16 and 17, so
  `rebuttal_tables.py` and the two summary scripts run without a GPU.
- The cached training and validation tensors are not included. The training scripts simulate
  and cache them on first run.

## Running

```
python SYNTHETIC/SEIR/synthetic.py          # E1, from this folder, writes SYNTHETIC/SEIR/outputs/
python EPIDEMIC/run_real_all.py             # E2, from this folder
cd SYNTHETIC/SEIR
python ncov_eval.py                         # covariance-estimator figures of Appendix F, from the cached results
python ncov.py                              # retrain G-NCovE for every K without a checkpoint, and print the Appendix F table
python ncov_eval.py --force                 # recompute the figures from the checkpoints
cd ../LV
python lv_placement_paper.py                # E3 placement
cd ../../LAKES/heldout
python make_heldout_split.py                # builds data/, the held-out-years split
python ../ncov_lakes.py --data data/train_lakes.npz --out-dir out --epochs 1500 \
  --train-instances 3000 --val-instances 500 --m-small 100 --m-large 1000 \
  --batch-size 64 --seed 7                  # optional: retrains the shipped model (GPU)
python lake_heldout_eval.py                 # E4 numbers, results/heldout_results.json
python lake_heldout_figs.py                 # appendix figure
python between_year_share.py                # the 90% between-year share quoted in E4
cd ../..
python placement_table.py                   # Table 1, after all of the above
python EPIDEMIC/flux_strength.py            # flux strength of the real networks quoted in E2
python theory_gamma.py --tex                # Section 6 appendix table, from the shipped json
python validation_cle.py --tex              # out-of-model appendix table, from the shipped json
python synthetic_instances.py               # robustness appendix table (about two minutes, --tex to rebuild only the table)
python validation_cle.py                    # recompute it and the Krause baseline (GPU recommended)
python theory_gamma.py                      # recompute it (needs LAKES/heldout/data from make_heldout_split.py)
python theory_eps.py                        # spectral errors quoted in Section 6.3 (GPU recommended, same data)
python runtime.py                           # timings quoted in Section 5 (machine-dependent)
python EPIDEMIC/agent_based.py              # agent-based check (--tex rebuilds the tables from the shipped json)
python swap_check.py                        # single-swap check at B = 8
python convex_baseline.py                   # convex-relaxation baseline
python EPIDEMIC/covid_cases.py --data <path to time_series_covid19_confirmed_US.csv>   # E5
python rebuttal_tables.py                   # Tables 12, 15, 16 and 17 from the shipped json, into outputs_table/
python rebuttal_baselines_summary.py        # numbers quoted in Appendix L, from the shipped json
python rebuttal_n3n5_summary.py             # numbers quoted in Appendices R and S, from the shipped json
python agent_baselines.py --summary         # numbers quoted in Appendix L for the agents, from the shipped json
python rebuttal_baselines.py                # recompute Table 12, CLE check (GPU)
python agent_baselines.py                   # recompute Table 12, agent-based check (GPU, after rebuttal_baselines.py)
python rebuttal_uncertainty.py              # recompute Table 16 (GPU)
python rebuttal_horizons.py                 # recompute Table 17 (GPU)
python rebuttal_runtime.py                  # recompute Table 15 (machine-dependent, set OMP_NUM_THREADS)
```

On some Windows setups PyTorch and NumPy load two OpenMP runtimes, and the scripts that import both
need `KMP_DUPLICATE_LIB_OK=TRUE`. `EPIDEMIC/real.py` downloads the county population estimates of
the U.S. Census Bureau once, into `data/co-est2019-alldata.csv`, and reads them from there
afterwards. `ncov_eval.py --force` needs a checkpoint for every K it evaluates, so run `ncov.py`
first or restrict it with `--K 30 50`.

## Reproducibility

The Lyapunov covariances, the greedy selections and every number computed from the shipped files
are deterministic. Results that depend on simulation on a GPU (the CLE and agent-based
trajectories, and G-NCovE training) reproduce up to simulation noise: random streams and
floating-point reductions differ across GPU models and library versions, so a rerun can differ
from the shipped JSON files and the paper in the last reported digits (between two of our
agent-based runs, by 0.007 on average and at most 0.04 in the share of Var(Z) left unexplained). Running times depend on the machine.

## Data

- `data/*_fred_mobility.csv`: county-to-county commuting flows of 2019 from the LEHD
  Origin-Destination Employment Statistics (LODES) of the U.S. Census Bureau, as used by the
  FRED epidemic simulator (Grefenstette et al., BMC Public Health 13:940, 2013). Public U.S.
  government data.
- `data/*_facebook_mobility.csv`: the Facebook Social Connectedness Index (Bailey et al.,
  Journal of Economic Perspectives 32(3):259-280, 2018), used as a proxy for mobility. Meta's
  Data for Good releases it on the Humanitarian Data Exchange under CC0.
- County populations: the 2010 to 2019 county population estimates of the U.S. Census Bureau
  (`co-est2019-alldata.csv`, downloaded on first run, see above).
- `LAKES/output_lakes/data/processed_lakes.npz` and `lake_metadata.csv` are derived from
  LakeBeD-US (McAfee et al., Earth System Science Data 17(7):3141-3165, 2025), Computer Science
  Edition (`hf download eco-kgml/LakeBeD-US-CSE`), which is licensed under CC BY 4.0. We
  processed it with `LAKES/make_lake_csv_from_lakebed.py` and `LAKES/prep_lake_temperatures.py`.
- Reported COVID-19 cases (E5): the JHU CSSE county time series, not included (see above).

## Citation

```bibtex
@inproceedings{itsnds2027,
  title     = {Fast Information-Theoretic Surveillance in Continuous Network Dynamical Systems},
  author    = {Neagu, Rares-Mihail and Adhikari, Bijaya},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The paper,
`itsnds_full_version.pdf`, is licensed under CC BY 4.0. The data files keep the licenses of
their sources, listed above.
