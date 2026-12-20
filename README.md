# Randomized recommendations audit the behavioural simulator behind an AI social planner

Analysis code, figure source data, and replication-level outputs for auditing the behavioural simulator of McKee et al. (2023) using randomized tie recommendations.

## Repository layout

- `code/` — analysis, randomization-test, simulation, structural maximum-likelihood, figure, and table scripts (Python 3).
- `source_data/` — panel-level CSV source data (`Fig1a_acceptance.csv` through `SuppFig3_trajectories.csv`) and `estimates_table.csv`.
- `results/` — derived empirical summaries (`empirical_results.json`, `results.json`, `acceptance_random_rec.csv`, `encouragement_cells.csv`), the derived transition-level analysis panel (`panel.csv`), structural MLE outputs (`struct_fits_human.csv`, `struct_checks.csv`), and replication-level simulation outputs (`sim_map.csv`, `sim_grid2d.csv`, `sim_coverage.csv`, `sim_nullsize.csv`, `sim_mle_recovery.csv`, `sim_policy.csv`, `sim_policy_traj.json`).

## Environment

Tested with Python 3.11 (`numpy`, `scipy`, `pandas`, `matplotlib`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction

### 1. Regenerate all figures and Supplementary Tables from stored outputs (seconds)

No external data download is required:

```bash
python code/figs.py results figures
python code/build_tables.py results tables
```

This writes `Fig1`–`Fig4` and `SuppFig1`–`SuppFig3` (PDF and 300-dpi PNG) plus panel source-data CSVs to `figures/`, and `si_tables.tex` (Supplementary Tables 1–15) plus `estimates_table.csv` to `tables/`.

### 2. Full reproduction from the public OSF dataset

Download the six experimental CSV files (`baseline_`, `evaluation_`, and `validation_` `{cooperation,graph_struct}_data.csv`) from the public OSF repository of McKee et al. (2023) at [https://osf.io/8ahkg/](https://osf.io/8ahkg/) into a local directory `osf/`, then run:

```bash
# Re-run empirical analyses, post-processing, figures, and tables using stored simulation & MLE files (~30 min on a laptop)
python code/run_all.py --osf osf --out results --from-stored

# Smoke test of all pipeline stages with small replication counts (minutes; numbers are not those of the paper)
python code/run_all.py --osf osf --out smoke --quick

# Full end-to-end reproduction including all simulations and 64-node MLE bootstraps (~2.5 core-days)
python code/run_all.py --osf osf --out full_results
```

Every simulated replication uses `numpy.random.default_rng(seed)` with its integer seed recorded in the `seed` column of `results/sim_*.csv`.

## Script inventory (`code/`)

| Script | Role |
|---|---|
| `run_all.py` | Single CLI entry point orchestrating all stages (`--osf`, `--out`, `--nproc`, `--quick`, `--from-stored`) |
| `kappa_pipeline.py` | OSF data loading, panel construction, empirical propensities, rank-revealing SVD 2SLS, OLS, control-function logit |
| `crt.py` | Joint-redraw conditional randomization test, sequential per-round Fisher and martingale score tests, Holm adjustment |
| `run_empirical.py` | Empirical estimation, group bootstraps, balance tests, attrition checks/bounds, placebos, CRTs |
| `worlds.py` | Published (`pub`) and refit (`refit`) simulator parameterizations and 8-cell empirical uptake rates |
| `sim_pilot.py` | 16-node, 15-round network Prisoner's Dilemma simulator and planner rules (including ablations and exploratory planners) |
| `kappa_sim.py` | Logged multi-group simulated experiments and feasible average marginal effects |
| `run_sim.py` | Simulation studies (`map`, `grid2d`, `coverage`, `nullsize`, `mlerec`, `policy`) |
| `run_struct.py` | Random-intercept maximum likelihood (Gauss–Hermite quadrature) and group bootstraps |
| `analyze.py` | Indirect-inference inversion, joint Mahalanobis tests, 2D grid, coverage, LOCO validation, planner contrasts |
| `figs.py` | Generates Figs. 1–4, Supplementary Figs. 1–3, and panel source-data CSVs |
| `build_tables.py` | Generates Supplementary Tables 1–15 (`si_tables.tex`) and `estimates_table.csv` |

## Figure panel to script and data map

| Panel | Function (`code/figs.py`) | Inputs (`results/`) | Source data (`source_data/`) |
|---|---|---|---|
| Fig. 1a | `fig1` | `acceptance_random_rec.csv` | `Fig1a_acceptance.csv` |
| Fig. 1b | `fig1` | `empirical_results.json` | `Fig1b_balance.csv` |
| Fig. 1c | `fig1` | `empirical_results.json` | `Fig1c_itt_crt.csv` |
| Fig. 1d | `fig1` | `results.json` (`sim_nullsize.csv`) | `Fig1d_null_size.csv` |
| Fig. 2a,b | `fig2` | `empirical_results.json` | `Fig2ab_effects.csv` |
| Fig. 2c | `fig2` | `empirical_results.json` | `Fig2c_unrestricted.csv` |
| Fig. 2d | `fig2` | `empirical_results.json` | `Fig2d_history.csv` |
| Fig. 2e | `fig2` | `empirical_results.json` | `Fig2e_endpoint.csv` |
| Fig. 3a–c | `fig3` | `sim_map.csv`, `results.json` | `Fig3abc_simulated_moments.csv` |
| Fig. 3d | `fig3` | `results.json` | `Fig3d_joint_tests.csv` |
| Fig. 3e | `fig3` | `results.json` (`sim_grid2d.csv`) | `Fig3e_grid2d_published.csv`, `Fig3e_grid2d_refit.csv` |
| Fig. 3f | `fig3` | `results.json` | `Fig3f_kappa_sets.csv` |
| Fig. 4a | `fig4` | `sim_policy.csv`, `empirical_results.json` | `Fig4a_mae_profile.csv` |
| Fig. 4b | `fig4` | `results.json` | `Fig4b_loco.csv` |
| Fig. 4c | `fig4` | `sim_policy.csv`, `results.json` | `Fig4c_group_outcomes.csv` |
| Fig. 4d,e | `fig4` | `sim_policy.csv` | `Fig4de_enc_minus_exclusion.csv` |
| Fig. 4f | `fig4` | `results.json` | `Fig4f_admissible_set.csv` |
| Supp. Fig. 1 | `sfig1` | `sim_map.csv`, `sim_coverage.csv` | `SuppFig1ab_recovery.csv`, `SuppFig1c_coverage.csv` |
| Supp. Fig. 2 | `sfig2` | `sim_mle_recovery.csv`, `struct_fits_human.csv`, `struct_checks.csv` | `SuppFig2a_mle_recovery.csv`, `SuppFig2c_quadrature.csv` |
| Supp. Fig. 3 | `sfig3` | `sim_policy_traj.json`, `panel.csv` | `SuppFig3_trajectories.csv` |

## Third-party data and attribution

Raw experimental data are not redistributed here and are publicly available from McKee et al. (2023), *Scaffolding cooperation in human groups with deep reinforcement learning*, *Nature Human Behaviour* **7**, 1787–1796, at [https://osf.io/8ahkg/](https://osf.io/8ahkg/) (Copyright 2022 DeepMind Technologies Limited; datasets licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

Derived analytical files in `results/` (`panel.csv`, `acceptance_random_rec.csv`, `encouragement_cells.csv`) and corresponding empirical summaries are adapted from `osf.io/8ahkg` under CC BY 4.0 (modifications: transition-level panel construction with anonymized integer indices, resolution of 45 inconsistent edge-type records in favour of node files, empirical propensity estimation, recentred instrument computation, and dropout-exposure indicators).

## License

Original analysis and simulation code in `code/` is released under the MIT License (see `LICENSE`). Derived data files adapted from McKee et al. (2023) remain under CC BY 4.0.
