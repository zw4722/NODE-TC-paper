# Simulation study

The simulation study (Results, Table 1, Fig. 2, Extended Data Fig. 1, Supplementary Note 1) uses the
critical-transition scenario: a two-dimensional latent state follows the cusp normal form, driven by a slowly
accumulating risk load; it is mapped to D observed variables with individual offsets, measurement noise, irregular
visits and whole-visit missingness (`src/node_tc/simulate/tipping.py`).

## Design

1,000 individuals per dataset, observation window [0, 10], three static covariates. Factors:

| Factor | Levels |
|---|---|
| Planned visits per individual (incl. t = 0) | 2–3, 3–5, 4–8 |
| Probability that a planned visit is missing | 0.1, 0.3 |
| Noise SD (signal-SD units) | 0.1, 0.3, 0.5 |
| Number of variables D | 5, 10, 20 |
| Number of clusters K | 3, 4, 5 |

162 conditions × 10 seeds (1101–1110) = 1,620 datasets. NODE-TC and the six comparison methods (GBMTM, Grid-HMM,
PACE k-means, DTW k-means, PACE-GMM, HMM mixture) are given the true K and one start each.

## Steps

All commands run from the repository root.

```bash
python experiments/simulation/make_data.py --workers 16        # data/simulation/, tasks.csv
bash experiments/simulation/run_baselines.sh                    # results/simulation/labels/<method>/
bash experiments/simulation/run_nodetc.sh                       # results/simulation/nodetc/<task>/
python experiments/simulation/collect_results.py                # results/simulation/runs_long.csv
python experiments/simulation/summary_numbers.py                # results/simulation/summary_numbers.json
PYTHONPATH=src python experiments/simulation/example_trajectories.py   # Fig. 2a,b inputs
python figures/figure2.py
python figures/extended_data_1.py
```

`run_nodetc.sh` runs 8 workers on one GPU and 16 on CPU cores that share one task table; edit the worker counts for
other machines. `run_baselines.sh` needs R for the two PACE methods (packages listed in the README).

## One dataset

```bash
PYTHONPATH=src python experiments/simulation/simulate.py --data_dir data/example --obs_dim 10 --num_clusters 4 \
    --noise_std 0.1 --missing_rate 0.1 --num_time_interval 3 6 --time_max 10 --seed 1101 --no_timestamp
PYTHONPATH=src python experiments/simulation/train_nodetc.py --data_dir data/example/tipping/tipping_seed1101 \
    --task example --k 4 --zero_static --out_dir results/example
```

`observations.csv` has one row per visit (index: individual id; columns t, x0 … x{D−1}); `meta.csv` holds the true
cluster label and static covariates.

## Determinism

For a given seed the datasets are identical on re-running, and so are the labels of the comparison methods.
NODE-TC fits can differ slightly between a GPU and CPU cores, and between thread settings, because the order of
floating-point summation changes.
