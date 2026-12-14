#!/bin/bash
# NODE-TC demo: simulate one small dataset from the critical-transition scenario and fit NODE-TC.
# Run from the repository root with the environment activated (see README):  bash examples/run_demo.sh
# Expected: results/demo/demo/{result.json, labels.csv, history.csv}; ARI about 0.7-0.8.
# Run time: about 1 min on a laptop CPU.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONPATH=src

$PY experiments/simulation/simulate.py --data_dir data/demo --obs_dim 5 --static_dim 3 --num_patients 300 \
    --num_clusters 3 --noise_std 0.1 --missing_rate 0.1 --num_time_interval 3 6 --time_max 10 --seed 1101 --no_timestamp

# The paper used 100 epochs; 30 are enough for the demo.
$PY experiments/simulation/train_nodetc.py --data_dir data/demo/tipping/tipping_seed1101 --task demo --k 3 \
    --epochs 30 --latent_dim 5 --zero_static --out_dir results/demo --device cpu

cat results/demo/demo/result.json
