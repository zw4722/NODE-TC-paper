#!/bin/bash
# NODE-TC on the 1,620 simulated datasets: one fit per dataset (train_nodetc.py), 8 workers on the GPU and 16 on CPU
# cores sharing one task table. The datasets must exist (experiments/simulation/make_data.py).
# Usage (from the repository root): bash experiments/simulation/run_nodetc.sh
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
PY=${PY:-python}
S=experiments/simulation
LOG=results/simulation/logs
mkdir -p $LOG
POOL="$S/run_pool.py --tasks data/simulation/tasks.csv --out_dir results/simulation/nodetc"
$PY $POOL --workers 8 --device cuda --threads 1 > $LOG/nodetc_gpu.log 2>&1 &
G=$!
$PY $POOL --workers 16 --device cpu --threads 2 > $LOG/nodetc_cpu.log 2>&1 &
C=$!
wait $G $C
echo "$(find results/simulation/nodetc -name result.json | wc -l) NODE-TC fits"
grep -h "ERROR\|TIMEOUT" $LOG/nodetc_gpu.log $LOG/nodetc_cpu.log | head -5
