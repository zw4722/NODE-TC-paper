#!/bin/bash
# Six comparison methods of the simulation study (single start each) on all datasets of data/simulation/tasks.csv.
# The datasets must exist (experiments/simulation/make_data.py).
# Usage (from the repository root): bash experiments/simulation/run_baselines.sh
set -u
cd "$(dirname "$0")/../.."
S=experiments/simulation/baselines
OUT=results/simulation/labels
PY=${PY:-python}
LOG=results/simulation/logs
mkdir -p $LOG
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY $S/run_python_baselines.py --tasks data/simulation/tasks.csv --out $OUT --workers 16 > $LOG/python_baselines.log 2>&1 &
B1=$!
Rscript $S/run_pace_baselines.R data/simulation/tasks.csv $OUT 16 > $LOG/pace_baselines.log 2>&1 &
B2=$!
wait $B1 $B2
for m in gbmtm grid_hmm dtw_kmeans hmm_mixture pace_kmeans pace_gmm; do
  echo "$m: $(ls $OUT/$m 2>/dev/null | wc -l) label files"
done
