#!/bin/bash
# Colorectal cancer analyses in order (from the repository root). The source tables go in data/crc/raw (see
# experiments/colorectal_cancer/common.py); R with MFPCA, funData, mclust and gbmt for the R step.
#   bash experiments/colorectal_cancer/run_colorectal_cancer.sh
set -euo pipefail
PY=${PY:-python}
E=experiments/colorectal_cancer
R=${NODE_TC_RESULTS:-results}/crc

# model input (cleaning of implausible values, pre-operative values at t = 0)
$PY $E/prepare_data.py

# NODE-TC, K = 2-6 (Fig. 4a, Extended Data Fig. 2); K = 3 is the reported fit
for k in 2 3 4 5 6; do
  $PY $E/run_clustering.py --num-clusters $k --output-dir $R/kscan/k$k
done
$PY $E/kscan_summary.py
$PY $E/cohort_description.py

# phenotypes: trajectories and baseline characteristics (Fig. 4b, Extended Data Fig. 5)
$PY $E/phenotypes.py
# vector fields: plane screen and the twelve selected planes (Fig. 4c, Extended Data Fig. 6)
$PY $E/vector_fields.py
# survival after the 36-month landmark (Fig. 4d,e)
$PY $E/survival.py

# baseline methods and the landmark comparison (Fig. 4f, Supplementary Table S8)
$PY $E/baseline_inputs.py
Rscript $E/baselines.R
$PY $E/baselines.py
$PY $E/compare_methods.py
