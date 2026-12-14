#!/bin/bash
# MIMIC-IV analyses in order (from the repository root). Requires credentialed access to MIMIC-IV v3.1 and a checkout
# of the MIT-LCP mimic-code repository; R with lcmm, data.table, funData and MFPCA for the R steps.
#   MIMIC_ROOT=/path/to/mimic-iv-3.1 MIMIC_CODE=/path/to/mimic-code bash experiments/mimic_iv/run_mimic_iv.sh
set -euo pipefail
: "${MIMIC_ROOT:?set MIMIC_ROOT}" "${MIMIC_CODE:?set MIMIC_CODE}"
PY=${PY:-python}
E=experiments/mimic_iv
R=${NODE_TC_RESULTS:-results}/mimic_iv

# cohort, trajectories and modeling cohort (Supplementary Tables S3, S4)
$PY $E/build_cohort.py --mimic-root "$MIMIC_ROOT"
$PY $E/refine_cohort.py --mimic-root "$MIMIC_ROOT"
$PY $E/extract_trajectories.py --mimic-root "$MIMIC_ROOT"
$PY $E/prepare_modeling.py
$PY $E/official_sofa.py --mimic-root "$MIMIC_ROOT" --mimic-code "$MIMIC_CODE"
$PY $E/charlson_flags.py --mimic-root "$MIMIC_ROOT" --mimic-code "$MIMIC_CODE"

# NODE-TC, K = 2-10 (Fig. 3a, Extended Data Fig. 2); K = 4 is the reported fit
for k in 2 3 4 5 6 7 8 9 10; do
  $PY $E/run_clustering.py --num-clusters $k --output-dir $R/kscan/k$k
  $PY $E/compute_fit_bic.py --fit-dir $R/kscan/k$k
done
$PY $E/kscan_summary.py

# phenotypes and outcomes (Fig. 3b-d, Extended Data Figs 3 and 4, Supplementary Note 2)
$PY $E/phenotypes.py
$PY $E/sofa_cohort.py               # baseline SOFA of the cohort, used by outcomes.py
$PY $E/outcomes.py
$PY $E/supplementary_note2.py
$PY $E/vector_fields.py select
$PY $E/vector_fields.py grids

# comparison with SOFA (Fig. 3f,g)
$PY $E/sofa_trajectories.py
Rscript $E/fit_sofa_lcmm.R
$PY $E/crossfit.py
$PY $E/crossfit_comparison.py

# baseline clusterings (Fig. 3e, Supplementary Table S5)
$PY $E/summary_feature_baselines.py
$PY $E/dtw_baseline.py
$PY $E/mfpca_input.py
Rscript $E/mfpca_scores.R --long_path $R/baselines/mfpca/longitudinal.csv --out_dir $R/baselines/mfpca
$PY $E/mfpca_clusters.py
$PY $E/evaluate_baselines.py

$PY $E/figure_sources.py
