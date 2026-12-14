# MIMIC-IV analysis

Phenotypes of early ICU trajectories in patients with suspected infection (Results, Fig. 3, Extended Data Figs 2–4,
Supplementary Note 2, Supplementary Tables S3–S5).

## Data access

MIMIC-IV v3.1 is available on PhysioNet to credentialed users who have signed the data use agreement
(https://physionet.org/content/mimiciv/3.1/). The SOFA scores use the DuckDB concepts of the MIT-LCP mimic-code
repository (https://github.com/MIT-LCP/mimic-code). No MIMIC-IV data are included here.

## Cohort and variables

- Adult first ICU stays with suspected infection (culture and antimicrobial pairing of mimic-code); t0 = time of the
  first suspected-infection event, within 24 h of ICU admission (`build_cohort.py`, `refine_cohort.py`).
- Hourly values of candidate vital signs and laboratory tests from t0 − 24 h to t0 + 48 h (`extract_trajectories.py`).
- Modeling cohort: at least 3 observed hours and 15 observed variables; the 24 variables observed in at least 70 % of
  patients are the model inputs (`prepare_modeling.py`, `configs/mimic_iv_variables.json`). 18,741 patients.
- The variable named `Lymphocytes` is itemid 51244, lymphocytes as a percentage of white blood cells.

## NODE-TC fits

`run_clustering.py`: latent dimension 24 with an identity decoder, temperature 10 → 1, 50 epochs, batch size 128,
learning rate 1e-3, seed 1. K = 2–10 are fitted; `kscan_summary.py` writes the K table and prints the K at which the
min–max normalised log-likelihood and smallest-cluster share cross (K* = 3.79, K = 4).

## Running

```bash
export MIMIC_ROOT=/path/to/mimic-iv-3.1 MIMIC_CODE=/path/to/mimic-code
bash experiments/mimic_iv/run_mimic_iv.sh
```

The script runs the steps in order; each step is a separate script and can be run alone. Patient-level derived tables
are written to `data/mimic_iv/` and fits and analysis outputs to `results/mimic_iv/` (override with `NODE_TC_DATA`
and `NODE_TC_RESULTS`).

| Step | Scripts | Output (`results/mimic_iv/`) | Paper |
|---|---|---|---|
| Cohort, trajectories, SOFA, comorbidities | `build_cohort.py` … `charlson_flags.py` | `data/mimic_iv/` | Tables S3, S4 |
| K scan | `run_clustering.py`, `compute_fit_bic.py`, `kscan_summary.py` | `kscan/` | Fig. 3a, ED Fig. 2 |
| Phenotypes | `phenotypes.py`, `outcomes.py`, `supplementary_note2.py` | `phenotypes/`, `outcomes.json` | Fig. 3b–d, ED Fig. 3, Note 2 |
| Vector fields | `vector_fields.py select`, `vector_fields.py grids` | `vector_fields/` | Fig. 3c, ED Fig. 4 |
| Comparison with SOFA | `sofa_cohort.py`, `sofa_trajectories.py`, `fit_sofa_lcmm.R`, `crossfit.py`, `crossfit_comparison.py` | `sofa/`, `crossfit/` | Fig. 3f,g |
| Baseline clusterings | `summary_feature_baselines.py`, `dtw_baseline.py`, `mfpca_input.py`, `mfpca_scores.R`, `mfpca_clusters.py`, `evaluate_baselines.py` | `baselines/` | Fig. 3e, Table S5 |
| Figure inputs | `figure_sources.py` | `figure_sources/` | Fig. 3e–g |

Phenotypes are named by falling 28-day mortality after the t0 + 48 h landmark: multisystem dysfunction (MSD),
cardiorespiratory stress-dominant (CRS), renal dysfunction-dominant (RD) and relatively preserved physiological
function (RPP).

## Outcome analyses

- Landmark t0 + 48 h: 17,861 patients alive, 3,099 deaths by day 28.
- Method comparison (`evaluate_baselines.py`): Cox and logistic models with age, sex and the cluster label in fivefold
  cross-validation; C-index and AUC on the pooled out-of-fold predictions, 1,000 paired bootstrap resamples.
- Comparison with SOFA (`crossfit_comparison.py`): NODE-TC refitted without each held-out fold (`crossfit.py`);
  2,487 patients with baseline SOFA, a last observed SOFA and an LCMM class (524 deaths).

