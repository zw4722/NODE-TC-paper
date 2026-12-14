# Colorectal cancer analysis

Postoperative trajectory phenotypes after curative resection of colorectal cancer (Results, Fig. 4, Extended Data
Figs 2, 5 and 6, Supplementary Table S8).

## Data

The cohort comes from Yunnan Cancer Hospital (ethics approval KYLX2024-168). The data are not public; requests go to
the corresponding authors as described in the Data availability statement. The scripts expect two tables under
`data/crc/raw/` (or `$NODE_TC_DATA/crc/raw/`):

| File | One row per | Columns |
|---|---|---|
| `long_combine.csv` | laboratory result | `住院号` (hospital number), `测量日期` (measurement date), `var_name`, `value` |
| `surv_all.csv` | patient | `住院号`, `手术日期` (date of surgery), `Age`, `Sex`, `AJCC_8th_ed_Stage`, `Death`, `Survival_Time` (months from surgery) |

Column and variable names are those of the hospital records. The 14 model variables and their English names:

| `var_name` | Variable | Unit |
|---|---|---|
| CEA | Carcinoembryonic antigen | ng/mL |
| CA242 | Carbohydrate antigen 242 | U/mL |
| CA125 | Cancer antigen 125 | U/mL |
| 血清白蛋白 | Serum albumin | g/L |
| 总蛋白 | Total protein | g/L |
| 白球比 | Albumin/globulin ratio | |
| 胆碱酯酶 | Cholinesterase | U/L |
| 红细胞平均体积 | Mean corpuscular volume | fL |
| 中性粒细胞绝对值 | Absolute neutrophil count | 10^9/L |
| 前白蛋白 | Prealbumin | mg/L |
| 红细胞 | Red blood cell count | 10^12/L |
| 乳酸脱氢酶 | Lactate dehydrogenase | U/L |
| 尿素 | Urea | mmol/L |
| 平均血小板体积 | Mean platelet volume | fL |

The same list, in model input order, is in `configs/crc_variables.json`.

## Model input

`prepare_data.py` removes values above physiological or assay ceilings and moves every measurement of the year before
surgery to the day of surgery, so that t = 0 holds one pre-operative value per variable. The observation window is
0–3 years after surgery; patients need at least two observation days. 3,314 patients.

## NODE-TC fits

`run_clustering.py`: latent dimension 14, MLP encoder of the first observation, two hidden layers of 64 units,
temperature 10 → 1, 50 epochs, batch size 64, learning rate 1e-3, L1 penalty 1e-3, seed 1; values are standardised
with the cohort mean and standard deviation. K = 2–6 are fitted; the curves cross at K* = 3.14 and K = 3 is reported:
stable postoperative recovery (SPR, 2,069), gradual marker rise (GMR, 1,096) and early rebound with nutritional
decline (ERN, 149), in order of rising crude mortality.

## Running

```bash
bash experiments/colorectal_cancer/run_colorectal_cancer.sh
```

| Step | Script | Output (`results/crc/`) | Paper |
|---|---|---|---|
| Model input | `prepare_data.py` | `data/crc/`, `data_cleaning.json` | Methods |
| K scan | `run_clustering.py`, `kscan_summary.py`, `cohort_description.py` | `kscan/`, `cohort_description.json` | Fig. 4a, ED Fig. 2 |
| Phenotypes | `phenotypes.py` | `phenotypes/` | Fig. 4b, ED Fig. 5 |
| Vector fields | `vector_fields.py` | `vector_fields/` | Fig. 4c, ED Fig. 6 |
| Survival after the 36-month landmark | `survival.py` | `survival/` | Fig. 4d,e |
| Baseline methods | `baseline_inputs.py`, `baselines.R`, `baselines.py`, `compare_methods.py` | `baselines/` | Fig. 4f, Table S8 |

Landmark analysis: 2,751 patients alive and followed beyond 36 months, 362 deaths. Hazard ratios are adjusted for
age, sex and AJCC stage. The method comparison uses the 24-month AUC after the landmark of a Cox model with the
clinical covariates and each method's clusters (1,000 bootstrap resamples, Holm adjustment across methods).
`baselines.R` (MFPCA-GMM and GBMTM) takes about 1.5 h; the other steps take minutes.
