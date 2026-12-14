"""Long-format input of the MFPCA baseline: the 24 variables of every patient with observations (patient_id, time,
var_name, value). Usage: python experiments/mimic_iv/mfpca_input.py  -> results/mimic_iv/baselines/mfpca/longitudinal.csv
"""
import pandas as pd

from common import BASELINES, OBSERVATIONS, VARIABLES

out = BASELINES / "mfpca"
out.mkdir(parents=True, exist_ok=True)
obs = pd.read_parquet(OBSERVATIONS, columns=["subject_id", "t_hour", "var_name", "value"])
obs = obs[obs.var_name.isin(VARIABLES)].rename(columns={"subject_id": "patient_id", "t_hour": "time"})
obs.to_csv(out / "longitudinal.csv", index=False)
print(obs.patient_id.nunique(), "patients")
