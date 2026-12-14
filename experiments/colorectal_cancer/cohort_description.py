"""Colorectal cancer cohort: patient flow, baseline characteristics, follow-up and events (Methods, Results).

Usage: python experiments/colorectal_cancer/cohort_description.py  -> results/crc/cohort_description.json
Run after the K = 3 fit, which defines the clustering cohort.
"""
import json

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from common import FIT, RESULTS, read_long, read_surv


def iqr(x):
    return [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))]


surv = read_surv()
w = read_long()
cr = pd.read_csv(FIT / "cluster_results.csv")
cr["patient_id"] = cr.patient_id.astype(str).str.strip()
d = cr.merge(surv, on="patient_id", how="left")
d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
s = d[d.survival_time > 0]
rec = pd.to_numeric(d.recurrence, errors="coerce")
out = {
    "patients_in_survival_table": int(surv.patient_id.nunique()),
    "patients_with_measurement_0_3y": int(w.patient_id.nunique()),
    "patients_with_2plus_days_0_3y": int((w.groupby("patient_id").t.nunique() >= 2).sum()),
    "clustered": len(cr),
    "age_median_q1_q3": iqr(d.Age.dropna()),
    "male_pct": float(100 * (d.Sex == "Male").mean()),
    "ajcc_pct": {k: float(v) for k, v in (d.AJCC_8th_ed_Stage.value_counts(normalize=True) * 100).items()},
    "ajcc_missing": int(d.AJCC_8th_ed_Stage.isna().sum()),
    "rectum_pct": float(100 * (d.Primary_site == "Rectum").mean()),
    "adjuvant_chemotherapy_pct": float(100 * (d.Adjuvant_chemotherapy == "Yes").mean()),
    "measurement_days_median_q1_q3": iqr(w[w.patient_id.isin(set(cr.patient_id))].groupby("patient_id").t.nunique()),
    "survival_cohort": len(s),
    "deaths": int(s.death.sum()),
    "median_followup_months_reverse_km": float(KaplanMeierFitter().fit(s.survival_time, 1 - s.death)
                                               .median_survival_time_),
    "recurrences": int(rec.sum()),
    "recurrence_pct": float(100 * rec.mean()),
}
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "cohort_description.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
