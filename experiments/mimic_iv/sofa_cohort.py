"""SOFA comparison cohort: modeling-cohort patients with a baseline SOFA score who are alive at the t0 + 48 h landmark.

Writes results/mimic_iv/sofa/analysis_cohort.csv (patient level) with the landmark endpoint (death after the landmark
and by day 28, follow-up 0-26 days), age, sex and baseline SOFA.
Usage: python experiments/mimic_iv/sofa_cohort.py
"""
import pandas as pd

from common import BASELINE_SOFA, COHORT, SOFA, landmark

SOFA.mkdir(parents=True, exist_ok=True)
cohort = pd.read_parquet(COHORT).sort_values("subject_id")
base = pd.read_csv(BASELINE_SOFA, usecols=["subject_id", "baseline_sofa_worst24h"])
d = cohort.merge(base, on="subject_id", how="inner")
d = landmark(d[d.baseline_sofa_worst24h.notna()])
d["male"] = d.gender.astype(str).str.upper().eq("M").astype(int)
cols = ["subject_id", "hadm_id", "stay_id", "t0", "anchor_age", "gender", "male", "baseline_sofa_worst24h",
        "death_28d", "days_to_death", "event", "duration"]
d[cols].to_csv(SOFA / "analysis_cohort.csv", index=False)
print({"n": len(d), "deaths": int(d.event.sum())})
