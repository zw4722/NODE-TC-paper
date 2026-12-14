"""Supplementary Note 2 numbers for the MIMIC-IV K = 4 fit (phenotypes MSD, CRS, RD, RPP).
  characteristics : last value of each variable from t0 - 24 h up to t0, medians by phenotype; age, female sex,
                    ICU length of stay, positive culture; Charlson flags (charlson_flags.py)
  Cox             : 28-day death after the t0 + 48 h landmark, phenotype alone and + age + sex,
                    reference = RPP, penalizer 1e-5
Writes aggregate values only: results/mimic_iv/supplementary_note2.json.
Usage: python experiments/mimic_iv/supplementary_note2.py
"""
import json

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from common import CHARLSON, FIT, OBSERVATIONS, PHENOTYPE, PHENOTYPE_ORDER, RESULTS, fit_to_code

PARTS = {"k4": (FIT / "cluster_results.csv", {k: PHENOTYPE[v] for k, v in fit_to_code().items()}, PHENOTYPE_ORDER)}
cols = ["subject_id", "hadm_id", "stay_id", "cluster", "death_28d", "days_to_death", "gender", "anchor_age", "los",
        "positive_culture"]

obs = pd.read_parquet(OBSERVATIONS)
obs = obs[obs.t_hour <= 0].sort_values(["subject_id", "var_name", "t_hour"]).drop_duplicates(["subject_id", "var_name"], keep="last")
wide = obs.pivot(index="subject_id", columns="var_name", values="value")
CH = ["renal_disease", "congestive_heart_failure", "chronic_pulmonary_disease", "diabetes_without_cc", "diabetes_with_cc",
      "mild_liver_disease", "severe_liver_disease", "malignant_cancer", "metastatic_solid_tumor"]
char = pd.read_csv(CHARLSON, usecols=["subject_id", "hadm_id"] + CH)

out = {}
for key, (path, name, order) in PARTS.items():
    d = pd.read_csv(path, usecols=cols)
    d["ph"] = d.cluster.map(name)
    assert d.ph.notna().all() and d.subject_id.is_unique
    d = d.merge(char, on=["subject_id", "hadm_id"], how="left", validate="one_to_one")
    d = d.merge(wide, left_on="subject_id", right_index=True, how="left")
    d["female"] = d.gender.eq("F").astype(int)
    d["liver_any"] = d[["mild_liver_disease", "severe_liver_disease"]].fillna(0).max(axis=1)
    d["diabetes_any"] = d[["diabetes_without_cc", "diabetes_with_cc"]].fillna(0).max(axis=1)
    d["malignancy_any"] = d[["malignant_cancer", "metastatic_solid_tumor"]].fillna(0).max(axis=1)
    g = d.groupby("ph")
    res = {"n": g.size().reindex(order).to_dict(),
           "median_pre_t0": {v: g[v].median().reindex(order).round(3).to_dict() for v in wide.columns},
           "q1_pre_t0": {v: g[v].quantile(.25).reindex(order).round(3).to_dict() for v in wide.columns},
           "q3_pre_t0": {v: g[v].quantile(.75).reindex(order).round(3).to_dict() for v in wide.columns},
           "age_median": g.anchor_age.median().reindex(order).to_dict(),
           "female_pct": (100 * g.female.mean()).reindex(order).round(1).to_dict(),
           "los_median_days": g.los.median().reindex(order).round(2).to_dict(),
           "positive_culture_pct": (100 * g.positive_culture.mean()).reindex(order).round(1).to_dict(),
           "charlson_pct": {c: (100 * g[c].apply(lambda x: x.fillna(0).mean())).reindex(order).round(1).to_dict()
                            for c in CH + ["liver_any", "diabetes_any", "malignancy_any"]},
           "charlson_missing": int(d.renal_disease.isna().sum())}
    # landmark Cox
    days = pd.to_numeric(d.days_to_death, errors="coerce")
    x = d[days.isna() | days.gt(2)].copy(); days = pd.to_numeric(x.days_to_death, errors="coerce")
    x["event"] = (x.death_28d.eq(1) & days.gt(2)).astype(int)
    x["duration"] = np.where(x.event.eq(1), days - 2, 26.).clip(1 / 24, 26)
    x["male"] = x.gender.astype(str).str.upper().eq("M").astype(int)
    ref = order[-1]
    X = pd.get_dummies(pd.Categorical(x.ph, categories=[ref] + order[:-1]), prefix="ph", drop_first=True, dtype=float)
    X.index = x.index
    res["landmark_n"], res["landmark_deaths"] = len(x), int(x.event.sum())
    for label, extra in (("alone", []), ("age_sex", ["anchor_age", "male"])):
        Z = pd.concat([X, x[extra + ["duration", "event"]]], axis=1)
        s = CoxPHFitter(penalizer=1e-5).fit(Z, "duration", "event").summary
        res[f"hr_{label}"] = {a: [round(float(s.loc[f"ph_{a}", k]), 2) for k in
                                  ("exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%")] for a in order[:-1]}
    out[key] = res
(RESULTS / "supplementary_note2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for key, r in out.items():
    print(key, r["n"], "landmark", r["landmark_n"], r["landmark_deaths"])
    print("  hr alone", r["hr_alone"]); print("  hr age+sex", r["hr_age_sex"])
    for v in ["Lactate", "BUN", "Creatinine", "AST", "ALT"]:
        print("  ", v, r["median_pre_t0"][v])
    print("  age", r["age_median"], "female", r["female_pct"], "los", r["los_median_days"], "cult", r["positive_culture_pct"])
    for c, v in r["charlson_pct"].items():
        print("  ", c, v)
