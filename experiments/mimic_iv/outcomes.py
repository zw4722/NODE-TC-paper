"""Landmark survival by phenotype for the MIMIC-IV K = 4 fit (Results, Fig. 3d).

Landmark t0 + 48 h: patients alive at 48 h; 28-day death; duration = days_to_death - 2, censored at 26 days.
Group sizes, deaths and the log-rank test by phenotype; Cox model with phenotype + baseline SOFA (worst value in the
24 h before t0) + age + male sex in the patients with a baseline SOFA score (penalizer 1e-5, reference = RPP).
Phenotypes: fit clusters named by falling 28-day landmark mortality (export/labels_meta.json).
Writes aggregate values only: results/mimic_iv/outcomes.json.
Usage: python experiments/mimic_iv/outcomes.py
"""
import json

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test

from common import FIT, PHENOTYPE, PHENOTYPE_ORDER as ORDER, RESULTS, SOFA, fit_to_code, landmark

d = pd.read_csv(FIT / "cluster_results.csv",
                usecols=["subject_id", "stay_id", "cluster", "death_28d", "days_to_death", "gender", "anchor_age"])
d["ph"] = d.cluster.map(fit_to_code()).map(PHENOTYPE)
assert d.ph.notna().all()
sofa = pd.read_csv(SOFA / "analysis_cohort.csv", usecols=["subject_id", "baseline_sofa_worst24h"])
d = landmark(d)
res = dict(n=len(d), deaths=int(d.event.sum()), groups={})
for ph in ORDER:
    g = d[d.ph == ph]
    res["groups"][ph] = dict(n=len(g), deaths=int(g.event.sum()), mort28=round(float(g.event.mean()), 4))
lr = multivariate_logrank_test(d.duration, d.ph, d.event)
res["logrank_chi2"], res["logrank_p"] = round(float(lr.test_statistic), 1), float(lr.p_value)

x = d.merge(sofa, on="subject_id", how="inner")
x = x[x.baseline_sofa_worst24h.notna()]
x["male"] = x.gender.astype(str).str.upper().eq("M").astype(int)
X = pd.get_dummies(pd.Categorical(x.ph, categories=["RPP", "MSD", "CRS", "RD"]), prefix="ph", drop_first=True, dtype=float)
X.index = x.index
X = pd.concat([X, x[["baseline_sofa_worst24h", "anchor_age", "male", "duration", "event"]]], axis=1).dropna()
fit = CoxPHFitter(penalizer=1e-5).fit(X, "duration", "event")
s = fit.summary
res["cox_n"], res["cox_deaths"], res["cox_c"] = len(X), int(X.event.sum()), round(fit.concordance_index_, 3)
res["hr_vs_RPP_adj_age_sex_sofa"] = {
    a: [round(float(s.loc[f"ph_{a}", k]), 2) for k in ("exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%")]
    + [float(s.loc[f"ph_{a}", "p"])] for a in ("MSD", "CRS", "RD")}
(RESULTS / "outcomes.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
