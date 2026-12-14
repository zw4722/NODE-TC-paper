"""Overall survival by phenotype after the 36-month landmark (Fig. 4d,e).

Patients alive and in follow-up 36 months after surgery; Kaplan-Meier curves, log-rank test, and Cox models of
phenotype (SPR as reference) without and with age, sex and AJCC stage, with the proportional-hazards test.
Writes to results/crc/survival/: crc_landmark_survival.json, km_os_landmark36.csv, km_at_risk_landmark36.csv.
Usage: python experiments/colorectal_cancer/survival.py
"""
import json

import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

from common import PHENOTYPE_ORDER, SURVIVAL, clinical_design, labels, landmark_cohort

lm = landmark_cohort()
sizes = {k: int(v) for k, v in labels().phenotype.value_counts().items()}
km_rows, risk_rows = [], []
res = dict(n=int(len(lm)), deaths=int(lm.death.sum()), cluster_sizes_full=sizes, by_group={}, km_survival_24m={})
res["median_followup_months"] = float(lm.survival_time.median())
res["median_followup_months_reverse_km"] = float(KaplanMeierFitter().fit(lm.survival_time, 1 - lm.death).median_survival_time_)
for a in PHENOTYPE_ORDER:
    g = lm[lm.phenotype == a]
    km = KaplanMeierFitter().fit(g.survival_time, g.death)
    sf, ci = km.survival_function_, km.confidence_interval_
    km_rows += [dict(phenotype=a, time=float(t), surv=float(s), lo=float(lo), hi=float(hi))
                for t, s, lo, hi in zip(sf.index, sf.iloc[:, 0], ci.iloc[:, 0], ci.iloc[:, 1])]
    risk_rows += [dict(phenotype=a, time=t, at_risk=int((g.survival_time >= t).sum())) for t in (0, 24, 48, 72, 96)]
    res["by_group"][a] = dict(n=int(len(g)), deaths=int(g.death.sum()))
    res["km_survival_24m"][a] = round(float(km.survival_function_at_times(24.0).iloc[0]), 3)
lr = multivariate_logrank_test(lm.survival_time, lm.phenotype, lm.death)
res["logrank_chi2"], res["logrank_p"] = round(float(lr.test_statistic), 1), float(lr.p_value)


def cox(adjust):
    X = pd.get_dummies(pd.Categorical(lm.phenotype, categories=PHENOTYPE_ORDER), prefix="ph", drop_first=True)
    X = X.astype(float)
    X.index = lm.index
    data = pd.concat([X] + ([clinical_design(lm)] if adjust else []) + [lm[["survival_time", "death"]]], axis=1)
    cph = CoxPHFitter().fit(data, duration_col="survival_time", event_col="death")
    s = cph.summary
    hr = {a: [float(s.loc[f"ph_{a}", c]) for c in ("exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p")]
          for a in PHENOTYPE_ORDER[1:]}
    ph = proportional_hazard_test(cph, data, time_transform="rank").summary
    return hr, {a: float(ph.loc[f"ph_{a}", "p"]) for a in PHENOTYPE_ORDER[1:]}


res["hr_unadjusted"], _ = cox(False)
res["hr_adjusted_age_sex_ajcc"], res["ph_test_p_adjusted"] = cox(True)
SURVIVAL.mkdir(parents=True, exist_ok=True)
pd.DataFrame(km_rows).to_csv(SURVIVAL / "km_os_landmark36.csv", index=False)
pd.DataFrame(risk_rows).to_csv(SURVIVAL / "km_at_risk_landmark36.csv", index=False)
(SURVIVAL / "crc_landmark_survival.json").write_text(json.dumps({"landmark36": res}, indent=1))
print(json.dumps(res, indent=1))
