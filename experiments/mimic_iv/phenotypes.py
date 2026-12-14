"""Phenotype labels and Fig. 3b-d source data of the MIMIC-IV K = 4 fit (aggregate values only).

  labels        fit clusters -> colour codes 0, 3, 1, 2 by falling 28-day landmark mortality
                (phenotypes MSD, CRS, RD, RPP)                                     -> labels_meta.json
  b             6-h patient medians of the 24 variables, 10 % winsorised means by phenotype
                                                                                   -> trajectory_statistics.csv
  c             WBC-lactate vector field at the common reference state (vector_fields.py, 45 x 45 grid)
                                                                                   -> field_wbc_lactate.csv
  d             Kaplan-Meier curves after the t0 + 48 h landmark                    -> km_landmark48.csv, km.json
Usage: python experiments/mimic_iv/phenotypes.py  -> results/mimic_iv/phenotypes/
"""
import json

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from common import CODE_ORDER, FIT, OBSERVATIONS, PHENOTYPES, VARIABLES, landmark
from vector_fields import FieldContext

OUT = PHENOTYPES
OUT.mkdir(parents=True, exist_ok=True)

# labels: colour code by landmark mortality
lab = pd.read_csv(FIT / "cluster_results.csv", usecols=["subject_id", "cluster", "death_28d", "days_to_death"])
lm = landmark(lab)
rank = lm.groupby("cluster").event.mean().sort_values(ascending=False).index
slot = {int(c): CODE_ORDER[i] for i, c in enumerate(rank)}
lab["code"] = lab.cluster.map(slot)
lm["code"] = lm.cluster.map(slot)
meta = {"fit_cluster_to_code": {str(k): v for k, v in slot.items()},
        "full_n_by_code": {str(k): int(v) for k, v in lab.code.value_counts().items()},
        "landmark_n_by_code": {str(k): int(v) for k, v in lm.code.value_counts().items()},
        "landmark_mort28_by_code": {str(k): round(float(v), 4) for k, v in lm.groupby("code").event.mean().items()}}
(OUT / "labels_meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))

# b: trajectories
labels = lab[["subject_id", "code"]].rename(columns={"code": "cluster"})
labels["subject_id"] = labels.subject_id.astype(str)
n_group = labels.cluster.value_counts().to_dict()
obs = pd.read_parquet(OBSERVATIONS, columns=["subject_id", "t_hour", "var_name", "value"])
obs["subject_id"] = obs.subject_id.astype(str)
o = obs[obs.var_name.isin(VARIABLES) & obs.t_hour.between(-24, 48)].merge(labels, on="subject_id", how="inner",
                                                                           validate="many_to_one")
o["bin"] = np.floor((o.t_hour + 24) / 6).clip(0, 11).astype(int)
o["hour"] = -21 + 6 * o["bin"]
patient = (o.groupby(["subject_id", "cluster", "var_name", "bin", "hour"], observed=True).value.median()
           .rename("patient_bin_median").reset_index())


def robust_summary(z):
    z = np.asarray(z, dtype=float)
    lo, hi = np.quantile(z, [.10, .90])
    zw = np.clip(z, lo, hi)
    return pd.Series({"mean": zw.mean(), "std": zw.std(ddof=1) if len(zw) > 1 else 0., "n_obs": len(zw),
                      "raw_median": np.median(z), "winsor_lo": lo, "winsor_hi": hi})


agg = (patient.groupby(["cluster", "var_name", "bin", "hour"], observed=True).patient_bin_median
       .apply(robust_summary).unstack().reset_index())
agg["n_group"] = agg.cluster.map(n_group)
agg["coverage"] = agg.n_obs / agg.n_group
agg["sem"] = agg["std"] / np.sqrt(agg.n_obs)
agg["lo"] = agg["mean"] - 1.96 * agg["sem"]
agg["hi"] = agg["mean"] + 1.96 * agg["sem"]
agg.to_csv(OUT / "trajectory_statistics.csv", index=False)

# c: WBC-lactate field
ctx = FieldContext()
xv, yv = "WBC", "Lactate"
X, Y, f = ctx.field(xv, yv, 45)
rows = []
for cl in range(4):
    g = f[cl]
    rows.extend({"cluster": slot[cl], xv: float(a), yv: float(c), "u": float(uu), "v": float(vv), "density": float(dd),
                 "hdr90": bool(h)}
                for a, c, uu, vv, dd, h in zip(X.ravel(), Y.ravel(), g["u"].ravel(), g["v"].ravel(),
                                               g["density"].ravel(), g["hdr90"].ravel()))
pd.DataFrame(rows).to_csv(OUT / "field_wbc_lactate.csv", index=False)
# arrow speed scales of the panel: standard deviation of each variable over all observations
scales = {v: float(ctx.obs_all.loc[ctx.obs_all.var_name.eq(v), "value"].std(ddof=0)) for v in (xv, yv)}
(OUT / "field_speed_scales.json").write_text(json.dumps(scales, indent=1))

# d: landmark Kaplan-Meier curves
km_rows, risk_rows = [], []
for k in CODE_ORDER:
    g = lm[lm.code.eq(k)]
    km = KaplanMeierFitter().fit(g.duration, g.event)
    sf, ci = km.survival_function_, km.confidence_interval_
    km_rows += [dict(cluster=k, time=float(t), surv=float(s), lo=float(l), hi=float(h))
                for t, s, l, h in zip(sf.index, sf.iloc[:, 0], ci.iloc[:, 0], ci.iloc[:, 1])]
    risk_rows += [dict(cluster=k, time=t, at_risk=int((g.duration >= min(t, 26)).sum())) for t in (0, 7, 14, 21, 28)]
lr = multivariate_logrank_test(lm.duration, lm.code, lm.event)
pd.DataFrame(km_rows).to_csv(OUT / "km_landmark48.csv", index=False)
pd.DataFrame(risk_rows).to_csv(OUT / "km_at_risk_landmark48.csv", index=False)
(OUT / "km.json").write_text(json.dumps({"n": len(lm), "deaths": int(lm.event.sum()),
                                         "logrank_chi2": float(lr.test_statistic), "logrank_p": float(lr.p_value)},
                                        indent=1))
print("log-rank chi2", round(float(lr.test_statistic), 1), "P", lr.p_value)
