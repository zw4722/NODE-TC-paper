"""Summary-feature baselines, K = 4 (Fig. 3e, Supplementary Table S5).

Each of the 24 variables is summarised over t0 - 24 h to t0 + 48 h by its first value, mean, minimum, maximum and
least-squares slope; the 120 features are median-imputed and standardised, then clustered with k-means (50 starts)
and a diagonal-covariance GMM (10 starts), seed 1.
Usage: python experiments/mimic_iv/summary_feature_baselines.py  -> results/mimic_iv/baselines/summary_{kmeans,gmm}/
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import BASELINES, COHORT, OBSERVATIONS, VARIABLES


def patient_summary(subject_id, g):
    result = {"subject_id": int(subject_id)}
    for var in VARIABLES:
        x = g.loc[g.var_name.eq(var), ["t_hour", "value"]].dropna().sort_values("t_hour")
        if x.empty:
            for stat in ("first", "mean", "min", "max", "slope"):
                result[f"{var}__{stat}"] = np.nan
            continue
        y, t = x.value.to_numpy(float), x.t_hour.to_numpy(float)
        result[f"{var}__first"] = y[0]
        result[f"{var}__mean"] = y.mean()
        result[f"{var}__min"] = y.min()
        result[f"{var}__max"] = y.max()
        result[f"{var}__slope"] = np.polyfit(t, y, 1)[0] if len(x) >= 2 and np.ptp(t) > 0 else 0.0
    return result


included = pd.read_parquet(COHORT, columns=["subject_id"]).sort_values("subject_id").reset_index(drop=True)
obs = pd.read_parquet(OBSERVATIONS, columns=["subject_id", "var_name", "t_hour", "value"])
obs = obs[obs.subject_id.isin(set(included.subject_id)) & obs.var_name.isin(VARIABLES) & obs.t_hour.between(-24, 48)]
features = pd.DataFrame([patient_summary(sid, g) for sid, g in obs.groupby("subject_id", sort=False)])
features = included.merge(features, on="subject_id", how="left", validate="one_to_one")
xcols = [c for c in features.columns if c != "subject_id"]
x = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(features[xcols]))
for name, labels in {
    "summary_kmeans": KMeans(n_clusters=4, n_init=50, random_state=1).fit_predict(x),
    "summary_gmm": GaussianMixture(n_components=4, covariance_type="diag", n_init=10, random_state=1,
                                   reg_covar=1e-5).fit_predict(x),
}.items():
    out = BASELINES / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"subject_id": features.subject_id, "cluster": labels}).to_csv(out / "cluster_results.csv", index=False)
    print(name, pd.Series(labels).value_counts().sort_index().to_dict())
