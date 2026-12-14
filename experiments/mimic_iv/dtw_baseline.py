"""Multivariate DTW k-means baseline, K = 4 (Fig. 3e, Supplementary Table S5).

The 24 variables are summarised on a 6-h grid (12 medians from t0 - 24 h to t0 + 48 h); empty cells are interpolated
within the patient and otherwise filled with the cohort median, and each variable is standardised. tslearn
TimeSeriesKMeans with DTW (Sakoe-Chiba radius 2), 10 iterations, seed 1.
Usage: python experiments/mimic_iv/dtw_baseline.py  -> results/mimic_iv/baselines/dtw_kmeans/
"""
import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans

from common import BASELINES, COHORT, OBSERVATIONS, VARIABLES

OUT = BASELINES / "dtw_kmeans"
OUT.mkdir(parents=True, exist_ok=True)
ids = np.sort(pd.read_parquet(COHORT, columns=["subject_id"]).subject_id.astype(int).unique())
obs = pd.read_parquet(OBSERVATIONS, columns=["subject_id", "var_name", "t_hour", "value"])
obs = obs[obs.subject_id.isin(ids) & obs.var_name.isin(VARIABLES) & obs.t_hour.between(-24, 48)].copy()
obs["bin"] = np.minimum(((obs.t_hour + 24) // 6).astype(int), 11)          # the last bin includes +48 h
wide = (obs.groupby(["subject_id", "bin", "var_name"], as_index=False).value.median()
        .pivot(index=["subject_id", "bin"], columns="var_name", values="value"))
wide = wide.reindex(pd.MultiIndex.from_product([ids, range(12)], names=["subject_id", "bin"]), columns=VARIABLES)
wide = wide.groupby(level=0, group_keys=False).apply(lambda z: z.interpolate(limit_direction="both"))
wide = wide.fillna(wide.median(axis=0).fillna(0.))
arr = wide.to_numpy(float).reshape(len(ids), 12, len(VARIABLES))
mean = arr.reshape(-1, len(VARIABLES)).mean(axis=0)
sd = arr.reshape(-1, len(VARIABLES)).std(axis=0)
sd[sd < 1e-8] = 1.
arr = (arr - mean) / sd
model = TimeSeriesKMeans(n_clusters=4, metric="dtw", max_iter=10, n_init=1, random_state=1, n_jobs=-1,
                         metric_params={"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 2})
labels = model.fit_predict(arr)
pd.DataFrame({"subject_id": ids, "cluster": labels}).to_csv(OUT / "cluster_results.csv", index=False)
print(pd.Series(labels).value_counts().sort_index().to_dict())
