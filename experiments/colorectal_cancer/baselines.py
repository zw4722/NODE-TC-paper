"""Python baseline methods for the colorectal cancer cohort, K = 3 (Fig. 4f, Supplementary Table S8).

  DTW-KMeans      dynamic time warping k-means (tslearn) on the regular panel (panel_wide.csv)
  Summary-KMeans  k-means on the standardised summary features (summary_features.csv)
  Summary-GMM     Gaussian mixture on the same features
Inputs from baseline_inputs.py. Writes results/crc/baselines/labels_python.csv (method, patient_id, label).
Usage: python experiments/colorectal_cancer/baselines.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from tslearn.clustering import TimeSeriesKMeans

from common import BASELINES

K, SEED = 3, 1
IN = BASELINES / "inputs"

wide = pd.read_csv(IN / "panel_wide.csv", dtype={"patient_id": str})
nf = sum(c.endswith("_b0") for c in wide.columns)
nt = sum(c.startswith("f0_") for c in wide.columns)
X = np.stack([wide[[f"f{j}_b{b}" for j in range(nf)]].to_numpy() for b in range(nt)], axis=1)
dtw = TimeSeriesKMeans(n_clusters=K, metric="dtw", max_iter=10, n_init=2, random_state=SEED, n_jobs=8).fit_predict(X)

s = pd.read_csv(IN / "summary_features.csv", dtype={"patient_id": str}).set_index("patient_id")
F = StandardScaler().fit_transform(s.to_numpy())
lab = {"DTW-KMeans": (wide.patient_id, dtw),
       "Summary-KMeans": (s.index, KMeans(K, n_init=20, random_state=SEED).fit_predict(F)),
       "Summary-GMM": (s.index, GaussianMixture(K, n_init=10, random_state=SEED).fit_predict(F))}
out = pd.concat([pd.DataFrame({"method": m, "patient_id": list(p), "label": y}) for m, (p, y) in lab.items()])
out.to_csv(BASELINES / "labels_python.csv", index=False)
print(json.dumps({m: np.bincount(y).tolist() for m, (_, y) in lab.items()}))
