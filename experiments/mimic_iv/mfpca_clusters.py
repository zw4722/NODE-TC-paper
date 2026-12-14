"""k-means (50 starts) and full-covariance GMM (20 starts) with K = 4 on the standardised MFPCA scores, seed 1
(baseline methods, Fig. 3e). Usage: python experiments/mimic_iv/mfpca_clusters.py
-> results/mimic_iv/baselines/mfpca_{kmeans,gmm}/cluster_results.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import BASELINES

scores = pd.read_csv(BASELINES / "mfpca" / "mfpca_scores.csv")
x = StandardScaler().fit_transform(np.nan_to_num(scores.filter(like="score_").to_numpy(float), nan=0.0))
for name, model in {"mfpca_kmeans": KMeans(n_clusters=4, n_init=50, random_state=1),
                    "mfpca_gmm": GaussianMixture(n_components=4, covariance_type="full", n_init=20, random_state=1)}.items():
    labels = model.fit_predict(x)
    out = BASELINES / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"subject_id": scores.patient_id, "cluster": labels}).to_csv(out / "cluster_results.csv", index=False)
    print(name, np.bincount(labels).tolist())
