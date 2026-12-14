"""Collect the cluster recovery of all methods on all simulated datasets.

For each dataset and method: adjusted Rand index (ARI) and normalized mutual information (NMI) between the true and
estimated labels, and the number of distinct estimated labels.
Inputs: data/simulation/tasks.csv, true labels in <data_dir>/meta.csv, NODE-TC labels in
results/simulation/nodetc/<task>/labels.csv and comparison-method labels in results/simulation/labels/<method>/<task>.csv.
Usage (from the repository root): python experiments/simulation/collect_results.py
Output: results/simulation/runs_long.csv (one row per dataset x method)
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

RES = Path("results/simulation")
METHODS = {"NODE-TC": RES / "nodetc" / "{task}" / "labels.csv",
           "GBMTM": RES / "labels" / "gbmtm" / "{task}.csv",
           "Grid-HMM": RES / "labels" / "grid_hmm" / "{task}.csv",
           "PACE k-means": RES / "labels" / "pace_kmeans" / "{task}.csv",
           "PACE-GMM": RES / "labels" / "pace_gmm" / "{task}.csv",
           "DTW k-means": RES / "labels" / "dtw_kmeans" / "{task}.csv",
           "HMM mixture": RES / "labels" / "hmm_mixture" / "{task}.csv"}
FACTORS = ["seed", "visits", "missing", "noise", "k", "obs_dim"]


def main():
    tasks = pd.read_csv("data/simulation/tasks.csv")
    rows, missing = [], []
    for r in tasks.itertuples():
        meta = pd.read_csv(Path(r.data_dir) / "meta.csv", index_col=0)
        for method, pattern in METHODS.items():
            f = Path(str(pattern).format(task=r.task))
            if not f.exists():
                missing.append(f)
                continue
            lab = pd.read_csv(f)
            if len(lab) != len(meta) or set(lab.id) != set(meta.index):
                raise ValueError(f"individuals in {f} do not match {r.data_dir}")
            y = meta.loc[lab.id, "label"]
            rows.append(dict(task=r.task, **{c: getattr(r, c) for c in FACTORS}, method=method,
                             ari=adjusted_rand_score(y, lab.pred), nmi=normalized_mutual_info_score(y, lab.pred),
                             n_pred_clusters=lab.pred.nunique()))
    d = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "runs_long.csv", index=False)
    print(f"{len(d)} results from {len(tasks)} datasets; {len(missing)} label files not found")
    print(d.groupby("method").ari.mean().round(3).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
