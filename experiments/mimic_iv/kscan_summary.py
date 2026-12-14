"""K table of the MIMIC-IV fits, K = 2-10 (Fig. 3a, Extended Data Fig. 2).

For each K: log-likelihood and BIC (likelihood_metrics.json) and the cluster sizes of the final labels. Cluster sizes
are counted over all K labels, so an empty cluster gives a smallest-cluster share of 0 %. Prints the crossing of the
min-max normalised log-likelihood and smallest-cluster-share curves.
Usage: python experiments/mimic_iv/kscan_summary.py  -> results/mimic_iv/kscan/k_selection.csv
"""
import json

import numpy as np
import pandas as pd

from common import RESULTS

KSCAN = RESULTS / "kscan"
rows = []
for k in range(2, 11):
    d = KSCAN / f"k{k}"
    m = json.loads((d / "likelihood_metrics.json").read_text())
    cnt = np.bincount(pd.read_csv(d / "cluster_results.csv").cluster.to_numpy(), minlength=k)
    rows.append({**m, "min_cluster_pct": 100 * cnt.min() / cnt.sum(), "n_empty": int((cnt == 0).sum()),
                 "min_cluster_pct_nonempty": 100 * cnt[cnt > 0].min() / cnt.sum(),
                 "cluster_counts": " ".join(map(str, cnt))})
t = pd.DataFrame(rows)
t.to_csv(KSCAN / "k_selection.csv", index=False)
ll, pc, kv = t.log_likelihood.to_numpy(), t.min_cluster_pct.to_numpy(), t.k.to_numpy()
d = (ll - ll.min()) / (ll.max() - ll.min()) - (pc - pc.min()) / (pc.max() - pc.min())
cross = [kv[i] + d[i] / (d[i] - d[i + 1]) for i in range(len(kv) - 1) if d[i] * d[i + 1] < 0]
print(t.drop(columns="cluster_counts").to_string(index=False))
print("crossing K* =", [round(c, 3) for c in cross])
